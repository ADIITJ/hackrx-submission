# hackrx_retrieval.py

import os
import glob
import pickle
import argparse
import json
from typing import List, Dict, Any
from dataclasses import dataclass, field

import fitz  # PyMuPDF
import duckdb
from sentence_transformers import SentenceTransformer, CrossEncoder
import faiss
from rank_bm25 import BM25Okapi
from pydantic import BaseModel
import numpy as np
from tqdm import tqdm
from google import genai

# ─── Data Structures ─────────────────────────────────────────────────────────────

@dataclass
class Chunk:
    doc_id: str
    section_id: str
    clause_id: str
    text: str
    layout_token: str
    embedding: List[float] = field(default_factory=list)

class DecisionSchema(BaseModel):
    decision: str
    amount: float | None = None
    justification: str
    evidence: List[Dict[str, Any]]

# ─── 1) INGEST & CHUNK ────────────────────────────────────────────────────────────

class DocumentParser:
    """Extract text blocks + bounding boxes via PyMuPDF."""
    def parse_pdf(self, path: str) -> List[Chunk]:
        doc = fitz.open(path)
        base = os.path.basename(path)
        chunks: List[Chunk] = []
        for page_num, page in enumerate(doc):
            blocks = page.get_text("blocks")  # tuples length >= 5
            blocks.sort(key=lambda b: b[1])   # sort by y0
            for i, b in enumerate(blocks):
                if len(b) < 5:
                    continue
                x0, y0, x1, y1, text = b[0], b[1], b[2], b[3], b[4]
                txt = (text or "").strip().replace("\n", " ")
                if not txt:
                    continue
                layout_tok = f"[LAYOUT={int(x0)},{int(y0)},{int(x1)},{int(y1)}]"
                chunks.append(Chunk(
                    doc_id=base,
                    section_id=f"{base}_page{page_num}",
                    clause_id=f"{base}_b{page_num}_{i}",
                    text=txt,
                    layout_token=layout_tok,
                ))
        return chunks

# ─── 2) EMBEDDING, INDEXING & DB ───────────────────────────────────────────────────

class Indexer:
    def __init__(
        self,
        dense_model_name: str = "all-MiniLM-L6-v2",
        db_path: str = "hackrx.db",
        faiss_path: str = "passages.faiss"
    ):
        self.db_path = db_path
        self.faiss_path = faiss_path
        self.dense_model = SentenceTransformer(dense_model_name)
        self.dim = self.dense_model.get_sentence_embedding_dimension()
        self.faiss_index = faiss.IndexFlatIP(self.dim)
        self.chunks: List[Chunk] = []
        self.bm25: BM25Okapi | None = None

    def build_or_load(self):
        if os.path.exists(self.db_path) and os.path.exists(self.faiss_path):
            return self._load_from_disk()
        raise RuntimeError("DB or FAISS index missing; run build(chunks) first.")

    def build(self, chunks: List[Chunk]):
        if not chunks:
            raise RuntimeError("No chunks to build index on.")
        # 1) Dense embeddings
        texts = [c.layout_token + " " + c.text for c in tqdm(chunks, desc="Embedding")]
        embs = self.dense_model.encode(
            texts, show_progress_bar=True, convert_to_numpy=True, normalize_embeddings=True
        ).astype("float32")
        for c, emb in zip(chunks, embs):
            c.embedding = emb.tolist()
            self.chunks.append(c)

        # 2) FAISS index
        self.faiss_index.add(embs)
        faiss.write_index(self.faiss_index, self.faiss_path)

        # 3) DuckDB table
        con = duckdb.connect(self.db_path)
        con.execute("""
            CREATE TABLE IF NOT EXISTS chunks (
                doc_id VARCHAR,
                section_id VARCHAR,
                clause_id VARCHAR,
                text VARCHAR,
                layout_token VARCHAR,
                embedding BLOB
            )
        """)
        insert_sql = "INSERT INTO chunks VALUES (?, ?, ?, ?, ?, ?)"
        for c in self.chunks:
            con.execute(insert_sql, (
                c.doc_id, c.section_id, c.clause_id,
                c.text, c.layout_token,
                pickle.dumps(np.array(c.embedding, dtype="float32"))
            ))
        con.close()

        # 4) BM25 on first 20 words
        headings = [c.text.split(" ", 20) for c in self.chunks]
        self.bm25 = BM25Okapi(headings)

    def _load_from_disk(self):
        con = duckdb.connect(self.db_path)
        df = con.execute("SELECT * FROM chunks").fetchdf()
        con.close()

        self.chunks = []
        emb_list = []
        for _, row in df.iterrows():
            emb = pickle.loads(row["embedding"])
            emb_list.append(emb)
            self.chunks.append(Chunk(
                doc_id=row["doc_id"],
                section_id=row["section_id"],
                clause_id=row["clause_id"],
                text=row["text"],
                layout_token=row["layout_token"],
                embedding=emb.tolist() if isinstance(emb, np.ndarray) else emb
            ))

        # Rebuild FAISS
        self.faiss_index = faiss.IndexFlatIP(self.dim)
        mat = np.array(emb_list, dtype="float32")
        if len(mat) > 0:
            self.faiss_index.add(mat)

        # Rebuild BM25
        headings = [c.text.split(" ", 20) for c in self.chunks]
        self.bm25 = BM25Okapi(headings)

# ─── 3) RETRIEVAL & RERANK ─────────────────────────────────────────────────────────

class Retriever:
    def __init__(self, indexer: Indexer):
        self.idx = indexer

    def sparse(self, query: str, top_k: int = 40):
        tokens = query.split()
        scores = self.idx.bm25.get_scores(tokens) if self.idx.bm25 else []
        return sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]

    def dense(self, query: str, top_k: int = 200):
        q_emb = self.idx.dense_model.encode([query], normalize_embeddings=True).astype("float32")
        _, ids = self.idx.faiss_index.search(q_emb, min(top_k, len(self.idx.chunks)))
        return ids[0].tolist() if len(ids) else []

    def fuse(self, query: str):
        s = set(self.sparse(query))
        d = set(self.dense(query))
        return list(s.union(d))[:200]

    def zoom_filter(self, cand_ids: List[int]):
        if not cand_ids:
            return []
        sec = self.idx.chunks[cand_ids[0]].section_id
        return [i for i in cand_ids if self.idx.chunks[i].section_id == sec]

class Reranker:
    def __init__(self, model_name="cross-encoder/ms-marco-MiniLM-L-6-v2"):
        self.model = CrossEncoder(model_name)

    def rerank(self, query: str, candidates: List[Chunk], top_k: int = 10):
        if not candidates:
            return []
        pairs = [(query, c.layout_token + " " + c.text) for c in candidates]
        scores = self.model.predict(pairs)
        scored = list(zip(candidates, scores))
        scored.sort(key=lambda x: x[1], reverse=True)
        return [c for c, _ in scored[:top_k]]

# ─── 4) VERIFICATION & DECISION ───────────────────────────────────────────────────

class Verifier:
    def __init__(self, model_name="gemini-2.5-flash"):
        api_key = os.environ.get("GEMINI_API_KEY")
        if not api_key:
            raise RuntimeError(
                "GEMINI_API_KEY is not set. Export your key, e.g., export GEMINI_API_KEY='xxxxxxxx'"
            )
        self.client = genai.Client(api_key=api_key)
        self.model_name = model_name
        self.schema = DecisionSchema

    def verify(self, query: str, chunks: List[Chunk]) -> DecisionSchema:
        lines = [f"- [{c.clause_id}] {c.text}" for c in chunks]
        clauses = "\n".join(lines)

        system = (
            "You are a strict verifier. Use only the clauses provided. "
            "If the answer is not supported, set decision to not_found and amount to null. "
            "Return JSON only."
        )
        user = (
            f"User query:\n{query}\n\n"
            f"Clauses:\n{clauses}\n\n"
            "Respond as JSON with keys decision amount justification evidence. "
            "evidence is a list of objects with clause_id and text. "
            "If amount is not applicable use null."
        )

        resp = self.client.models.generate_content(
            model=self.model_name,
            contents=[system, user]
        )

        raw_text = resp.text or "{}"
        try:
            data = json.loads(raw_text)
            return self.schema(**data)
        except Exception:
            start = raw_text.find("{")
            end = raw_text.rfind("}")
            if start != -1 and end != -1 and end > start:
                data = json.loads(raw_text[start:end+1])
                return self.schema(**data)
            raise

# ─── Helpers ─────────────────────────────────────────────────────────────────────

def quick_answer(idx: Indexer, question: str, top_k: int = 5):
    retr = Retriever(idx)
    cand = retr.fuse(question)
    cand = retr.zoom_filter(cand)
    top = Reranker().rerank(question, [idx.chunks[i] for i in cand], top_k=top_k)
    decision = Verifier().verify(question, top)
    print(json.dumps(decision.model_dump(), indent=2))

# ─── MAIN ────────────────────────────────────────────────────────────────────────

def main(data_dir: str, db_path: str, faiss_path: str, query: str | None):
    idx = Indexer(db_path=db_path, faiss_path=faiss_path)
    if not (os.path.exists(db_path) and os.path.exists(faiss_path)):
        parser = DocumentParser()
        chunks: List[Chunk] = []
        for pdf in glob.glob(os.path.join(data_dir, "*.pdf")):
            chunks.extend(parser.parse_pdf(pdf))
        if not chunks:
            raise RuntimeError("No text extracted from PDFs. Add OCR or check files.")
        idx.build(chunks)
    else:
        idx.build_or_load()

    if query:
        quick_answer(idx, query)

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir",   required=True, help="Folder containing your PDFs")
    p.add_argument("--db_path",    default="hackrx.db",   help="DuckDB file to store chunks")
    p.add_argument("--faiss_path", default="passages.faiss", help="FAISS index file")
    p.add_argument("--query",      default=None, help="Optional one-off question")
    args = p.parse_args()
    main(
        data_dir=args.data_dir,
        db_path=args.db_path,
        faiss_path=args.faiss_path,
        query=args.query
    )