# hackrx_api.py
# Public HTTPS API for HackRx
# Endpoint: POST /hackrx/run
# Auth: Authorization: Bearer <api_key>
# Response: {"answers": ["...", "..."]}

import os
import io
import time
import hashlib
from typing import List, Union, Optional

import requests
import fitz  # PyMuPDF
import numpy as np
import faiss

from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel, Field, HttpUrl
from sentence_transformers import SentenceTransformer, CrossEncoder
from rank_bm25 import BM25Okapi
from google import genai

# ---------------- Config ----------------
API_KEY = os.environ.get("HACKRX_API_KEY", "devtoken")             # required by platform
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "")               # set before running
GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash")   # fast and good
TOP_K = int(os.environ.get("TOP_K", "5"))                           # retrieval fanout
PAGE_LIMIT = int(os.environ.get("PAGE_LIMIT", "300"))               # safety for huge PDFs
CTX_CHUNKS = int(os.environ.get("CTX_CHUNKS", "3"))                 # chunks passed to LLM

# init models once
if not GEMINI_API_KEY:
    raise RuntimeError("Set GEMINI_API_KEY to your Gemini key")
genai_client = genai.Client(api_key=GEMINI_API_KEY)

EMB_MODEL_NAME = os.environ.get("EMB_MODEL", "all-MiniLM-L6-v2")
emb_model = SentenceTransformer(EMB_MODEL_NAME)
emb_dim = emb_model.get_sentence_embedding_dimension()

RERANK_MODEL = os.environ.get("RERANK_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")
reranker = CrossEncoder(RERANK_MODEL)

# cache per URL set
CACHE = {}  # key -> {"chunks": List[str], "vecs": np.ndarray, "bm25": BM25Okapi, "faiss": faiss.Index}

# ---------------- FastAPI ----------------
app = FastAPI(title="HackRx Webhook", version="1.0")


class RunRequest(BaseModel):
    documents: Union[HttpUrl, List[HttpUrl]]
    questions: List[str] = Field(min_length=1)


class RunResponse(BaseModel):
    answers: List[str]


def _require_bearer(auth: Optional[str]):
    if not auth or not auth.lower().startswith("bearer "):
        raise HTTPException(status_code=401, detail="Missing or invalid Authorization header")
    token = auth.split(" ", 1)[1].strip()
    if token != API_KEY:
        raise HTTPException(status_code=403, detail="Invalid API key")


def _download(url: str) -> bytes:
    r = requests.get(url, timeout=20)
    r.raise_for_status()
    return r.content


def _pdf_to_chunks(pdf_bytes: bytes, doc_label: str) -> List[str]:
    # convert one PDF into layout-aware blocks
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    chunks: List[str] = []
    for page_i, page in enumerate(doc):
        if page_i >= PAGE_LIMIT:
            break
        blocks = page.get_text("blocks")  # list of tuples
        blocks.sort(key=lambda b: b[1])   # y0
        for b in blocks:
            if len(b) < 5:
                continue
            x0, y0, x1, y1, text = b[0], b[1], b[2], b[3], b[4]
            txt = (text or "").strip()
            if not txt:
                continue
            layout = f"[LAYOUT={int(x0)},{int(y0)},{int(x1)},{int(y1)}]"
            # light limit to avoid super long blocks
            if len(txt.split()) > 500:
                # naive sentence-ish splitting
                parts = txt.split(". ")
                buf, wc = [], 0
                for s in parts:
                    buf.append(s)
                    wc += len(s.split())
                    if wc > 350:
                        chunks.append(layout + " " + ". ".join(buf))
                        buf, wc = [], 0
                if buf:
                    chunks.append(layout + " " + ". ".join(buf))
            else:
                chunks.append(layout + " " + txt)
    return chunks


def _build_cache_for_urls(urls: List[str]):
    key_str = "|".join(sorted(urls))
    key = hashlib.sha256(key_str.encode()).hexdigest()
    if key in CACHE:
        return key

    all_chunks: List[str] = []
    for u in urls:
        pdf = _download(u)
        all_chunks.extend(_pdf_to_chunks(pdf, doc_label=u))

    if not all_chunks:
        raise HTTPException(status_code=400, detail="No text extracted from documents")

    # embeddings and indices
    vecs = emb_model.encode(all_chunks, convert_to_numpy=True, normalize_embeddings=True).astype("float32")
    index = faiss.IndexFlatIP(emb_dim)
    index.add(vecs)

    # BM25
    tokenized = [c.split() for c in all_chunks]
    bm25 = BM25Okapi(tokenized)

    CACHE[key] = {"chunks": all_chunks, "vecs": vecs, "faiss": index, "bm25": bm25}
    return key


def _search(key: str, query: str, top_k: int = TOP_K):
    data = CACHE[key]
    # dense
    q = emb_model.encode([query], convert_to_numpy=True, normalize_embeddings=True).astype("float32")
    scores, ids = data["faiss"].search(q, min(top_k * 10, len(data["chunks"])))
    dense_ids = list(map(int, ids[0].tolist()))

    # sparse
    tokens = query.split()
    bm_scores = data["bm25"].get_scores(tokens)
    sparse_ids = sorted(range(len(bm_scores)), key=lambda i: bm_scores[i], reverse=True)[: top_k * 5]

    # fusion union
    cand_ids = list(dict.fromkeys(dense_ids + sparse_ids))[: top_k * 10]
    cands = [data["chunks"][i] for i in cand_ids]

    # rerank for precision
    pairs = [(query, c) for c in cands]
    rerank_scores = reranker.predict(pairs)
    zipped = list(zip(cands, rerank_scores))
    zipped.sort(key=lambda x: x[1], reverse=True)
    top = [c for c, _ in zipped[: top_k]]
    return top


def _answer_with_gemini(context: str, question: str) -> str:
    prompt = (
        "Answer strictly using the context. in a concise way "
        "If the answer is not present say Not found.\n\n"
        f"Context:\n{context}\n\nQuestion:\n{question}\n\nAnswer:"
    )
    out = genai_client.models.generate_content(
        model=GEMINI_MODEL,
        contents=prompt
    )
    return (out.text or "").strip() or "Not found."


@app.post("/hackrx/run", response_model=RunResponse)
def hackrx_run(payload: RunRequest, Authorization: str = Header(None)):
    start = time.time()
    _require_bearer(Authorization)

    # normalize docs
    if isinstance(payload.documents, list):
        doc_urls = [str(u) for u in payload.documents]
    else:
        doc_urls = [str(payload.documents)]

    # build cache and index
    key = _build_cache_for_urls(doc_urls)

    answers: List[str] = []
    for q in payload.questions:
        ctx_chunks = _search(key, q, top_k=TOP_K)
        context = "\n\n".join(ctx_chunks[:CTX_CHUNKS])
        ans = _answer_with_gemini(context, q)
        answers.append(ans)

        # keep under platform time
        if time.time() - start > 27:
            # pad if we are running out of budget
            remaining = len(payload.questions) - len(answers)
            answers.extend(["Not found."] * remaining)
            break

    return RunResponse(answers=answers)