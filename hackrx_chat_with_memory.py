# hackrx_chat_with_memory.py

import os
import glob
import json
from typing import List, Dict

from google import genai
from hackrx_retrieval import (
    DocumentParser, Indexer, Retriever, Reranker, Verifier, Chunk, DecisionSchema
)

MEMORY_FILE = "chat_memory.json"
MAX_MEMORY_TURNS = 20  # keep last 20 messages

class ChatMemory:
    def __init__(self, path: str = MEMORY_FILE, max_turns: int = MAX_MEMORY_TURNS):
        self.path = path
        self.max_turns = max_turns
        self.history: List[Dict[str, str]] = []
        self._load()

    def _load(self):
        if os.path.exists(self.path):
            with open(self.path, "r", encoding="utf-8") as f:
                self.history = json.load(f)
        else:
            self.history = []

    def add(self, role: str, content: str):
        self.history.append({"role": role, "content": content})
        if len(self.history) > self.max_turns * 2:
            self.history = self.history[-(self.max_turns * 2):]

    def save(self):
        with open(self.path, "w", encoding="utf-8") as f:
            json.dump(self.history, f, indent=2)

    def get_formatted(self) -> str:
        formatted = ""
        for turn in self.history:
            prefix = "User:" if turn["role"] == "user" else "Assistant:"
            formatted += f"{prefix} {turn['content']}\n"
        return formatted

class HackRxChatbot:
    def __init__(self, data_dir: str):
        # parse & chunk documents
        parser = DocumentParser()
        all_chunks: List[Chunk] = []
        for pdf in glob.glob(os.path.join(data_dir, "*.pdf")):
            all_chunks.extend(parser.parse_pdf(pdf))

        # build index
        self.indexer = Indexer()
        self.indexer.build(all_chunks)

        # components
        self.retriever = Retriever(self.indexer)
        self.reranker = Reranker()
        self.verifier = Verifier()
        api_key = os.environ.get("GEMINI_API_KEY")
        if not api_key:
            raise RuntimeError("GEMINI_API_KEY is not set. export GEMINI_API_KEY='xxxx'")
        self.client = genai.Client(api_key=api_key)

        # memory
        self.memory = ChatMemory()

    def call_gemini(self, prompt: str) -> str:
        resp = self.client.models.generate_content(
            model="gemini-2.5-flash",
            contents=prompt
        )
        return (resp.text or "").strip()

    def chat(self, user_input: str) -> str:
        # record user turn
        self.memory.add("user", user_input)

        # retrieval pipeline
        fused_ids = self.retriever.fuse(user_input)
        zoomed_ids = self.retriever.zoom_filter(fused_ids)
        candidate_chunks = [self.indexer.chunks[i] for i in zoomed_ids]
        top_clauses = self.reranker.rerank(user_input, candidate_chunks, top_k=5)

        # verification to produce structured decision
        decision: DecisionSchema = self.verifier.verify(user_input, top_clauses)
        
        decision_json = json.dumps(decision.model_dump(), indent=2)

        # build chat prompt grounded on decision JSON
        history = self.memory.get_formatted()
        system_prompt = (
            "You are a helpful insurance policy assistant. "
            "Answer concisely using the following verified decision and evidence. "
            "Do not add facts outside the provided evidence.\n"
        )
        full_prompt = (
            system_prompt
            + "Conversation so far:\n"
            + history
            + "\nVerified decision JSON:\n"
            + decision_json
            + "\nProvide a short, clear answer for the user."
        )

        # generate response
        assistant_reply = self.call_gemini(full_prompt)

        # record assistant turn & save memory
        self.memory.add("assistant", assistant_reply)
        self.memory.save()

        return assistant_reply

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="HackRx Retrieval Chatbot with Memory")
    parser.add_argument("--data_dir", required=True, help="Directory containing policy PDFs")
    args = parser.parse_args()

    bot = HackRxChatbot(data_dir=args.data_dir)
    print("HackRx Chatbot ready. Type your queries. Ctrl+C to exit.")
    try:
        while True:
            user_q = input("\nYou: ").strip()
            if not user_q:
                continue
            response = bot.chat(user_q)
            print(f"\nAssistant: {response}")
    except KeyboardInterrupt:
        print("\nGoodbye!")