"""
LlamaIndex RAG POC - Console App
Loads documents from ./data, indexes them, and answers queries interactively.
"""

import os
from pathlib import Path
from dotenv import load_dotenv

from llama_index.core import (
    VectorStoreIndex,
    SimpleDirectoryReader,
    StorageContext,
    load_index_from_storage,
    Settings,
)
from llama_index.llms.openai import OpenAI
from llama_index.embeddings.openai import OpenAIEmbedding

# ── Config ────────────────────────────────────────────────────────────────────

load_dotenv()

DATA_DIR = Path("data")
INDEX_DIR = Path(".index_store")

# ── LLM / Embedding setup ─────────────────────────────────────────────────────

def configure_settings():
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise EnvironmentError(
            "OPENAI_API_KEY not found. Copy .env.example to .env and add your key."
        )
    Settings.llm = OpenAI(model="gpt-4o-mini", temperature=0.1)
    Settings.embed_model = OpenAIEmbedding(model="text-embedding-3-small")
    Settings.chunk_size = 512
    Settings.chunk_overlap = 50


# ── Index build / load ────────────────────────────────────────────────────────

def build_or_load_index() -> VectorStoreIndex:
    if INDEX_DIR.exists():
        print(f"[*] Loading existing index from {INDEX_DIR} ...")
        storage_context = StorageContext.from_defaults(persist_dir=str(INDEX_DIR))
        index = load_index_from_storage(storage_context)
    else:
        print(f"[*] Building index from documents in {DATA_DIR} ...")
        if not DATA_DIR.exists() or not any(DATA_DIR.iterdir()):
            raise FileNotFoundError(
                f"No documents found in {DATA_DIR}/. Add .txt, .pdf, or .docx files."
            )
        documents = SimpleDirectoryReader(str(DATA_DIR), recursive=True).load_data()
        print(f"    Loaded {len(documents)} document chunk(s).")
        index = VectorStoreIndex.from_documents(documents, show_progress=True)
        index.storage_context.persist(persist_dir=str(INDEX_DIR))
        print(f"    Index persisted to {INDEX_DIR}")
    return index


# ── Chat loop ─────────────────────────────────────────────────────────────────

def run_chat(index: VectorStoreIndex):
    chat_engine = index.as_chat_engine(
        chat_mode="condense_plus_context",
        verbose=False,
        similarity_top_k=3,
        system_prompt=(
            "You are a helpful assistant. Answer questions based on the provided "
            "context. If the answer is not in the context, say so clearly."
        ),
    )

    print("\n" + "=" * 60)
    print("  LlamaIndex RAG Console")
    print("  Type your question, 'clear' to reset chat, or 'quit' to exit.")
    print("=" * 60 + "\n")

    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n[*] Exiting.")
            break

        if not user_input:
            continue

        if user_input.lower() in {"quit", "exit", "q"}:
            print("[*] Goodbye!")
            break

        if user_input.lower() == "clear":
            chat_engine.reset()
            print("[*] Chat history cleared.\n")
            continue

        response = chat_engine.chat(user_input)
        print(f"\nAssistant: {response}\n")


# ── Entry point ───────────────────────────────────────────────────────────────

def main():
    configure_settings()
    index = build_or_load_index()
    run_chat(index)


if __name__ == "__main__":
    main()
