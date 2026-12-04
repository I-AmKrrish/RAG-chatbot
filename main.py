"""CLI chat entrypoint backed by DocMind's hybrid RAG pipeline."""
import os
from dotenv import load_dotenv

from rag_pipeline import build_pipeline

load_dotenv()


def main():
    search_type = os.getenv("SEARCH_TYPE", "hybrid")
    pipeline = build_pipeline(persist_dir="chroma_db", search_type=search_type)
    chat_history = []

    print(f"RAG system is ready (search_type={search_type})")
    print("Press 0 to exit")

    while True:
        query = input("YOU: ").strip()
        if query == "0":
            break
        if not query:
            continue

        result = pipeline.answer(query, chat_history=chat_history)
        if result.get("error"):
            print(f"\nError: {result['error']}\n")
            continue

        answer = result["answer"]
        print(f"\nAI: {answer}")
        if result.get("source_docs"):
            citations = ", ".join(
                f"{d['doc_name']} p.{d['page']}" for d in result["source_docs"]
            )
            print(f"Sources: {citations}\n")

        chat_history.append({"role": "user", "content": query})
        chat_history.append({"role": "assistant", "content": answer})


if __name__ == "__main__":
    main()
