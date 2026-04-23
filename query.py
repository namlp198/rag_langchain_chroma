import time

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_ollama import ChatOllama

from config import (
    CHROMA_DIR,
    EMBEDDING_MODEL_NAME,
    OLLAMA_BASE_URL,
    OLLAMA_MODEL_NAME,
    TOP_K,
    SHOW_RETRIEVED_TEXT,
)


def log(msg: str) -> None:
    print(f"[QUERY] {msg}")


def build_prompt(context: str, question: str) -> str:
    return f"""
Bạn là trợ lý hỏi đáp dựa trên tài liệu nội bộ.

Quy tắc:
- Chỉ trả lời dựa trên phần context được cung cấp.
- Nếu context không đủ, hãy trả lời đúng câu: "Không đủ thông tin trong tài liệu."
- Trả lời bằng tiếng Việt, ngắn gọn, rõ ràng.
- Không tự bịa thông tin ngoài context.

Context:
{context}

Question:
{question}
""".strip()


def main() -> None:
    if not CHROMA_DIR.exists():
        raise FileNotFoundError("Chưa có chroma_db. Hãy chạy build_index.py trước.")

    log(f"Load local embedding model: {EMBEDDING_MODEL_NAME}")
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL_NAME)

    log("Load Chroma DB local...")
    vectorstore = Chroma(
        persist_directory=str(CHROMA_DIR),
        embedding_function=embeddings,
    )

    retriever = vectorstore.as_retriever(search_kwargs={"k": TOP_K})

    log(f"Kết nối Ollama local: {OLLAMA_BASE_URL}")
    log(f"Sử dụng model: {OLLAMA_MODEL_NAME}")
    llm = ChatOllama(
        model=OLLAMA_MODEL_NAME,
        base_url=OLLAMA_BASE_URL,
        temperature=0,
    )

    print("\nRAG local đã sẵn sàng. Gõ câu hỏi hoặc gõ 'exit' để thoát.\n")

    while True:
        question = input("Bạn hỏi: ").strip()
        if not question:
            continue

        if question.lower() in {"exit", "quit"}:
            print("Thoát.")
            break

        log("Đang retrieve context...")
        t0 = time.time()
        retrieved_docs = retriever.invoke(question)
        t1 = time.time()

        context_parts = []
        for doc in retrieved_docs:
            source = doc.metadata.get("source", "unknown")
            context_parts.append(f"[source: {source}]\n{doc.page_content}")

        context = "\n\n".join(context_parts)

        print("\n========== RETRIEVED DOCS ==========")
        print(f"Retrieve time: {t1 - t0:.2f} giây\n")

        for i, doc in enumerate(retrieved_docs, start=1):
            print(f"[{i}] source = {doc.metadata.get('source')}")
            if SHOW_RETRIEVED_TEXT:
                print(doc.page_content[:700])
            print("-" * 60)

        prompt = build_prompt(context, question)

        log("Đang gọi LLM local qua Ollama...")
        t2 = time.time()
        response = llm.invoke(prompt)
        t3 = time.time()

        print("\n========== ANSWER ==========")
        print(f"LLM time: {t3 - t2:.2f} giây")
        print(response.content)
        print()


if __name__ == "__main__":
    main()