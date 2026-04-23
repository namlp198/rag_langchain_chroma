from pathlib import Path
import shutil
import time

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_ollama import ChatOllama
from pypdf import PdfReader

DATA_DIR = Path("data")
CHROMA_DIR = Path("chroma_db")

EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
OLLAMA_BASE_URL = "http://localhost:11434"
OLLAMA_MODEL_NAME = "llama3"

CHUNK_SIZE = 400
CHUNK_OVERLAP = 80
TOP_K = 3


def log(msg: str) -> None:
    print(f"[APP] {msg}")


def read_pdf_file(file_path: Path) -> str:
    reader = PdfReader(str(file_path))
    texts = []
    for page in reader.pages:
        texts.append(page.extract_text() or "")
    return "\n".join(texts)


def load_documents(data_dir: Path) -> list[Document]:
    docs = []
    files = [
        p for p in data_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in {".txt", ".md", ".pdf"}
    ]

    if not files:
        raise ValueError("Không có tài liệu trong thư mục data")

    for file_path in files:
        if file_path.suffix.lower() in {".txt", ".md"}:
            text = file_path.read_text(encoding="utf-8")
        else:
            text = read_pdf_file(file_path)

        text = text.strip()
        if not text:
            continue

        docs.append(Document(
            page_content=text,
            metadata={"source": file_path.name}
        ))

    return docs


def build_index() -> Chroma:
    log("Đang load tài liệu...")
    docs = load_documents(DATA_DIR)
    log(f"Số tài liệu: {len(docs)}")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ".", " ", ""],
    )

    log("Đang split chunks...")
    chunks = splitter.split_documents(docs)
    log(f"Số chunks: {len(chunks)}")

    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL_NAME)

    if CHROMA_DIR.exists():
        shutil.rmtree(CHROMA_DIR)

    log("Đang build Chroma DB...")
    return Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=str(CHROMA_DIR),
    )


def load_index() -> Chroma:
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL_NAME)
    return Chroma(
        persist_directory=str(CHROMA_DIR),
        embedding_function=embeddings,
    )


def main() -> None:
    if CHROMA_DIR.exists():
        log("Đang load index có sẵn...")
        vectorstore = load_index()
    else:
        log("Chưa có index, đang build mới...")
        vectorstore = build_index()

    retriever = vectorstore.as_retriever(search_kwargs={"k": TOP_K})
    llm = ChatOllama(
        model=OLLAMA_MODEL_NAME,
        base_url=OLLAMA_BASE_URL,
        temperature=0,
    )

    while True:
        question = input("Bạn hỏi (exit để thoát): ").strip()
        if question.lower() == "exit":
            break

        t0 = time.time()
        docs = retriever.invoke(question)
        t1 = time.time()

        context = "\n\n".join(
            [f"[source: {d.metadata.get('source')}]\n{d.page_content}" for d in docs]
        )

        prompt = f"""
Chỉ dùng context dưới đây để trả lời.
Nếu không đủ thông tin, hãy nói: Không đủ thông tin trong tài liệu.

Context:
{context}

Question:
{question}
""".strip()

        t2 = time.time()
        answer = llm.invoke(prompt)
        t3 = time.time()

        print("\n=== Retrieved ===")
        print(f"Retrieve time: {t1 - t0:.2f} giây")
        for i, d in enumerate(docs, 1):
            print(f"[{i}] {d.metadata.get('source')}")
            print(d.page_content[:500])
            print("-" * 40)

        print("\n=== Answer ===")
        print(f"LLM time: {t3 - t2:.2f} giây")
        print(answer.content)
        print()


if __name__ == "__main__":
    main()