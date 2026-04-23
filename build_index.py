import shutil
import time
from pathlib import Path

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from pypdf import PdfReader

from config import (
    DATA_DIR,
    CHROMA_DIR,
    EMBEDDING_MODEL_NAME,
    CHUNK_SIZE,
    CHUNK_OVERLAP,
    TOP_K,
)


def log(msg: str) -> None:
    print(f"[BUILD] {msg}")


def read_txt_file(file_path: Path) -> str:
    return file_path.read_text(encoding="utf-8")


def read_pdf_file(file_path: Path) -> str:
    reader = PdfReader(str(file_path))
    texts = []
    for page_idx, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        texts.append(text)
    return "\n".join(texts)


def load_documents(data_dir: Path) -> list[Document]:
    if not data_dir.exists():
        raise FileNotFoundError(f"Không tìm thấy thư mục data: {data_dir}")

    docs: list[Document] = []
    supported_exts = {".txt", ".md", ".pdf"}

    files = [p for p in data_dir.rglob("*") if p.is_file() and p.suffix.lower() in supported_exts]
    if not files:
        raise ValueError("Không có file .txt/.md/.pdf nào trong thư mục data")

    for file_path in files:
        ext = file_path.suffix.lower()
        log(f"Đang đọc file: {file_path.name}")

        try:
            if ext in {".txt", ".md"}:
                text = read_txt_file(file_path)
            elif ext == ".pdf":
                text = read_pdf_file(file_path)
            else:
                continue

            text = text.strip()
            if not text:
                log(f"Bỏ qua file rỗng: {file_path.name}")
                continue

            docs.append(
                Document(
                    page_content=text,
                    metadata={
                        "source": file_path.name,
                        "path": str(file_path),
                        "ext": ext,
                    },
                )
            )
            log(f"OK: {file_path.name} | {len(text)} ký tự")
        except Exception as ex:
            log(f"LỖI đọc file {file_path.name}: {ex}")

    if not docs:
        raise ValueError("Không load được tài liệu hợp lệ nào.")

    return docs


def build_vectorstore(documents: list[Document]) -> Chroma:
    log("Khởi tạo text splitter...")
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ".", " ", ""],
    )

    log("Đang split documents thành chunks...")
    chunks = splitter.split_documents(documents)
    log(f"Tổng số chunks: {len(chunks)}")

    for i, chunk in enumerate(chunks[:5], start=1):
        preview = chunk.page_content[:120].replace("\n", " ")
        log(f"Chunk preview {i}: {preview}")

    log(f"Khởi tạo local embedding model: {EMBEDDING_MODEL_NAME}")
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL_NAME)

    if CHROMA_DIR.exists():
        log(f"Xóa DB cũ: {CHROMA_DIR}")
        shutil.rmtree(CHROMA_DIR)

    log("Đang build Chroma DB local...")
    start = time.time()

    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=str(CHROMA_DIR),
    )

    elapsed = time.time() - start
    log(f"Build xong Chroma DB trong {elapsed:.2f} giây")
    return vectorstore


def test_retrieval(vectorstore: Chroma) -> None:
    log("Test retrieval sau khi build index...")
    retriever = vectorstore.as_retriever(search_kwargs={"k": TOP_K})

    query = "Embedding dùng để làm gì trong RAG?"
    docs = retriever.invoke(query)

    print("\n========== TEST RETRIEVE ==========")
    print(f"Question: {query}\n")
    for i, doc in enumerate(docs, start=1):
        print(f"[{i}] source = {doc.metadata.get('source')}")
        print(doc.page_content[:500])
        print("-" * 60)


def main() -> None:
    log("Bắt đầu build index...")
    docs = load_documents(DATA_DIR)
    log(f"Tổng số tài liệu gốc: {len(docs)}")

    vectorstore = build_vectorstore(docs)
    test_retrieval(vectorstore)

    log(f"Chroma DB đã lưu tại: {CHROMA_DIR.resolve()}")
    log("Hoàn tất.")


if __name__ == "__main__":
    main()