import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
BACKEND_DIR = SCRIPT_DIR.parent / "backend"
RESOURCES_DIR = SCRIPT_DIR / "resources"

if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from chunker import chunk  # noqa: E402
from embedder import embed_chunks  # noqa: E402
from pdfreader import read_pdf  # noqa: E402
from vectorstore import store_chunks  # noqa: E402


def ingest_pdf(pdf_file: Path, chunk_size: int = 500, chunk_overlap: int = 80):
    """Extract, chunk, embed, and store a single PDF file into ChromaDB."""
    print(f"\nProcessing: {pdf_file.name}")
    pages = read_pdf(str(pdf_file))

    chunks = chunk(
        pages,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )

    if not chunks:
        print(f"No chunks generated from '{pdf_file.name}'.")
        return

    embeddings = embed_chunks(chunks)
    print(f"  Total chunks: {len(chunks)}")
    print(f"  Embedding dimensions: {len(embeddings[0])}")

    store_chunks(chunks, embeddings, source_name=pdf_file.name)


def run(pdf_args=None):
    if pdf_args:
        pdf_files = [Path(arg).expanduser().resolve() for arg in pdf_args]
    else:
        pdf_files = sorted(RESOURCES_DIR.glob("*.pdf"))

    if not pdf_files:
        print(f"No PDF files found in '{RESOURCES_DIR}'.")
        return

    for pdf_file in pdf_files:
        ingest_pdf(pdf_file)


if __name__ == "__main__":
    run(sys.argv[1:])