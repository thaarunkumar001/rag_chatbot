from pdfreader import read_pdf
from chunker import chunk
from embedder import embed_chunks
from vectorstore import store_chunks

pdf_path = "resources/deep_learning.pdf"


def run():
    pages = read_pdf(pdf_path)

    chunks = chunk(
        pages,
        chunk_size=200,
        chunk_overlap=30
    )

    if not chunks:
        print("No chunks generated from the PDF.")
        return

    embeddings = embed_chunks(chunks)

    print("Total chunks:", len(chunks))
    print("Embedding dimensions:", len(embeddings[0]))

    store_chunks(chunks, embeddings)


if __name__ == "__main__":
    run()