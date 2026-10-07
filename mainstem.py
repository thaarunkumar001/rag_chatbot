from pdfreader import read_pdf
from chunker import chunk

pdf_path="resources/deep_learning.pdf"

def run():
    pages=read_pdf(pdf_path)
    chunks=chunk(pages, chunk_size=200, chunk_overlap=30)
    print("Total chunks created:", len(chunks))
    print("First chunk:", chunks[0])

if __name__=="__main__":
    run()