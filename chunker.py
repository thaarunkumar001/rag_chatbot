from typing import List, Tuple

def chunk(pages: List[str], chunk_size: int=200, chunk_overlap: int=30)->List[str]:
    chunks:List[str]=[]
    full_text="".join(pages)
    text_length=len(full_text)

    if text_length==0:
        return chunks

    start=0
    while(start<text_length):
        end=min(start+chunk_size, text_length)
        chunk=full_text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end>=text_length:
            break
        
        start=end-chunk_overlap
        #print("New chunk creation in process from index: ", start)
    return chunks
