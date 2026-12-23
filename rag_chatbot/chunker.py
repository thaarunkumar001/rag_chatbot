from typing import List


def chunk(
    pages: List[str],
    chunk_size: int = 500,
    chunk_overlap: int = 80,
) -> List[str]:
    """Split extracted PDF pages into overlapping word-boundary-aware chunks."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be a positive integer.")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be >= 0 and less than chunk_size.")

    chunks: List[str] = []
    full_text = "\n".join(pages)
    text_length = len(full_text)

    if text_length == 0:
        return chunks

    start = 0
    while start < text_length:
        end = min(start + chunk_size, text_length)

        # Avoid cutting mid-word by snapping backward within the last 20% of the window.
        if end < text_length:
            search_floor = start + int(chunk_size * 0.8)
            split_idx = -1
            for idx in range(end, search_floor - 1, -1):
                if full_text[idx].isspace():
                    split_idx = idx
                    break
            if split_idx > start:
                end = split_idx

        piece = full_text[start:end].strip()
        if piece:
            chunks.append(piece)

        if end >= text_length:
            break

        next_start = max(start + 1, end - chunk_overlap)
        start = next_start

    return chunks
