"""
04_chunking.py

Purpose:
Demonstrates chunking, which breaks large documents into smaller pieces for RAG.

Why chunking matters:
- LLMs have context limits.
- Vector databases retrieve chunks, not usually entire documents.
- Better chunks improve retrieval quality and reduce hallucinations.

This example uses simple word-based chunking. In production, you may use:
- recursive text splitters
- semantic chunking
- markdown-aware chunking
- table-aware chunking
"""


def chunk_text(text: str, chunk_size: int = 40, overlap: int = 10) -> list[str]:
    """
    Splits text into overlapping word chunks.

    Overlap helps preserve context across chunk boundaries.
    """
    words = text.split()
    chunks = []

    start = 0
    while start < len(words):
        end = start + chunk_size
        chunks.append(" ".join(words[start:end]))
        start += chunk_size - overlap

    return chunks


if __name__ == "__main__":
    sample_text = """
    Employees receive 15 vacation days per year after probation. Vacation requests
    should be submitted at least two weeks in advance. Managers are responsible for
    approving or rejecting requests based on team capacity and business needs.
    """

    for i, chunk in enumerate(chunk_text(sample_text, chunk_size=20, overlap=5), start=1):
        print(f"Chunk {i}: {chunk}\n")
