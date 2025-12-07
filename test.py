"""Utility script to exercise the document-specific chunker on a sample PDF."""

from pathlib import Path

from chunk.document_chunk import DocumentChunker
from embed.embedding import embed_chunks_to_qdrant
COLLECTION_NAME = "insurance_docs_document_specific"

def main() -> None:
    pdf_path = Path("output/deepseek-ocr/epolicy_Extracted_47/epolicy_Extracted_47.md")
    chunker = DocumentChunker(
        max_chars=2000,
        min_chars=250,
        overlap=100,
        enable_embeddings=False,
    )
    chunks = chunker.chunk_file(str(pdf_path))

    print(f"Chunked {len(chunks)} segments from {pdf_path}.")
    preview_count =len(chunks)
    for idx in range(preview_count):
        chunk = chunks[idx]
        header = chunk.header or "<no header>"
        print(f"\n--- Chunk #{idx + 1} (header: {header}) ---")
        print(chunk.content[:2000].strip())
        print("..." if len(chunk.content) > 2000 else "")


    manager = embed_chunks_to_qdrant(
        chunks=chunks,
        collection_name=COLLECTION_NAME,
        embedding_model="text-embedding-3-small",
        embedding_provider="openai",
        use_local=False,
    )

    sample_query = "What coverage details are provided in this policy?"
    print(f"\nRunning similarity search for: {sample_query}\n")
    results = manager.similarity_search_with_score(sample_query, k=3)
    for rank, (doc, score) in enumerate(results, start=1):
        title = doc.metadata.get("header", "<no header>")
        print(f"Result {rank} | score={score:.4f} | header={title}")
        print(doc.page_content[:300].strip())
        print("-" * 60)


if __name__ == "__main__":
	main()
