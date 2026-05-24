# LLMOps Code Crash Course

This folder contains practical, documented starter code for the major LLMOps concepts discussed:

1. Traditional Data Engineering Layer
2. Document Ingestion
3. Medallion Architecture
4. Chunking
5. Embeddings
6. Vector Search
7. Retrieval-Augmented Generation
8. Prompt Engineering
9. Prompt Testing
10. Retrieval Testing
11. Safety Validation
12. Guardrails
13. Model Evaluation
14. Observability
15. FastAPI Serving Layer
16. CI/CD Example
17. Reranking
18. Prompt Compression
19. Semantic Caching
20. Context Pruning
21. Summarization
22. Hybrid Retrieval

The goal is to show how LLMs sit on top of strong data engineering, not instead of it.

## Suggested Usage

Install dependencies:

```bash
pip install -r requirements.txt
```

Run individual examples:

```bash
python 04_chunking.py
python 07_rag_pipeline.py
python 09_prompt_testing.py
python 17_reranking.py
python 22_hybrid_retrieval.py
```

Some files use mocked LLM/vector behavior so you can understand the architecture without needing paid APIs.
