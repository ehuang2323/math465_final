#Download SciFact and cache normalized MiniLM embeddings of the corpus and test queries.
import numpy as np
from pathlib import Path

cache = Path(__file__).resolve().parent.parent / "data" / "embeddings" / "scifact"

def scifact_embeddings(model_name="sentence-transformers/all-MiniLM-L6-v2"):
    if (cache / "documents.npy").exists():
        return np.load(cache / "documents.npy"), np.load(cache / "queries.npy")
    import datasets
    from sentence_transformers import SentenceTransformer
    corpus = datasets.load_dataset("BeIR/scifact", "corpus")["corpus"]
    queries = datasets.load_dataset("BeIR/scifact", "queries")["queries"]
    qrels = datasets.load_dataset("BeIR/scifact-qrels")["test"]
    query_text = dict(zip([str(i) for i in queries["_id"]], queries["text"]))
    query_ids = sorted(set(str(i) for i in qrels["query-id"]), key=int)
    doc_texts = [(t + " " + x).strip() for t, x in zip(corpus["title"], corpus["text"])]
    model = SentenceTransformer(model_name)
    docs = model.encode(doc_texts, batch_size=64, show_progress_bar=True)
    queries = model.encode([query_text[q] for q in query_ids], batch_size=64)
    docs /= np.linalg.norm(docs, axis=1, keepdims=True)
    queries /= np.linalg.norm(queries, axis=1, keepdims=True)
    cache.mkdir(parents=True, exist_ok=True)
    np.save(cache / "documents.npy", docs.astype(np.float32))
    np.save(cache / "queries.npy", queries.astype(np.float32))
    return docs, queries
