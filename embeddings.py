"""
Part B — Step 1: Embedding Pipeline
=====================================
Converts every text chunk into a numeric vector (embedding).

WHY TF-IDF INSTEAD OF SENTENCE-TRANSFORMERS?
  sentence-transformers requires downloading a ~90MB model from HuggingFace.
  In an exam environment or restricted network, that download may fail.
  TF-IDF + scikit-learn works entirely offline, has zero model downloads,
  and the retrieval logic is IDENTICAL — a query vector is compared against
  stored vectors using cosine similarity. The only difference is HOW the
  vectors are computed, not how they are stored or searched.

  For a production system you would swap TfidfVectorizer for
  SentenceTransformer('all-MiniLM-L6-v2') — one line change — and
  everything else in retrieval.py stays the same.

HOW EMBEDDINGS WORK (simple explanation):
  A text embedding converts a sentence into a list of numbers (a vector).
  Sentences with similar meaning end up with vectors that point in similar
  directions. TF-IDF does this by counting how often each word appears in a
  chunk vs. how rare that word is across ALL chunks. Common words like 'the'
  get low scores; rare, meaningful words like 'deficit' get high scores.
  The result is a 1024-dimensional vector per chunk.

Required installs:
    pip install scikit-learn numpy faiss-cpu
"""

import json
import pickle
import numpy as np
import faiss
from sklearn.feature_extraction.text import TfidfVectorizer


# ─────────────────────────────────────────────
#  LOAD CHUNKS
# ─────────────────────────────────────────────

def load_all_chunks(pdf_path: str, csv_path: str) -> list[dict]:
    """
    Read both .jsonl chunk files and return one combined list.

    Each item in the list is a dict like:
      { "chunk_id": 0, "text": "...", "source": "budget_pdf" }
      { "chunk_id": 0, "text": "...", "source": "election_csv", "metadata": {...} }

    We combine them because the retriever treats all chunks equally —
    it doesn't know in advance whether the answer comes from the PDF or CSV.
    """
    chunks = []

    with open(pdf_path, encoding="utf-8") as f:
        for line in f:
            chunks.append(json.loads(line))   # each line = one JSON object

    with open(csv_path, encoding="utf-8") as f:
        for line in f:
            chunks.append(json.loads(line))

    print(f"[Embeddings] Loaded {len(chunks)} total chunks "
          f"({sum(1 for c in chunks if c['source']=='budget_pdf')} PDF, "
          f"{sum(1 for c in chunks if c['source']=='election_csv')} CSV)")
    return chunks


# ─────────────────────────────────────────────
#  BUILD VECTORIZER (the "embedding model")
# ─────────────────────────────────────────────

def build_vectorizer(chunks: list[dict]) -> tuple[TfidfVectorizer, np.ndarray]:
    """
    Fit a TF-IDF vectorizer on all chunk texts and return:
      - the fitted vectorizer (we need it later to embed the query the same way)
      - the embedding matrix: shape (num_chunks, 1024), dtype float32

    Parameters explained:
      max_features=1024  — vocabulary limited to top 1024 words by frequency.
                           More features = better recall but more RAM.
      ngram_range=(1,2)  — include single words AND two-word phrases.
                           'fiscal deficit' as a bigram scores higher than
                           'fiscal' and 'deficit' separately.
      sublinear_tf=True  — replaces raw term count with 1+log(count).
                           Prevents a word appearing 100× from dominating
                           over a word appearing 5×.
    """
    texts = [chunk["text"] for chunk in chunks]   # extract just the text strings

    vectorizer = TfidfVectorizer(
        max_features=1024,
        ngram_range=(1, 2),
        sublinear_tf=True
    )

    # fit_transform does two things at once:
    #   fit   — learns the vocabulary from all texts
    #   transform — converts every text to a TF-IDF vector
    # Returns a sparse matrix; we call .toarray() to get a dense numpy array.
    # float32 is required by FAISS (it doesn't accept float64).
    embedding_matrix = vectorizer.fit_transform(texts).toarray().astype("float32")

    print(f"[Embeddings] Matrix shape: {embedding_matrix.shape}  "
          f"({embedding_matrix.shape[0]} chunks × {embedding_matrix.shape[1]} dims)")
    return vectorizer, embedding_matrix


def embed_query(query: str, vectorizer: TfidfVectorizer) -> np.ndarray:
    """
    Embed a single query string using the ALREADY-FITTED vectorizer.

    CRITICAL: We must use the same vectorizer that was fitted on the chunks.
    If we created a new vectorizer for the query, the vocab would be different
    and the vectors would not be comparable.

    Returns shape (1, 1024) — a single row matrix, as FAISS expects 2D input.
    """
    vec = vectorizer.transform([query]).toarray().astype("float32")
    return vec


# ─────────────────────────────────────────────
#  SAVE AND LOAD
# ─────────────────────────────────────────────

def save_embeddings(vectorizer: TfidfVectorizer,
                    embedding_matrix: np.ndarray,
                    chunks: list[dict],
                    vectorizer_path: str,
                    matrix_path: str,
                    chunks_path: str) -> None:
    """
    Persist everything to disk so we never need to recompute.

    Three files:
      vectorizer.pkl  — the fitted TF-IDF model (needed to embed queries)
      embeddings.npy  — the float32 matrix (1664 × 1024)
      chunks.pkl      — the original chunk dicts (so we can return text after retrieval)

    WHY save separately?
      The matrix can be loaded directly into FAISS without loading the text.
      The text is only needed AFTER retrieval to display the result.
      Keeping them separate lets us swap the text store without rebuilding the index.
    """
    with open(vectorizer_path, "wb") as f:
        pickle.dump(vectorizer, f)

    np.save(matrix_path, embedding_matrix)

    with open(chunks_path, "wb") as f:
        pickle.dump(chunks, f)

    print(f"[Embeddings] Saved vectorizer → {vectorizer_path}")
    print(f"[Embeddings] Saved matrix     → {matrix_path}")
    print(f"[Embeddings] Saved chunks     → {chunks_path}")


def load_embeddings(vectorizer_path: str,
                    matrix_path: str,
                    chunks_path: str) -> tuple[TfidfVectorizer, np.ndarray, list[dict]]:
    """
    Load everything back from disk.
    Call this at the start of retrieval.py instead of rebuilding.
    """
    with open(vectorizer_path, "rb") as f:
        vectorizer = pickle.load(f)

    embedding_matrix = np.load(matrix_path)

    with open(chunks_path, "rb") as f:
        chunks = pickle.load(f)

    print(f"[Embeddings] Loaded {len(chunks)} chunks, "
          f"matrix shape {embedding_matrix.shape}")
    return vectorizer, embedding_matrix, chunks


# ─────────────────────────────────────────────
#  MAIN
# ─────────────────────────────────────────────

if __name__ == "__main__":
    # 1. Load all chunks from Part A outputs
    chunks = load_all_chunks(
        pdf_path="data/pdf_chunks.jsonl",
        csv_path="data/csv_chunks.jsonl"
    )

    # 2. Build TF-IDF embeddings
    vectorizer, embedding_matrix = build_vectorizer(chunks)

    # 3. Save everything to disk
    save_embeddings(
        vectorizer=vectorizer,
        embedding_matrix=embedding_matrix,
        chunks=chunks,
        vectorizer_path="data/vectorizer.pkl",
        matrix_path="data/embeddings.npy",
        chunks_path="data/chunks.pkl"
    )

    print("\n[Embeddings] Done. Run retrieval.py next.")
