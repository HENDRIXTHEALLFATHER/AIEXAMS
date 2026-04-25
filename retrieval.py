"""
Part B — Steps 2, 3, 4, 5: Retrieval System
=============================================
Builds a FAISS index, retrieves top-k chunks, scores them,
and extends retrieval with Hybrid Search (Option C).

WHAT FAISS DOES:
  FAISS (Facebook AI Similarity Search) is a library that stores vectors
  and answers the question "which stored vector is closest to this query vector?"
  very efficiently — even over millions of vectors.

  We use IndexFlatIP (Inner Product index):
    - "Flat" means it checks every single stored vector (exact search, not approximate).
    - "IP" means Inner Product — when vectors are L2-normalised to unit length,
      inner product equals cosine similarity. So score=1.0 means identical,
      score=0.0 means completely unrelated.

  WHY FAISS OVER A SIMPLE NUMPY LOOP?
    A numpy loop computes similarity one-by-one in Python.
    FAISS does the same computation in C++, batched across all vectors at once.
    For 1664 vectors the difference is small; for 1,000,000 vectors it matters.
    Using FAISS now means the code scales without rewriting.

Required installs:
    pip install scikit-learn numpy faiss-cpu
"""

import pickle
import re
import numpy as np
import faiss
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Import our own embedding functions (same project, no framework)
from embeddings import load_embeddings, embed_query


# ─────────────────────────────────────────────
#  STEP 2: BUILD FAISS INDEX
# ─────────────────────────────────────────────

def build_faiss_index(embedding_matrix: np.ndarray) -> faiss.IndexFlatIP:
    """
    Create a FAISS index and add all chunk embeddings to it.

    Args:
        embedding_matrix: shape (num_chunks, dim), float32

    Returns:
        A FAISS index that is ready to search.

    How it works line by line:
      1. faiss.normalize_L2(matrix)
            Divides every row vector by its own length (L2 norm).
            After this step every vector has length exactly 1.0.
            This is necessary because Inner Product on unit vectors = cosine similarity.
            Without normalisation, longer documents would score higher just because
            they have more words — not because they're more relevant.

      2. IndexFlatIP(dim)
            Creates an exact flat index using Inner Product similarity.
            'dim' = number of dimensions (1024 in our case).

      3. index.add(matrix)
            Stores all the normalised vectors inside the index.
            After this, index.ntotal == number of chunks.
    """
    # Step 1: normalise — modifies embedding_matrix IN PLACE
    # We copy first so the original matrix on disk is not changed
    matrix = embedding_matrix.copy()
    faiss.normalize_L2(matrix)

    # Step 2: create index — dimensionality must match embedding dim
    dim = matrix.shape[1]
    index = faiss.IndexFlatIP(dim)

    # Step 3: add all vectors
    index.add(matrix)

    print(f"[FAISS] Index built with {index.ntotal} vectors, dim={dim}")
    return index


# ─────────────────────────────────────────────
#  STEP 3 & 4: TOP-K RETRIEVAL WITH SCORES
# ─────────────────────────────────────────────

def retrieve(query: str,
             index: faiss.IndexFlatIP,
             vectorizer: TfidfVectorizer,
             chunks: list[dict],
             top_k: int = 5) -> list[dict]:
    """
    Convert a query to a vector, search FAISS, return top-k results with scores.

    Args:
        query:      The user's natural language question.
        index:      The pre-built FAISS index (from build_faiss_index).
        vectorizer: The fitted TF-IDF model (same one used to build the index).
        chunks:     List of all chunk dicts (to look up text by index).
        top_k:      How many results to return.

    Returns:
        List of dicts, each containing:
          - rank          : 1-based position (1 = most similar)
          - score         : cosine similarity (0.0 to 1.0)
          - text          : the chunk text
          - source        : 'budget_pdf' or 'election_csv'
          - chunk_id      : original chunk id from Part A

    WHY top_k=5?
      Returning 5 chunks gives the LLM enough context to answer most questions
      without overwhelming the prompt with irrelevant text. If k is too small
      (k=1), one bad retrieval gives a wrong answer. If k is too large (k=20),
      the LLM receives noisy chunks that confuse it. k=5 is the standard
      starting point in RAG literature.
    """
    # --- Embed the query ---
    query_vec = embed_query(query, vectorizer)   # shape (1, 1024)

    # Normalise query vector the same way we normalised the index vectors
    faiss.normalize_L2(query_vec)

    # --- Search FAISS ---
    # index.search returns two arrays:
    #   distances (D): shape (1, top_k) — the similarity scores
    #   indices   (I): shape (1, top_k) — which chunks matched
    # We take [0] to unwrap the outer dimension (we only have 1 query)
    distances, indices = index.search(query_vec, top_k)
    scores = distances[0]    # array of top_k scores
    hits   = indices[0]      # array of top_k chunk positions

    # --- Build results list ---
    results = []
    for rank, (chunk_idx, score) in enumerate(zip(hits, scores), start=1):
        chunk = chunks[chunk_idx]   # look up the original chunk dict

        results.append({
            "rank":     rank,
            "score":    float(score),    # convert numpy float to plain Python float
            "text":     chunk["text"],
            "source":   chunk["source"],
            "chunk_id": chunk["chunk_id"],
        })

    return results


def display_results(query: str, results: list[dict]) -> None:
    """Pretty-print retrieval results for inspection or debugging."""
    print(f"\n{'='*70}")
    print(f"QUERY: {query}")
    print(f"{'='*70}")
    for r in results:
        print(f"\n  Rank {r['rank']} | Score: {r['score']:.4f} | Source: {r['source']}")
        print(f"  {'-'*60}")
        # Print up to 300 chars of the chunk text
        snippet = r["text"].replace("\n", " ")[:300]
        print(f"  {snippet}…")


# ─────────────────────────────────────────────
#  STEP 5: HYBRID SEARCH (OPTION C)
# ─────────────────────────────────────────────
#
# WHY HYBRID SEARCH?
#   Pure vector search (FAISS) fails on exact keyword queries.
#   Example: "How many votes did Mahama get in Ashanti in 2020?"
#   The word "Ashanti" might not score well in TF-IDF if there are many regions.
#   Keyword search (BM25-style) finds exact word matches instantly.
#
#   Hybrid search combines BOTH:
#     final_score = alpha * vector_score + (1 - alpha) * keyword_score
#
#   This way, a result that scores well on EITHER measure rises to the top.
#   alpha=0.6 means we trust vector similarity slightly more than keyword matching.

def keyword_scores(query: str, chunks: list[dict]) -> np.ndarray:
    """
    Compute a simple keyword match score for each chunk.

    Method: count how many unique query words appear in each chunk text.
    Normalise by the number of query words so the score is in [0, 1].

    This is simpler than BM25 but easy to explain in an exam.
    BM25 would add length normalisation and term saturation — the logic is
    the same, just with two extra tuning parameters.

    Args:
        query:  The user query string.
        chunks: All chunk dicts.

    Returns:
        numpy array of shape (num_chunks,) with scores in [0, 1].
    """
    # Tokenise query: lowercase, split on non-alphanumeric characters
    query_words = set(re.findall(r"\w+", query.lower()))

    if not query_words:
        # Empty query — return zero scores
        return np.zeros(len(chunks))

    scores = np.zeros(len(chunks))

    for i, chunk in enumerate(chunks):
        chunk_text_lower = chunk["text"].lower()
        # Count how many unique query words appear in this chunk
        matched = sum(1 for word in query_words if word in chunk_text_lower)
        # Normalise: perfect score = all query words present
        scores[i] = matched / len(query_words)

    return scores


def hybrid_retrieve(query: str,
                    index: faiss.IndexFlatIP,
                    vectorizer: TfidfVectorizer,
                    chunks: list[dict],
                    top_k: int = 5,
                    alpha: float = 0.6) -> list[dict]:
    """
    Hybrid retrieval: combines vector similarity and keyword matching.

    Args:
        query:  User question.
        index:  FAISS index (vector side).
        vectorizer: Fitted TF-IDF model.
        chunks: All chunks.
        top_k:  Number of results to return.
        alpha:  Weight of vector score (1-alpha goes to keyword score).
                alpha=1.0 → pure vector search
                alpha=0.0 → pure keyword search
                alpha=0.6 → recommended blend

    How it works:
      1. Get vector similarity for ALL chunks (not just top-k) so we can blend.
         We do this by searching for top-k = len(chunks).
      2. Get keyword scores for all chunks.
      3. Combine: hybrid_score = alpha * vector_score + (1-alpha) * keyword_score
      4. Sort by hybrid_score and return top_k.
    """
    # --- Step 1: Vector scores for ALL chunks ---
    query_vec = embed_query(query, vectorizer)
    faiss.normalize_L2(query_vec)

    # Retrieve ALL chunks to get full vector score distribution
    n_chunks = len(chunks)
    distances, indices = index.search(query_vec, n_chunks)

    # distances[0] and indices[0] are in ORDER of similarity (best first)
    # We need to map them back to the original chunk positions.
    # Create an array of size n_chunks where position i = vector score for chunk i
    vector_score_map = np.zeros(n_chunks)
    for chunk_pos, score in zip(indices[0], distances[0]):
        vector_score_map[chunk_pos] = score

    # --- Step 2: Keyword scores ---
    kw_scores = keyword_scores(query, chunks)   # shape (n_chunks,)

    # --- Step 3: Combine ---
    hybrid = alpha * vector_score_map + (1 - alpha) * kw_scores

    # --- Step 4: Rank and return top_k ---
    # argsort returns indices that SORT the array ascending
    # [::-1] reverses it to descending (best first)
    ranked_positions = np.argsort(hybrid)[::-1][:top_k]

    results = []
    for rank, pos in enumerate(ranked_positions, start=1):
        chunk = chunks[pos]
        results.append({
            "rank":          rank,
            "score":         float(hybrid[pos]),
            "vector_score":  float(vector_score_map[pos]),
            "keyword_score": float(kw_scores[pos]),
            "text":          chunk["text"],
            "source":        chunk["source"],
            "chunk_id":      chunk["chunk_id"],
        })

    return results


def display_hybrid_results(query: str, results: list[dict]) -> None:
    """Pretty-print hybrid results showing both score components."""
    print(f"\n{'='*70}")
    print(f"HYBRID QUERY: {query}")
    print(f"{'='*70}")
    for r in results:
        print(f"\n  Rank {r['rank']} | "
              f"Hybrid: {r['score']:.4f} | "
              f"Vector: {r['vector_score']:.4f} | "
              f"Keyword: {r['keyword_score']:.4f} | "
              f"Source: {r['source']}")
        print(f"  {'-'*60}")
        snippet = r["text"].replace("\n", " ")[:300]
        print(f"  {snippet}…")


# ─────────────────────────────────────────────
#  STEP 6: FAILURE CASES AND FIXES
# ─────────────────────────────────────────────

def demonstrate_failures(index, vectorizer, chunks):
    """
    Show two concrete retrieval failures, explain why they happen,
    and demonstrate the fix using hybrid search.

    FAILURE 1: Exact Name Query — "Limann"
      Peter Limann is a real presidential candidate in the CSV data.
      Pure TF-IDF vector search may miss him because:
        - 'Limann' is a rare word.
        - The TF-IDF vocabulary is capped at 1024 features.
        - If 'Limann' didn't make the top-1024, it gets a zero score everywhere.
      The hybrid keyword search finds it because it scans the raw text directly.

    FAILURE 2: Paraphrase Query — "government borrowing costs"
      The budget uses 'debt service obligations', not 'borrowing costs'.
      Vector search with TF-IDF finds similar vocabulary, not similar meaning.
      A sentence-transformers model would handle this; TF-IDF partly handles it
      through bigrams, but semantic paraphrases remain a weakness.
      Hybrid helps by boosting any chunk containing the word 'government'
      or 'costs', partially compensating.
    """
    print("\n" + "#"*70)
    print("# FAILURE CASE DEMONSTRATIONS")
    print("#"*70)

    # ── FAILURE 1 ──────────────────────────────────────────────────────────
    print("\n--- FAILURE 1: Rare Proper Name ('Limann') ---")
    print("PROBLEM: If 'limann' is not in the TF-IDF vocabulary (top-1024 words),")
    print("         pure vector search returns zero score for all relevant chunks.")

    query_f1 = "Limann presidential election results"

    print("\n[Pure Vector Search]")
    vec_results = retrieve(query_f1, index, vectorizer, chunks, top_k=3)
    display_results(query_f1, vec_results)

    print("\n[Hybrid Search — FIX]")
    hybrid_results = hybrid_retrieve(query_f1, index, vectorizer, chunks, top_k=3)
    display_hybrid_results(query_f1, hybrid_results)

    print("\nEXPLANATION: Hybrid keyword search scans raw text for 'limann'")
    print("directly, bypassing the vocabulary limitation of TF-IDF.")

    # ── FAILURE 2 ──────────────────────────────────────────────────────────
    print("\n--- FAILURE 2: Semantic Paraphrase ('borrowing costs' vs 'debt service') ---")
    print("PROBLEM: The query uses different words than the source document.")
    print("         TF-IDF has zero score for words not in both the query and chunk.")

    query_f2 = "What are the government borrowing costs for 2025?"

    print("\n[Pure Vector Search]")
    vec_results2 = retrieve(query_f2, index, vectorizer, chunks, top_k=3)
    display_results(query_f2, vec_results2)

    print("\n[Hybrid Search with ngram boost — FIX]")
    hybrid_results2 = hybrid_retrieve(query_f2, index, vectorizer, chunks, top_k=3, alpha=0.5)
    display_hybrid_results(query_f2, hybrid_results2)

    print("\nEXPLANATION: Lowering alpha to 0.5 gives more weight to keyword overlap.")
    print("'government' and '2025' appear in both query and relevant chunks,")
    print("partially rescuing results. A semantic model (sentence-transformers)")
    print("would fully solve this — it understands 'borrowing costs' ≈ 'debt service'.")
    print("TF-IDF cannot make that leap without synonym expansion.")


# ─────────────────────────────────────────────
#  MAIN — run this file directly to test
# ─────────────────────────────────────────────

if __name__ == "__main__":
    # Load embeddings from disk (built by embeddings.py)
    vectorizer, embedding_matrix, chunks = load_embeddings(
        vectorizer_path="data/vectorizer.pkl",
        matrix_path="data/embeddings.npy",
        chunks_path="data/chunks.pkl"
    )

    # Build FAISS index
    index = build_faiss_index(embedding_matrix)

    # ── Test 1: Standard retrieval ──
    print("\n\n=== STANDARD RETRIEVAL TESTS ===")

    display_results(
        "How many votes did Mahama get in 2020?",
        retrieve("How many votes did Mahama get in 2020?", index, vectorizer, chunks, top_k=5)
    )

    display_results(
        "What is Ghana's fiscal deficit target for 2025?",
        retrieve("What is Ghana's fiscal deficit target for 2025?", index, vectorizer, chunks, top_k=5)
    )

    display_results(
        "NPP votes in Ashanti region",
        retrieve("NPP votes in Ashanti region", index, vectorizer, chunks, top_k=5)
    )

    # ── Test 2: Hybrid retrieval ──
    print("\n\n=== HYBRID RETRIEVAL TESTS ===")

    display_hybrid_results(
        "infrastructure spending allocation budget 2025",
        hybrid_retrieve("infrastructure spending allocation budget 2025",
                        index, vectorizer, chunks, top_k=5)
    )

    display_hybrid_results(
        "Akufo Addo votes Greater Accra region 2016",
        hybrid_retrieve("Akufo Addo votes Greater Accra region 2016",
                        index, vectorizer, chunks, top_k=5)
    )

    # ── Test 3: Failure cases ──
    demonstrate_failures(index, vectorizer, chunks)
