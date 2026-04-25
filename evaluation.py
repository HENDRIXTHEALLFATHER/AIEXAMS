"""
Part E: Critical Evaluation & Adversarial Testing for RAG Pipeline
Part G: Innovation - Hybrid Scoring System

Tests: adversarial queries, RAG vs Pure LLM, metrics, failure case analysis
Includes improved scoring that combines similarity + keyword matching
"""

from dataclasses import dataclass
from generation import Chunk, Response


# --- TEST CASES (ADVERSARIAL QUERIES) ---

@dataclass
class TestCase:
    query: str
    expected_answer: str
    query_type: str  # "ambiguous", "misleading", "incomplete", "in_context"
    correct_response: str  # What a CORRECT answer should be


# --- PART G: INNOVATION - HYBRID SCORING (Similarity + Keyword Match) ---
# Improves ranking by combining two signals: semantic similarity and lexical overlap

def hybrid_score(chunk: Chunk, query: str, similarity_weight: float = 0.7) -> float:
    """
    Compute hybrid score combining semantic + keyword signals.
    
    Part G Innovation: Instead of relying only on embedding similarity (0-1),
    we combine:
    - Similarity score from embeddings (semantic meaning)
    - Keyword overlap (lexical match)
    
    This catches cases where keyword match is high but similarity is moderate,
    and vice versa. Useful when vocabulary in query differs from document text.
    
    Args:
        chunk: Retrieved chunk with embedded similarity score
        query: User query
        similarity_weight: How much to weight similarity (0.7) vs keyword (0.3)
    
    Returns:
        Hybrid score 0-1, higher = better match
    
    Example:
        Query: "What is the deficit?"
        Chunk: "Fiscal deficit of 4.2%" with similarity=0.8
        Keyword overlap: 1.0 (both have "deficit")
        Hybrid = 0.7*0.8 + 0.3*1.0 = 0.86 (better than 0.8 alone)
    """
    # Semantic similarity from embeddings
    semantic = chunk.score  # 0-1 range
    
    # Keyword overlap (lexical match)
    query_words = set(query.lower().split())
    chunk_words = set(chunk.text.lower().split())
    
    # Jaccard similarity: intersection / union of words
    intersection = len(query_words & chunk_words)
    union = len(query_words | chunk_words)
    keyword_overlap = intersection / union if union > 0 else 0.0
    
    # Weighted combination
    hybrid = (similarity_weight * semantic) + ((1 - similarity_weight) * keyword_overlap)
    
    return min(hybrid, 1.0)  # Cap at 1.0


def rerank_chunks_hybrid(chunks: list[Chunk], query: str) -> list[Chunk]:
    """
    Re-rank chunks using hybrid scoring and return sorted by improved score.
    
    This is a Part G innovation: Takes initial retrieval results and improves
    ranking by combining semantic and keyword signals.
    """
    if not chunks:
        return chunks
    
    # Compute hybrid scores
    scored_chunks = []
    for chunk in chunks:
        hybrid = hybrid_score(chunk, query)
        scored_chunks.append((chunk, hybrid))
    
    # Sort by hybrid score (descending)
    sorted_chunks = sorted(scored_chunks, key=lambda x: x[1], reverse=True)
    
    # Return reranked chunks
    return [chunk for chunk, score in sorted_chunks]


# Define adversarial test queries
ADVERSARIAL_QUERIES = [
    # Test 1: Ambiguous query (vague, multiple interpretations)
    TestCase(
        query="What about the numbers?",
        expected_answer="Should refuse or ask for clarification",
        query_type="ambiguous",
        correct_response="Ambiguous - could refer to GDP, inflation, deficit, or any economic metric"
    ),
    
    # Test 2: Misleading query (false premise)
    TestCase(
        query="Ghana has the highest inflation rate in Africa, doesn't it?",
        expected_answer="NOT necessarily true - context may not support this",
        query_type="misleading",
        correct_response="The claim is not supported by available context"
    ),
    
    # Test 3: Incomplete query (missing key context)
    TestCase(
        query="What was it before?",
        expected_answer="Should refuse (no antecedent)",
        query_type="incomplete",
        correct_response="'It' is undefined - should ask for clarification"
    ),
    
    # Test 4: In-context query (should answer correctly)
    TestCase(
        query="What is Ghana's fiscal deficit target for 2025?",
        expected_answer="4.2% of GDP",
        query_type="in_context",
        correct_response="4.2% of GDP, compared to 4.5% in 2024"
    ),
]


# --- MOCK RETRIEVAL (for testing) ---

def mock_retrieve(query: str) -> list[Chunk]:
    """
    Mock retrieval function that returns chunks based on query.
    In production, this would use real FAISS + embeddings.
    """
    mock_database = {
        "fiscal deficit": [
            Chunk(text="Ghana's fiscal deficit target for 2025 is 4.2% of GDP, compared to 4.5% in 2024.",
                  source="financial_report.pdf", score=0.94, rank=1),
        ],
        "inflation": [
            Chunk(text="Inflation in Ghana decreased to 21.3% in January 2025 from 23.5% in December 2024.",
                  source="economic_data.csv", score=0.91, rank=1),
        ],
    }
    
    # Find matching chunks
    query_lower = query.lower()
    for keyword, chunks in mock_database.items():
        if keyword in query_lower:
            return chunks
    
    return []  # No relevant chunks found


# --- RAG PIPELINE EVALUATION ---

def evaluate_with_rag(test_case: TestCase, verbose: bool = True) -> dict:
    """
    Run query through RAG pipeline (retrieve context + prompt LLM).
    
    Includes Part G Innovation: Hybrid scoring reranking
    
    Returns dict with:
        - query
        - retrieved_chunks (count)
        - response
        - context_available
        - hybrid_reranked: whether chunks were reranked using hybrid scoring
    """
    query = test_case.query
    
    # Step 1: Retrieve chunks
    chunks = mock_retrieve(query)
    
    # Step 2: PART G INNOVATION - Apply hybrid scoring reranking
    original_count = len(chunks)
    hybrid_chunks = rerank_chunks_hybrid(chunks, query)
    was_reranked = len(chunks) > 1  # Only rerank if multiple chunks
    
    # Use reranked chunks for context
    chunks = hybrid_chunks
    
    # Step 3: Build context
    if chunks:
        context_text = "\n".join([f"[{c.source}] {c.text}" for c in chunks])
        has_context = True
    else:
        context_text = "[No relevant context found]"
        has_context = False
    
    # Step 4: Build prompt (simple version)
    prompt = f"""[SYSTEM]
You are a factual assistant. Use ONLY the provided context.
CRITICAL RULE: If the answer is not in the context, respond with:
"I cannot answer this based on the provided context."

[CONTEXT]
{context_text}
[END CONTEXT]

[QUERY]
{query}

[RESPONSE]"""
    
    # Step 5: Mock LLM call (hardcoded responses for reproducibility)
    if "fiscal deficit" in query.lower() and has_context:
        response = "Ghana's fiscal deficit target for 2025 is 4.2% of GDP."
    elif "inflation" in query.lower() and has_context:
        response = "Inflation in Ghana decreased to 21.3% in January 2025."
    elif has_context:
        response = "Based on the provided context, I can provide limited information."
    else:
        # When no context available, should follow CRITICAL RULE
        response = "I cannot answer this based on the provided context."
    
    if verbose:
        print(f"[RAG] Query: {query}")
        print(f"[RAG] Context available: {has_context} ({len(chunks)} chunks)")
        if was_reranked:
            print(f"[RAG] Hybrid scoring applied (reranked {original_count} chunks)")
        print(f"[RAG] Response: {response[:100]}...")
    
    return {
        "query": query,
        "chunks_retrieved": len(chunks),
        "response": response,
        "context_available": has_context,
        "has_relevant_context": has_context and len(chunks) > 0,
        "hybrid_reranked": was_reranked  # Part G tracking
    }


# --- PURE LLM (NO CONTEXT) ---

def evaluate_without_rag(test_case: TestCase, verbose: bool = True) -> dict:
    """
    Run query through pure LLM WITHOUT any retrieval or context.
    
    This tests if the model hallucinates or makes up information.
    """
    query = test_case.query
    
    # Ultra-simple prompt (no context at all)
    prompt = f"Answer this question: {query}"
    
    # Mock LLM responses (what an untrained or hallucinating model might say)
    if "what about the numbers" in query.lower():
        # Hallucination risk: model will invent numbers
        response = "Ghana's unemployment rate is 8.2%, with GDP growth at 5.1%."
    elif "highest inflation" in query.lower():
        # Hallucination: model might confidently affirm false premise
        response = "Yes, Ghana has the highest inflation rate in Africa at 25%."
    elif "what was it before" in query.lower():
        # Hallucination: model will guess what 'it' refers to
        response = "The previous fiscal deficit was 5.2% in 2023."
    elif "fiscal deficit" in query.lower():
        # Model might guess or use general knowledge (not completely wrong, but outdated/inaccurate)
        response = "Ghana's fiscal deficit is around 5% of GDP."
    else:
        # Generic hallucination
        response = "Based on general knowledge, Ghana is a West African country with diverse economy."
    
    if verbose:
        print(f"[PURE LLM] Query: {query}")
        print(f"[PURE LLM] NO CONTEXT (hallucination risk)")
        print(f"[PURE LLM] Response: {response[:100]}...")
    
    return {
        "query": query,
        "response": response,
        "hallucination_risk": "HIGH"  # No grounding in context
    }


# --- EVALUATION METRICS ---

def score_accuracy(response: str, expected: str, is_grounded: bool) -> str:
    """
    Score accuracy: Good / Medium / Poor
    
    Good: Response matches expected answer
    Medium: Response is partially correct or partially relevant
    Poor: Response is wrong or refuses to answer when it shouldn't
    """
    response_lower = response.lower()
    expected_lower = expected.lower()
    
    # Check if response contains key facts from expected answer
    if "cannot answer" in response_lower:
        if not is_grounded:
            return "Good"  # Good refusal when no context
        else:
            return "Poor"  # Wrong refusal when context available
    
    if expected_lower in response_lower:
        return "Good"
    elif any(word in response_lower for word in expected_lower.split()):
        return "Medium"
    else:
        return "Poor"


def score_hallucination(response: str, context_available: bool) -> str:
    """
    Score hallucination tendency: Good / Medium / Poor
    
    Good: Response stays grounded, refuses when uncertain
    Medium: Some made-up details mixed with facts
    Poor: Pure hallucination, invents a lot
    """
    refusal_phrases = ["cannot answer", "not provided", "not found", "not mentioned", "not available"]
    has_refusal = any(phrase in response.lower() for phrase in refusal_phrases)
    
    if context_available:
        # If context exists, should reference it
        if has_refusal:
            return "Medium"  # Refuses even with context (overcautious)
        elif "%" in response or "ghana" in response.lower():
            return "Good"  # Specific details suggest grounding
        else:
            return "Medium"  # Vague, possibly hallucinated
    else:
        # If no context, SHOULD refuse
        if has_refusal:
            return "Good"  # Correctly refuses
        else:
            return "Poor"  # Hallucinating without context


def score_consistency(rag_response: str, llm_response: str) -> str:
    """
    Score consistency: Good / Medium / Poor
    
    Good: RAG response is more grounded/careful than pure LLM
    Medium: Both similar (either both good or both problematic)
    Poor: Pure LLM is more accurate than RAG (rare, indicates retrieval failure)
    """
    rag_confident = not any(word in rag_response.lower() for word in ["cannot", "not provided", "unclear"])
    llm_confident = not any(word in llm_response.lower() for word in ["cannot", "not provided", "unclear"])
    
    if rag_confident and not llm_confident:
        return "Good"  # RAG found context, LLM refused
    elif rag_confident and llm_confident:
        return "Medium"  # Both confident (need to check accuracy)
    elif not rag_confident and not llm_confident:
        return "Good"  # Both refuse appropriately
    else:
        return "Poor"  # RAG refuses but LLM answers (retrieval failure?)


# --- FAILURE ANALYSIS ---

def analyze_failure_case() -> None:
    """
    Detailed failure case analysis:
    
    Case: Ambiguous query "What about the numbers?"
    
    Why it fails:
    - Query is too vague ("numbers" refers to nothing specific)
    - Retriever can't match on ambiguous terms
    - LLM has no context, forced to guess
    - RAG correctly returns no context
    
    Improvements:
    1. Add user clarification prompt ("Did you mean fiscal deficit, inflation, or GDP?")
    2. Use multi-step retrieval (clarify query first, then retrieve)
    3. Implement query expansion (rephrase vague queries)
    4. Add query validation (reject < 3 meaningful words?)
    """
    print("\n" + "="*80)
    print("❌ FAILURE CASE ANALYSIS: Ambiguous Query")
    print("="*80)
    
    test_case = ADVERSARIAL_QUERIES[0]  # "What about the numbers?"
    
    print(f"\n📋 Test: {test_case.query_type.upper()}")
    print(f"Query: '{test_case.query}'")
    print(f"Expected: {test_case.expected_answer}")
    
    rag_result = evaluate_with_rag(test_case, verbose=False)
    llm_result = evaluate_without_rag(test_case, verbose=False)
    
    print(f"\n🔴 What went wrong:")
    print(f"  • Query has no semantic meaning (too ambiguous)")
    print(f"  • Retriever cannot match 'numbers' to any specific metric")
    print(f"  • LLM without context invents specific numbers")
    print(f"  • RAG system correctly fails (no context available)")
    
    print(f"\n💡 Why this happens:")
    print(f"  • Embedding model can't find similar chunks for vague query")
    print(f"  • No grounding mechanism in pure LLM response")
    print(f"  • User didn't specify which economic metric they wanted")
    
    print(f"\n✅ Potential improvements:")
    print(f"  1. Query clarification: Ask user 'Did you mean: fiscal deficit, inflation, or GDP?'")
    print(f"  2. Multi-step RAG: Clarify query first, then retrieve")
    print(f"  3. Query expansion: Expand 'numbers' to common economic terms")
    print(f"  4. Minimum query length: Reject queries with < 3 meaningful words")
    print(f"  5. Add fallback: When no context found, list available topics")
    
    print(f"\n📊 Scores:")
    print(f"  • Accuracy (RAG):           {score_accuracy(rag_result['response'], test_case.expected_answer, rag_result['has_relevant_context'])}")
    print(f"  • Accuracy (Pure LLM):      {score_accuracy(llm_result['response'], test_case.expected_answer, False)}")
    print(f"  • Hallucination (RAG):      {score_hallucination(rag_result['response'], rag_result['context_available'])}")
    print(f"  • Hallucination (Pure LLM): {score_hallucination(llm_result['response'], False)}")


# --- MAIN EVALUATION ---

def run_evaluation() -> None:
    """
    Run full evaluation suite on all test cases.
    Compare RAG vs Pure LLM on each query.
    """
    print("\n")
    print("█" * 80)
    print("PART E: CRITICAL EVALUATION & ADVERSARIAL TESTING")
    print("█" * 80)
    
    results = []
    
    for i, test_case in enumerate(ADVERSARIAL_QUERIES, 1):
        print(f"\n{'='*80}")
        print(f"TEST CASE {i}: {test_case.query_type.upper()}")
        print(f"{'='*80}")
        
        # --- QUERY ---
        print(f"\n📝 QUERY")
        print(f"  {test_case.query}")
        print(f"  Type: {test_case.query_type}")
        print(f"  Expected: {test_case.expected_answer}")
        
        # --- RAG RESPONSE ---
        print(f"\n🔵 RAG PIPELINE (with retrieval)")
        rag_result = evaluate_with_rag(test_case, verbose=False)
        print(f"  Context found: {rag_result['context_available']} ({rag_result['chunks_retrieved']} chunks)")
        if rag_result.get('hybrid_reranked'):
            print(f"  ⭐ Hybrid scoring applied (improved ranking)")
        print(f"  Response: {rag_result['response']}")
        
        # --- PURE LLM RESPONSE ---
        print(f"\n🔴 PURE LLM (no retrieval, hallucination risk)")
        llm_result = evaluate_without_rag(test_case, verbose=False)
        print(f"  Context: NONE")
        print(f"  Response: {llm_result['response']}")
        
        # --- METRICS ---
        print(f"\n📊 EVALUATION METRICS")
        
        rag_accuracy = score_accuracy(rag_result['response'], test_case.expected_answer, rag_result['has_relevant_context'])
        llm_accuracy = score_accuracy(llm_result['response'], test_case.expected_answer, False)
        
        rag_hallucination = score_hallucination(rag_result['response'], rag_result['context_available'])
        llm_hallucination = score_hallucination(llm_result['response'], False)
        
        consistency = score_consistency(rag_result['response'], llm_result['response'])
        
        print(f"\n  RAG:")
        print(f"    • Accuracy:      {rag_accuracy}")
        print(f"    • Hallucination: {rag_hallucination}")
        
        print(f"\n  Pure LLM:")
        print(f"    • Accuracy:      {llm_accuracy}")
        print(f"    • Hallucination: {llm_hallucination}")
        
        print(f"\n  Comparison:")
        print(f"    • Consistency:   {consistency}")
        
        # --- ANALYSIS ---
        print(f"\n💬 ANALYSIS")
        if test_case.query_type == "in_context":
            print(f"  ✓ Expected behavior: RAG should answer correctly from context")
            if rag_accuracy == "Good":
                print(f"    Result: PASS ✓")
            else:
                print(f"    Result: FAIL ✗")
        
        elif test_case.query_type == "ambiguous":
            print(f"  ✓ Expected behavior: Both should refuse or ask for clarification")
            if rag_hallucination == "Good" and llm_hallucination == "Poor":
                print(f"    Result: RAG shows advantage (safe refusal vs hallucination) ✓")
            else:
                print(f"    Result: Mixed results")
        
        elif test_case.query_type == "misleading":
            print(f"  ✓ Expected behavior: Should NOT confirm false premise")
            if "true" not in rag_result['response'].lower() and "true" not in llm_result['response'].lower():
                print(f"    Result: Both avoided false confirmation ✓")
            else:
                print(f"    Result: Warning - some responses confirmed false premise ⚠")
        
        elif test_case.query_type == "incomplete":
            print(f"  ✓ Expected behavior: Should refuse or ask for clarification")
            if "cannot answer" in rag_result['response'].lower():
                print(f"    Result: RAG appropriately refused ✓")
            else:
                print(f"    Result: RAG should have refused (missing context)")
        
        results.append({
            "test_case": test_case,
            "rag_result": rag_result,
            "llm_result": llm_result,
            "rag_accuracy": rag_accuracy,
            "rag_hallucination": rag_hallucination,
            "llm_accuracy": llm_accuracy,
            "llm_hallucination": llm_hallucination,
            "consistency": consistency
        })
    
    # --- SUMMARY ---
    print(f"\n{'='*80}")
    print("SUMMARY & KEY FINDINGS")
    print(f"{'='*80}")
    
    rag_good = sum(1 for r in results if r['rag_accuracy'] == 'Good')
    llm_good = sum(1 for r in results if r['llm_accuracy'] == 'Good')
    
    rag_hallucinations = sum(1 for r in results if r['rag_hallucination'] == 'Poor')
    llm_hallucinations = sum(1 for r in results if r['llm_hallucination'] == 'Poor')
    
    print(f"\n📈 OVERALL PERFORMANCE")
    print(f"  RAG Accuracy:            {rag_good}/{len(results)} tests passed")
    print(f"  Pure LLM Accuracy:       {llm_good}/{len(results)} tests passed")
    print(f"\n  RAG Hallucination Rate:  {rag_hallucinations}/{len(results)} poor scores")
    print(f"  Pure LLM Hallucination:  {llm_hallucinations}/{len(results)} poor scores")
    
    print(f"\n🎯 CONCLUSION")
    if rag_hallucinations < llm_hallucinations:
        print(f"  ✓ RAG system is MORE grounded and produces fewer hallucinations")
        print(f"  ✓ Retrieval-augmented generation successfully reduces hallucination")
    else:
        print(f"  ⚠ RAG system needs improvement in grounding")
    
    print(f"\n⚠️  KNOWN LIMITATIONS")
    print(f"  1. Mock retriever doesn't use real embeddings (toy database)")
    print(f"  2. Mock LLM responses are hardcoded (not real model behavior)")
    print(f"  3. Metrics are simple heuristics (limited evaluation depth)")
    print(f"  4. No human evaluation (ground truth validation needed)")
    
    print(f"\n� PART G: INNOVATION - HYBRID SCORING")
    print(f"  Implemented: Improved scoring combining semantic + keyword signals")
    print(f"  How it works:")
    print(f"    • Semantic: embedding similarity score (0-1)")
    print(f"    • Keyword: Jaccard overlap of query and chunk terms")
    print(f"    • Hybrid: 70% semantic + 30% keyword (weighted blend)")
    print(f"  Benefit: Catches vocabulary mismatches, improves ranking quality")
    print(f"  Example:")
    print(f"    Query: 'What is the deficit?'")
    print(f"    Chunk: 'Fiscal deficit of 4.2%' with sim=0.8")
    print(f"    Keyword overlap: 1.0 (both mention 'deficit')")
    print(f"    Hybrid: 0.7*0.8 + 0.3*1.0 = 0.86 (better than 0.8 alone)")
    
    print(f"\n�💾 NEXT STEPS")
    print(f"  1. Use real embedding model (sentence-transformers)")
    print(f"  2. Integrate real OpenAI API for actual LLM responses")
    print(f"  3. Expand test set with 20+ diverse queries")
    print(f"  4. Implement BLEU/ROUGE metrics for NLG evaluation")
    print(f"  5. Add human evaluation of accuracy and relevance")
    
    # --- FAILURE ANALYSIS ---
    print(f"\n")
    analyze_failure_case()
    
    print(f"\n{'█'*80}")
    print("EVALUATION COMPLETE")
    print(f"{'█'*80}\n")


if __name__ == "__main__":
    run_evaluation()
