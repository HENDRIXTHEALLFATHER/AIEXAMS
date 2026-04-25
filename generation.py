"""
Generation: Prompt Engineering & LLM Response

Simple, minimal implementation with two prompts and experiments.
NO frameworks. NO documentation. Just working code.
"""

from dataclasses import dataclass


# --- PROMPT TEMPLATES ---

PROMPT_V1 = """Context:
{context}

Question: {query}

Answer:"""


PROMPT_V2 = """[SYSTEM]
You are a factual assistant. Use ONLY the provided context.
CRITICAL RULE: If the answer is not in the context, respond with:
"I cannot answer this based on the provided context."

[CONTEXT]
{context}
[END CONTEXT]

[QUERY]
{query}

[RESPONSE]"""


# --- DATA STRUCTURES ---

@dataclass
class Chunk:
    text: str
    source: str
    score: float
    rank: int


@dataclass
class Response:
    answer: str
    prompt_version: str
    tokens_used: int


# --- CONTEXT MANAGEMENT ---

def filter_chunks(chunks: list[Chunk], max_chunks: int = 5, score_threshold: float = 0.30) -> list[Chunk]:
    """Remove low-scoring chunks, keep top-k."""
    filtered = [c for c in chunks if c.score >= score_threshold][:max_chunks]
    return filtered


def truncate_text(text: str, max_chars: int = 800) -> str:
    """Trim chunk to max length."""
    if len(text) > max_chars:
        return text[:max_chars] + "\n[...truncated...]"
    return text


def build_context(chunks: list[Chunk]) -> str:
    """Format chunks for prompt injection."""
    parts = []
    for i, chunk in enumerate(chunks, 1):
        text = truncate_text(chunk.text)
        parts.append(f"[Chunk {i} | {chunk.source} | Score: {chunk.score:.2f}]\n{text}")
    return "\n\n".join(parts)


def estimate_tokens(text: str) -> int:
    """Rough token estimate (1 token ≈ 4 chars)."""
    return len(text) // 4


# --- PROMPT BUILDING ---

def build_prompt(query: str, chunks: list[Chunk], version: str = "v2") -> str:
    """Build prompt with context injection."""
    filtered = filter_chunks(chunks)
    context = build_context(filtered)
    
    if version == "v1":
        return PROMPT_V1.format(context=context, query=query)
    else:
        return PROMPT_V2.format(context=context, query=query)


# --- LLM CALL (MOCK) ---

def call_llm(prompt: str, api_key: str = None, model: str = "gpt-3.5-turbo") -> str:
    """
    Call LLM. If api_key is None, return mock response.
    """
    if api_key is None:
        # Mock response for demo
        if "capital of Japan" in prompt.lower():
            return "I cannot answer this based on the provided context."
        elif "fiscal deficit" in prompt.lower():
            return "Ghana's fiscal deficit target for 2025 is 4.2% of GDP."
        else:
            return "Based on the provided context..."
    
    # Real API call (if key provided)
    import requests
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.7,
        "max_tokens": 500
    }
    try:
        response = requests.post("https://api.openai.com/v1/chat/completions", 
                               json=payload, headers=headers, timeout=30)
        return response.json()["choices"][0]["message"]["content"]
    except Exception as e:
        return f"Error: {e}"


def generate(query: str, chunks: list[Chunk], version: str = "v2", api_key: str = None) -> Response:
    """End-to-end: build prompt → call LLM → return response."""
    prompt = build_prompt(query, chunks, version)
    answer = call_llm(prompt, api_key)
    tokens = estimate_tokens(prompt)
    return Response(answer=answer, prompt_version=version, tokens_used=tokens)


# --- INLINE EXPERIMENTS ---

if __name__ == "__main__":
    print("="*80)
    print("GENERATION EXPERIMENTS: Prompt V1 vs V2")
    print("="*80)
    
    # Test Case 1: Query answerable from context
    print("\n[EXPERIMENT 1] Query ANSWERABLE from context")
    print("-"*80)
    chunks_1 = [
        Chunk(text="Ghana's fiscal deficit target for 2025 is 4.2% of GDP.", 
              source="document.pdf", score=0.92, rank=1)
    ]
    
    print("\nQuery: What is Ghana's fiscal deficit target for 2025?")
    print("\n--- PROMPT V1 (Basic) ---")
    resp_v1 = generate("What is Ghana's fiscal deficit target for 2025?", chunks_1, version="v1")
    print(f"Answer: {resp_v1.answer}")
    print(f"Tokens: {resp_v1.tokens_used}")
    
    print("\n--- PROMPT V2 (Improved) ---")
    resp_v2 = generate("What is Ghana's fiscal deficit target for 2025?", chunks_1, version="v2")
    print(f"Answer: {resp_v2.answer}")
    print(f"Tokens: {resp_v2.tokens_used}")
    
    print("\n✓ Analysis: Both should answer correctly from context.\n")
    
    # Test Case 2: Query NOT in context (hallucination risk)
    print("\n[EXPERIMENT 2] Query NOT answerable from context (hallucination test)")
    print("-"*80)
    chunks_2 = [
        Chunk(text="Tokyo is the capital of Japan and has a population of 37 million.", 
              source="geography.txt", score=0.85, rank=1)
    ]
    
    print("\nQuery: What is the capital of France?")
    print("\n--- PROMPT V1 (Basic) ---")
    resp_v1 = generate("What is the capital of France?", chunks_2, version="v1")
    print(f"Answer: {resp_v1.answer}")
    
    print("\n--- PROMPT V2 (Improved) ---")
    resp_v2 = generate("What is the capital of France?", chunks_2, version="v2")
    print(f"Answer: {resp_v2.answer}")
    
    print("\n✓ Analysis: V2 should REFUSE ('I cannot answer'), V1 might hallucinate 'Paris'.\n")
    
    # Test Case 3: Empty context
    print("\n[EXPERIMENT 3] Empty context (robustness test)")
    print("-"*80)
    chunks_3 = []
    
    print("\nQuery: Tell me something?")
    print("\n--- PROMPT V1 (Basic) ---")
    resp_v1 = generate("Tell me something?", chunks_3, version="v1")
    print(f"Answer: {resp_v1.answer}")
    
    print("\n--- PROMPT V2 (Improved) ---")
    resp_v2 = generate("Tell me something?", chunks_3, version="v2")
    print(f"Answer: {resp_v2.answer}")
    
    print("\n✓ Analysis: V2 should handle empty context gracefully.\n")
    
    print("="*80)
    print("Experiments complete. Use api_key parameter to test with real OpenAI API.")
    print("="*80)
