"""
Part A — Step 2 & 3: Chunking Strategy and Implementation
===========================================================
Manual chunking — no LangChain, no LlamaIndex, no framework splitters.

Two completely separate strategies:
  • PDF  → overlapping fixed-size character chunks (long narrative text)
  • CSV  → one row = one structured chunk (tabular, self-contained rows)

Required installs:
    pip install pandas
"""

import csv
import json


# ─────────────────────────────────────────────
#  PDF CHUNKING  — overlapping fixed-size windows
# ─────────────────────────────────────────────
#
# WHY THIS STRATEGY?
#   The budget PDF is 252 pages of flowing paragraphs.
#   A user might ask: "What is Ghana's fiscal deficit target for 2025?"
#   That answer could span a paragraph boundary.
#   Fixed-size windows with overlap ensure no answer is cut in half
#   by a chunk boundary.
#
# CHUNK SIZE: 800 characters
#   — Large enough to contain 4–6 sentences (a meaningful passage).
#   — Small enough that the retriever returns focused, relevant text.
#   — Embeddings work best on ~200–400 tokens; 800 chars ≈ 150–200 tokens.
#
# OVERLAP: 150 characters
#   — If a key sentence sits right at the edge of a chunk, the next
#     chunk repeats those 150 characters so the sentence is fully
#     captured in at least one chunk.
#   — Overlap = ~18% of chunk size (common recommended range: 10–20%).

def chunk_pdf_text(text: str, chunk_size: int = 800, overlap: int = 150) -> list[dict]:
    """
    Split a long string into overlapping fixed-size chunks.

    Args:
        text:       The cleaned PDF text (one big string).
        chunk_size: How many characters per chunk.
        overlap:    How many characters the next chunk re-uses from the
                    end of the previous chunk.

    Returns:
        A list of dicts, each with:
          - chunk_id    : int, position index
          - text        : str, the actual chunk content
          - start_char  : int, where in the original text this chunk starts
          - end_char    : int, where it ends
    """
    chunks = []     # we will append each chunk dict here
    chunk_id = 0    # counter so every chunk has a unique ID

    # 'start' is the character index where the current chunk begins.
    # We move it forward by (chunk_size - overlap) each iteration
    # so the next chunk begins overlap characters before the previous one ended.
    start = 0

    while start < len(text):
        # 'end' is where this chunk finishes — but don't go past the text length
        end = min(start + chunk_size, len(text))

        # Extract the substring for this chunk
        chunk_text = text[start:end].strip()

        # Only save chunks that are not empty after stripping whitespace
        if chunk_text:
            chunks.append({
                "chunk_id":   chunk_id,
                "text":       chunk_text,
                "start_char": start,
                "end_char":   end,
                "source":     "budget_pdf"
            })
            chunk_id += 1

        # Move the start pointer forward.
        # We subtract 'overlap' so the next chunk begins that many
        # characters before the current chunk ended.
        start += chunk_size - overlap

    print(f"[PDF Chunking] Created {len(chunks)} chunks "
          f"(size={chunk_size}, overlap={overlap})")
    return chunks


def save_chunks_to_jsonl(chunks: list[dict], out_path: str) -> None:
    """
    Save chunks as JSON Lines (.jsonl) — one JSON object per line.
    This format is simple, append-friendly, and easy to read back line by line.
    """
    with open(out_path, "w", encoding="utf-8") as f:
        for chunk in chunks:
            f.write(json.dumps(chunk, ensure_ascii=False) + "\n")
    print(f"[PDF Chunking] Saved → {out_path}")


# ─────────────────────────────────────────────
#  CSV CHUNKING  — one row = one chunk
# ─────────────────────────────────────────────
#
# WHY THIS STRATEGY?
#   The election CSV has 615 rows, each representing one candidate's
#   result in one region for one election year.
#   Every row is already a self-contained, atomic unit of information.
#   There is no flowing narrative to preserve across rows.
#
#   A user asking "How many votes did Mahama get in Ashanti in 2020?"
#   needs exactly ONE row. Merging multiple rows into one chunk would
#   mix unrelated candidates/years and confuse the retriever.
#
# CHUNK SIZE: 1 row → ~100–180 characters when serialised
#   — No overlap needed: rows are independent of each other.
#
# SERIALISATION FORMAT: human-readable key=value string
#   — "Year: 2020 | Region: Ahafo Region | Candidate: John Dramani Mahama
#      | Party: NDC | Votes: 116485 | Votes(%): 44.04"
#   — This format is what the LLM will read during retrieval.
#     It must be readable as a sentence, not raw CSV bytes.

def chunk_csv_rows(filepath: str) -> list[dict]:
    """
    Read the CLEAN election CSV and convert each row into a text chunk.

    Args:
        filepath: Path to the cleaned CSV file.

    Returns:
        A list of dicts, each with:
          - chunk_id : int
          - text     : str, human-readable sentence for this row
          - metadata : dict with the original column values (useful for filtering)
          - source   : str
    """
    chunks = []
    chunk_id = 0

    with open(filepath, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)   # reads header row automatically

        for row in reader:
            # Build a readable natural-language sentence from the row.
            # This is what the embedding model will encode, so phrasing matters.
            text = (
                f"Year: {row['Year']} | "
                f"Old Region: {row['Old Region']} | "
                f"New Region: {row['New Region']} | "
                f"Candidate: {row['Candidate']} | "
                f"Party: {row['Party']} | "
                f"Code: {row['Code']} | "
                f"Votes: {row['Votes']} | "
                f"Votes Percentage: {row['Votes(%)']}%"
            )

            chunks.append({
                "chunk_id": chunk_id,
                "text":     text,
                # metadata keeps the structured values separate so
                # later we can filter by year or party without parsing the text
                "metadata": {
                    "year":        row["Year"],
                    "new_region":  row["New Region"],
                    "candidate":   row["Candidate"],
                    "party":       row["Party"],
                    "votes":       row["Votes"],
                },
                "source": "election_csv"
            })
            chunk_id += 1

    print(f"[CSV Chunking] Created {len(chunks)} chunks (one per row)")
    return chunks


# ─────────────────────────────────────────────
#  COMPARISON HELPER  — lets you test chunk sizes
# ─────────────────────────────────────────────

def compare_chunk_sizes(text: str) -> None:
    """
    Run two chunk sizes on the same PDF text and print stats.
    Use this to demonstrate the comparative analysis in your report.
    """
    configs = [
        {"chunk_size": 400,  "overlap": 50,  "label": "Small chunks (400 chars, 50 overlap)"},
        {"chunk_size": 800,  "overlap": 150, "label": "Medium chunks (800 chars, 150 overlap)"},
        {"chunk_size": 1600, "overlap": 200, "label": "Large chunks (1600 chars, 200 overlap)"},
    ]

    print("\n--- CHUNKING COMPARISON ---")
    for cfg in configs:
        chunks = chunk_pdf_text(text, cfg["chunk_size"], cfg["overlap"])
        avg_len = sum(len(c["text"]) for c in chunks) / len(chunks)
        print(f"\n{cfg['label']}")
        print(f"  Total chunks : {len(chunks)}")
        print(f"  Avg length   : {avg_len:.0f} chars")
        print(f"  Sample chunk : {chunks[10]['text'][:120]}…")


# ─────────────────────────────────────────────
#  MAIN — run directly to generate chunk files
# ─────────────────────────────────────────────

if __name__ == "__main__":
    # ── PDF chunking ──
    with open("data/clean_budget.txt", encoding="utf-8") as f:
        pdf_text = f.read()

    pdf_chunks = chunk_pdf_text(pdf_text, chunk_size=800, overlap=150)
    save_chunks_to_jsonl(pdf_chunks, "data/pdf_chunks.jsonl")

    # Optional: run the comparison to see the difference
    compare_chunk_sizes(pdf_text)

    # ── CSV chunking ──
    csv_chunks = chunk_csv_rows("data/clean_election.csv")
    save_chunks_to_jsonl(csv_chunks, "data/csv_chunks.jsonl")

    # Print a sample of each
    print("\n--- PDF CHUNK SAMPLE ---")
    print(pdf_chunks[5]["text"])

    print("\n--- CSV CHUNK SAMPLE ---")
    print(csv_chunks[0]["text"])
