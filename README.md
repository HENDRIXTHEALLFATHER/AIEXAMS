# Part A: Data Engineering and Preparation
## RAG AI Chat Assistant — Academic City University
### Ghana Election Results + 2025 Budget Statement

---

## A. EXPLANATION

### What this part does

Part A prepares raw data sources so they can later be embedded and retrieved.
There are two files:

| File | Type | Nature |
|------|------|--------|
| Ghana_Election_Result.csv | Structured table | 615 rows, each = one candidate result |
| 2025-Budget-Statement-and-Economic-Policy_v4.pdf | Unstructured text | 252 pages of flowing paragraphs |

Because they are fundamentally different, they require completely different
cleaning and chunking approaches.

---

### data_cleaning.py — Step by step

**CSV side**

1. `load_csv()` — reads the file into a pandas DataFrame. Pandas is used
   because it handles encoding, header detection, and type inference automatically.

2. `inspect_csv()` — prints missing values, duplicates, dtypes, and sample values.
   ALWAYS inspect before cleaning. This revealed:
   - No missing values in any column (clean source data).
   - No duplicate rows.
   - `Votes(%)` is stored as a string like `'55.04%'` — needs to become `55.04` (float).
   - Party/Code are abbreviations (NPP, NDC) — must stay uppercase.

3. `clean_csv()` — applies 5 targeted fixes:
   - Strip whitespace (hidden spaces break joins and filters).
   - Remove `%` and cast `Votes(%)` to float (so it can be used in calculations).
   - Title-case region and candidate names (consistent capitalisation).
   - Uppercase Party and Code (they are abbreviations, not words).
   - Drop exact duplicates (defensive step).

**PDF side**

4. `extract_pdf_text()` — pypdf opens the PDF and extracts text page by page.
   Each page is labelled `--- PAGE N ---` so we retain location context.

5. `clean_pdf_text()` — fixes four specific PDF extraction artefacts:
   - Repeated running header on every page (noise, not content).
   - Lone page-number lines (`4` on a line by itself).
   - Three or more consecutive blank lines collapsed to one.
   - Multiple internal spaces collapsed (PDF justification inserts them).

---

### chunking.py — Step by step

**PDF: `chunk_pdf_text()`**

Slides a window of 800 characters across the text, moving 650 characters
forward each step (800 − 150 overlap). Each position in the output list
is one chunk dict containing the text, its position in the original string,
and a source label.

**CSV: `chunk_csv_rows()`**

Reads the clean CSV row by row using the standard `csv.DictReader`.
For each row, it builds a readable key=value sentence. The row's structured
values are also stored in a `metadata` dict for later filtering.

---

## B. CODE FILES

| File | Purpose |
|------|---------|
| `data_cleaning.py` | Load, inspect, and clean both sources |
| `chunking.py` | Chunk cleaned PDF text and CSV rows |

Run order:
```bash
pip install pandas pypdf

python data_cleaning.py   # produces data/clean_election.csv and data/clean_budget.txt
python chunking.py        # produces data/pdf_chunks.jsonl and data/csv_chunks.jsonl
```

---

## C. JUSTIFICATION

### Cleaning decisions

| Decision | Reason |
|----------|--------|
| Remove `%` from `Votes(%)` | String `'55.04%'` cannot be compared or summed; float `55.04` can. Also, embedding a `%` as text can confuse tokenizers. |
| Uppercase Party/Code | `NPP` and `NDC` are party abbreviations. Title-casing them to `Npp` would be factually wrong and inconsistent with how they appear in natural language. |
| Title-case Candidate/Region | Candidate names and regions are natural-language phrases. Consistent casing avoids treating `john mahama` and `John Mahama` as different strings during retrieval. |
| Remove running header from PDF | The phrase "Resetting the Economy for the Ghana We Want 2025 Budget" appears ~250 times. If left in, it would inflate cosine similarity scores for any query mentioning "budget" or "Ghana", polluting retrieval results. |
| Collapse multiple spaces | PDF text extraction adds extra spaces around justified text. Multiple spaces inside a chunk text waste tokens in the embedding model and fragment words semantically. |

### Chunk size — PDF (800 chars, ~150–200 tokens)

- Most embedding models have a token limit of 512 tokens. 800 characters ≈ 150–200 tokens, well inside the limit.
- 800 characters typically holds 4–6 sentences — enough to capture a complete argument or policy point, small enough to be specific when retrieved.
- A smaller chunk (400 chars) risks cutting a sentence in half. A larger chunk (1600 chars) may mix two separate topics, reducing precision.

### Overlap — PDF (150 chars, ~18%)

- Overlap prevents an answer that straddles a chunk boundary from being missed.
- 150 chars ≈ 1–2 sentences. If the key sentence is the last sentence of chunk N, it is also the first sentence of chunk N+1, so at least one of them scores highly.
- Industry guidance recommends 10–20% overlap. 150/800 = 18.75% — within that range.

### No overlap — CSV

- Each CSV row is self-contained. Row 42 (Mahama, Ashanti, 2020) has zero relationship to row 43 (different candidate).
- Overlapping CSV rows would mix candidates' data into a single chunk, which would confuse the LLM during answer generation.

### PDF vs CSV differences

| Dimension | PDF | CSV |
|-----------|-----|-----|
| Data nature | Flowing narrative paragraphs | Discrete, independent records |
| Chunk unit | 800-character sliding window | 1 row = 1 chunk |
| Overlap | Yes (150 chars) | No |
| Serialisation | Raw text substring | Key=value sentence |
| Reason for difference | Answers may span paragraph breaks | Each row is already the smallest answerable unit |

---

## D. COMPARATIVE ANALYSIS

### Chunking Strategy Comparison for RAG Systems

#### 1. Small vs. Large Chunks

Small chunks (≤400 characters) produce a high volume of narrow passages.
This improves precision — the retrieved chunk is tightly focused on one idea —
but degrades recall when an answer requires understanding across multiple
sentences. A question like "What is the government's overall fiscal consolidation
strategy?" requires reading several connected paragraphs; a 400-character chunk
cannot provide that context.

Large chunks (≥1,600 characters) capture broader context, reducing the risk of
missing cross-sentence answers. However, they increase noise: the retrieved chunk
may contain the answer buried inside unrelated content, which degrades the
quality of LLM-generated responses and wastes token budget. Empirically, chunks
above 512 tokens also exceed the input window of many embedding models, forcing
truncation and degrading the embedding quality itself.

A medium chunk size of 800 characters achieves a balance: specific enough for
precise retrieval, broad enough to preserve intra-paragraph coherence.

#### 2. Overlap vs. No Overlap

Fixed-size chunking without overlap creates hard boundaries. If a user question
maps to a passage that begins at character 795 of the text, a chunk ending at
character 800 will contain only the first 5 characters of that passage — making
retrieval nearly impossible for that query.

Overlap replicates boundary content in adjacent chunks, acting as a safety net.
The cost is a modest increase in total chunks and storage: 150-character overlap
on 800-character chunks increases chunk count by approximately 23% compared to
no overlap. This is an acceptable trade-off for the improvement in recall.

#### 3. Paragraph-Based vs. Fixed-Size

An alternative strategy is splitting on paragraph boundaries (double newlines)
rather than using a fixed character count. This preserves logical units of
meaning — a numbered budget paragraph (e.g., paragraph 34 in the PDF) stays
intact. However, paragraph lengths in the 2025 Budget Statement vary from
50 characters to over 2,000 characters. Variable chunk sizes produce
unpredictable embedding quality and make it harder to reason about retrieval
behaviour systematically.

For this project, fixed-size chunking with overlap is the preferred approach
because it provides consistent embedding length, predictable behaviour, and
improved boundary coverage — the three properties most critical for reliable
retrieval in a student-built RAG system.

#### Recommendation

For the 2025 Budget PDF: **800-character chunks with 150-character overlap.**
For the Ghana Election CSV: **one row per chunk with no overlap.**
These are not the same strategy, and they should not be — the structural
differences between narrative text and tabular data demand different treatment.

---

## E. PROJECT STRUCTURE

```
rag_project/
│
├── data/
│   ├── Ghana_Election_Result.csv        ← original CSV (read-only input)
│   ├── 2025-Budget-Statement-...pdf     ← original PDF (read-only input)
│   ├── clean_election.csv               ← output of data_cleaning.py
│   ├── clean_budget.txt                 ← output of data_cleaning.py
│   ├── pdf_chunks.jsonl                 ← output of chunking.py
│   └── csv_chunks.jsonl                 ← output of chunking.py
│
├── data_cleaning.py    ← Part A Step 1: load, inspect, clean
├── chunking.py         ← Part A Steps 2 & 3: design + implementation
├── README.md           ← this file (justification + analysis)
│
├── embeddings.py       ← Part B (not yet)
├── retrieval.py        ← Part C (not yet)
└── rag_chain.py        ← Part D (not yet)
```

### Why this structure?

- `data/` is the single source of truth for all files. Nothing is hardcoded
  to an absolute path — change the folder and update one line.
- `data_cleaning.py` and `chunking.py` are separate files because they do
  different jobs. If you later need to re-clean without re-chunking (or vice
  versa), you run only the file you need.
- Each file uses `if __name__ == "__main__":` so all functions can be imported
  and reused by later parts (e.g., Part B can call `chunk_pdf_text()` directly)
  without re-running the full cleaning pipeline.
- `.jsonl` (JSON Lines) format for chunks: one JSON object per line, no framing
  array, easy to stream one chunk at a time in Part B without loading all chunks
  into memory.
