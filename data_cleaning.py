"""
Part A — Step 1: Data Cleaning
================================
Cleans the Ghana Election CSV and the 2025 Budget PDF.

Required installs:
    pip install pandas pypdf
"""

import re
import pandas as pd
from pypdf import PdfReader


# ─────────────────────────────────────────────
#  CSV CLEANING
# ─────────────────────────────────────────────

def load_csv(filepath: str) -> pd.DataFrame:
    """
    Load the CSV into a pandas DataFrame.
    We keep all 8 columns exactly as-is for now and inspect them next.
    """
    df = pd.read_csv(filepath)
    print(f"[CSV] Loaded {len(df)} rows, {len(df.columns)} columns")
    print(f"[CSV] Columns: {df.columns.tolist()}")
    return df


def inspect_csv(df: pd.DataFrame) -> None:
    """
    Print a diagnostic report:
      - missing values per column
      - duplicate rows
      - data types
      - sample values for tricky columns
    This tells us exactly what to fix before cleaning.
    """
    print("\n--- CSV INSPECTION ---")
    print("Shape:", df.shape)

    print("\nMissing values per column:")
    print(df.isnull().sum())

    print("\nDuplicate rows:", df.duplicated().sum())

    print("\nData types:")
    print(df.dtypes)

    print("\nUnique Years:", sorted(df["Year"].unique()))
    print("Sample Votes(%) values:", df["Votes(%)"].head(5).tolist())


def clean_csv(df: pd.DataFrame) -> pd.DataFrame:
    """
    Apply all cleaning steps and return a clean DataFrame.

    Steps:
      1. Strip leading/trailing whitespace from string columns
         — column names imported from CSV files often carry hidden spaces.
      2. Strip the '%' symbol from Votes(%) and convert to float
         — '55.04%' can't be used in calculations; we need 55.04.
      3. Standardise string columns to title case
         — consistent casing prevents 'NPP' and 'npp' being treated as different.
      4. Drop exact duplicate rows
         — safety step; none exist here but good practice.
      5. Reset the index after any dropped rows
         — keeps index contiguous (0, 1, 2 …) so row lookups are predictable.
    """

    # Step 1 – strip whitespace from all column names
    df.columns = df.columns.str.strip()

    # Step 1 (cont.) – strip whitespace from every string cell
    str_cols = df.select_dtypes(include="object").columns
    for col in str_cols:
        df[col] = df[col].str.strip()

    # Step 2 – remove '%' and convert Votes(%) to a proper float
    df["Votes(%)"] = df["Votes(%)"].str.replace("%", "", regex=False).astype(float)

    # Step 3 – title-case the human-name columns only
    # NOTE: Party and Code are abbreviations (NPP, NDC) — we use upper() to
    # keep them consistent as uppercase, not title() which gives 'Npp'.
    for col in ["Old Region", "New Region", "Candidate"]:
        df[col] = df[col].str.title()

    for col in ["Party", "Code"]:
        df[col] = df[col].str.upper()

    # Step 4 – drop exact duplicates
    before = len(df)
    df = df.drop_duplicates()
    print(f"[CSV] Removed {before - len(df)} duplicate rows")

    # Step 5 – reset index
    df = df.reset_index(drop=True)

    print(f"[CSV] Clean DataFrame shape: {df.shape}")
    print(df.head(3).to_string())
    return df


def save_clean_csv(df: pd.DataFrame, out_path: str) -> None:
    """Save the cleaned DataFrame to a new CSV so we don't touch the original."""
    df.to_csv(out_path, index=False)
    print(f"[CSV] Saved clean CSV → {out_path}")


# ─────────────────────────────────────────────
#  PDF CLEANING
# ─────────────────────────────────────────────

def extract_pdf_text(filepath: str) -> str:
    """
    Open the PDF with pypdf and concatenate text from every page.

    Why pypdf and not pdfplumber?
      — pypdf has zero extra dependencies and is easy to understand.
        pdfplumber is better for tables, but this budget document is
        mainly flowing paragraphs so pypdf is sufficient.

    Page separator '\n\n--- PAGE N ---\n\n' is inserted so we can later
    split on section boundaries if needed.
    """
    reader = PdfReader(filepath)
    total_pages = len(reader.pages)
    print(f"[PDF] Total pages: {total_pages}")

    all_text_parts = []

    for i, page in enumerate(reader.pages):
        page_text = page.extract_text()      # returns str or None
        if page_text:                         # skip truly blank/image pages
            all_text_parts.append(f"\n\n--- PAGE {i + 1} ---\n\n{page_text}")

    raw_text = "".join(all_text_parts)
    print(f"[PDF] Extracted ~{len(raw_text):,} characters before cleaning")
    return raw_text


def clean_pdf_text(raw_text: str) -> str:
    """
    Clean extracted PDF text for RAG use.

    Problems we fix:
      1. Running header/footer on every page
         — 'Resetting the Economy for the Ghana We Want  2025 Budget'
           appears on most pages; it's noise for a RAG system.
      2. Lone page numbers (lines that are just a number like '4 ')
         — pypdf extracts these as their own lines; useless for retrieval.
      3. Multiple consecutive blank lines → single blank line
         — large whitespace gaps confuse sentence boundary detection.
      4. Multiple internal spaces collapsed to one
         — PDF text extraction inserts extra spaces around justified text.
      5. Leading/trailing whitespace trimmed from each line.
    """

    # Step 1 – remove the repeated running header (exact phrase from PDF)
    header_pattern = r"Resetting the Economy for the Ghana We Want\s+2025 Budget"
    text = re.sub(header_pattern, "", raw_text)

    # Step 2 – remove lone page-number lines (a line that is only digits + spaces)
    text = re.sub(r"^\s*\d+\s*$", "", text, flags=re.MULTILINE)

    # Step 3 – collapse 3+ consecutive blank lines into exactly one blank line
    text = re.sub(r"\n{3,}", "\n\n", text)

    # Step 4 – collapse multiple internal spaces into one
    # (don't touch newlines — they carry paragraph structure)
    text = re.sub(r"[ \t]{2,}", " ", text)

    # Step 5 – strip each line
    lines = [line.strip() for line in text.splitlines()]
    text = "\n".join(lines)

    print(f"[PDF] ~{len(text):,} characters after cleaning")
    return text


def save_clean_pdf_text(text: str, out_path: str) -> None:
    """Save cleaned text to a .txt file for the chunking step."""
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(text)
    print(f"[PDF] Saved clean text → {out_path}")


# ─────────────────────────────────────────────
#  MAIN — run this file directly to test
# ─────────────────────────────────────────────

if __name__ == "__main__":
    # ── CSV ──
    df_raw = load_csv("data/Ghana_Election_Result.csv")
    inspect_csv(df_raw)
    df_clean = clean_csv(df_raw)
    save_clean_csv(df_clean, "data/clean_election.csv")

    # ── PDF ──
    raw_text = extract_pdf_text("data/2025-Budget-Statement-and-Economic-Policy_v4.pdf")
    clean_text = clean_pdf_text(raw_text)
    save_clean_pdf_text(clean_text, "data/clean_budget.txt")
