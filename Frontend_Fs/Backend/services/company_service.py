
from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pandas as pd
from bs4 import BeautifulSoup

from services.sec_service import (
    get_company_facts,
    sec_get,
)

from services.financial_service import (
    extract_company_annual_records,
    build_integrated_financial_data,
)

from services.rag_service import (
    get_chroma_collection,
    get_embedding_model,
)


# -----------------------------------------
# 1. PROJECT PATHS
# -----------------------------------------

BASE_DIR = Path(__file__).resolve().parents[2]

DATA_PATH = BASE_DIR / "data"

FILINGS_FOLDER = DATA_PATH / "raw" / "sec_filings"

FILINGS_FOLDER.mkdir(
    parents=True,
    exist_ok=True,
)


ANNUAL_FILING_FORMS = {
    "10-K",
    "10-K/A",
    "20-F",
    "20-F/A",
    "40-F",
    "40-F/A",
}


# -----------------------------------------
# 2. GET COMPANY CHROMADB CHUNK COUNT
# -----------------------------------------

def get_company_chunk_count(
    collection: Any,
    ticker: str,
) -> int:
    """Return the number of indexed filing chunks for one company."""

    try:
        result = collection.get(
            where={"Ticker": ticker.upper()},
            include=["metadatas"],
        )

        return len(result.get("ids", []))

    except Exception:
        return 0


# -----------------------------------------
# 3. FIND LOCALLY SAVED SEC FILING
# -----------------------------------------

def find_local_filing(
    ticker: str,
) -> Path | None:
    """Find the latest saved annual filing for a company."""

    originals: list[tuple[str, Path]] = []
    amendments: list[tuple[str, Path]] = []

    for path in FILINGS_FOLDER.glob(f"{ticker}_*.html"):

        if not path.is_file() or path.stat().st_size < 10_000:
            continue

        match = re.match(
            r"^[^_]+_(10-K|20-F|40-F)(-A)?_([0-9]{4}-[0-9]{2}-[0-9]{2})",
            path.name,
        )

        if match:

            target = amendments if match.group(2) else originals

            target.append(
                (match.group(3), path)
            )

    candidates = originals or amendments

    if not candidates:
        return None

    candidates.sort(
        key=lambda item: item[0],
        reverse=True,
    )

    return candidates[0][1]


# -----------------------------------------
# 4. FIND LATEST SEC ANNUAL FILING
# -----------------------------------------

def find_latest_annual_filing(
    company: dict[str, str],
) -> dict[str, str]:
    """Find the latest annual 10-K, 20-F or 40-F filing."""

    cik = str(company["CIK"]).zfill(10)

    url = (
        f"https://data.sec.gov/submissions/CIK{cik}.json"
    )

    submissions_data = sec_get(
        url,
        timeout=45,
    ).json()

    recent = (
        submissions_data
        .get("filings", {})
        .get("recent", {})
    )

    submissions = pd.DataFrame(recent)

    required_columns = {
        "form",
        "primaryDocument",
        "accessionNumber",
        "filingDate",
    }

    if (
        submissions.empty
        or not required_columns.issubset(submissions.columns)
    ):

        raise ValueError(
            f"SEC did not return usable filing details for {company['Ticker']}."
        )

    annual = submissions[
        submissions["form"].isin(ANNUAL_FILING_FORMS)
        & submissions["primaryDocument"].notna()
        & submissions["accessionNumber"].notna()
        & submissions["filingDate"].notna()
    ].copy()

    # Check older SEC submissions if recent records have no annual filing.
    if annual.empty:

        older_files = (
            submissions_data
            .get("filings", {})
            .get("files", [])
        )

        if older_files:

            older_name = older_files[0].get("name")

            if older_name:

                older_url = (
                    f"https://data.sec.gov/submissions/{older_name}"
                )

                older = pd.DataFrame(
                    sec_get(
                        older_url,
                        timeout=45,
                    ).json()
                )

                if not older.empty:

                    annual = older[
                        older["form"].isin(ANNUAL_FILING_FORMS)
                        & older["primaryDocument"].notna()
                        & older["accessionNumber"].notna()
                        & older["filingDate"].notna()
                    ].copy()

    if annual.empty:

        raise ValueError(
            f"No recent 10-K, 20-F or 40-F annual filing "
            f"was found for {company['Ticker']}."
        )

    # Prefer original filings over amendments.
    originals = annual[
        ~annual["form"].str.endswith("/A")
    ]

    if not originals.empty:
        annual = originals

    row = annual.sort_values(
        "filingDate",
        ascending=False,
    ).iloc[0]

    accession = str(row["accessionNumber"])

    accession_clean = accession.replace("-", "")

    form = str(row["form"])

    filing_date = str(row["filingDate"])

    document = str(row["primaryDocument"])

    filing_url = (
        f"https://www.sec.gov/Archives/edgar/data/{int(cik)}/"
        f"{accession_clean}/{document}"
    )

    return {
        "form": form,
        "filing_date": filing_date,
        "accession": accession_clean,
        "document": document,
        "url": filing_url,
    }


# -----------------------------------------
# 5. EXTRACT SEC FILING TEXT CHUNKS
# -----------------------------------------

def extract_filing_chunks(
    file_path: Path,
) -> list[str]:
    """Convert an SEC HTML filing into overlapping text chunks."""

    with file_path.open(
        "r",
        encoding="utf-8",
        errors="ignore",
    ) as file:

        soup = BeautifulSoup(
            file.read(),
            "html.parser",
        )

    for element in soup([
        "script",
        "style",
        "ix:header",
    ]):

        element.decompose()

    filing_text = " ".join(
        soup.get_text(
            separator=" ",
            strip=True,
        ).split()
    )

    if not filing_text:

        raise ValueError(
            f"No readable text could be extracted from {file_path.name}."
        )

    chunk_size = 1000

    chunk_overlap = 200

    step = chunk_size - chunk_overlap

    chunks = [
        filing_text[start:start + chunk_size]

        for start in range(
            0,
            len(filing_text),
            step,
        )

        if filing_text[start:start + chunk_size].strip()
    ]

    if not chunks:

        raise ValueError(
            f"No text chunks were created from {file_path.name}."
        )

    return chunks


# -----------------------------------------
# 6. INDEX COMPANY SEC FILING IN CHROMADB
# -----------------------------------------

def index_company_filing(
    company: dict[str, str],
    collection: Any,
    force_download: bool = False,
) -> tuple[str, int, str]:

    """Reuse or download and index the latest annual SEC filing."""

    ticker = company["Ticker"].upper()

    chunk_count = get_company_chunk_count(
        collection,
        ticker,
    )

    if chunk_count and not force_download:

        return (
            "Reused existing ChromaDB filing chunks",
            chunk_count,
            "",
        )

    local_file = (
        None
        if force_download
        else find_local_filing(ticker)
    )

    if local_file is not None:

        file_path = local_file

        file_name = file_path.name

        match = re.match(
            r"^[^_]+_(10-K|20-F|40-F)(-A)?_([0-9]{4}-[0-9]{2}-[0-9]{2})",
            file_name,
        )

        filing_form = (
            match.group(1) + ("/A" if match.group(2) else "")
            if match
            else "Annual filing"
        )

        filing_date = (
            match.group(3)
            if match
            else ""
        )

        accession = file_path.stem

        filing_status = (
            f"Reused local SEC filing: {file_name}"
        )

    else:

        filing = find_latest_annual_filing(company)

        filing_form = filing["form"]

        filing_date = filing["filing_date"]

        accession = filing["accession"]

        safe_form = filing_form.replace("/", "-")

        file_name = (
            f"{ticker}_{safe_form}_{filing_date}_{accession}.html"
        )

        file_path = FILINGS_FOLDER / file_name

        response = sec_get(
            filing["url"],
            timeout=90,
        )

        content = response.content

        if (
            len(content) < 10_000
            or b"Request Rate Threshold" in content[:5000]
        ):

            raise ValueError(
                f"SEC returned an invalid or incomplete filing document "
                f"for {ticker}."
            )

        temporary_path = file_path.with_suffix(
            file_path.suffix + ".tmp"
        )

        temporary_path.write_bytes(content)

        temporary_path.replace(file_path)

        filing_status = (
            f"Downloaded latest {filing_form} from SEC EDGAR"
        )

    # Extract filing text.
    chunks = extract_filing_chunks(file_path)

    # Generate embeddings using the existing model.
    model = get_embedding_model()

    embeddings = model.encode(
        chunks,
        batch_size=64,
        show_progress_bar=False,
    ).tolist()

    # Delete old company chunks only after new embeddings succeed.
    if (
        force_download
        and get_company_chunk_count(collection, ticker)
    ):

        collection.delete(
            where={"Ticker": ticker}
        )

    chunk_ids = [
        f"{ticker}_{accession}_chunk_{index}"

        for index in range(
            1,
            len(chunks) + 1,
        )
    ]

    metadatas = [
        {
            "Ticker": ticker,
            "Company_Name": company["Company_Name"],
            "File_Name": file_name,
            "Chunk_ID": index,
            "Filing_Form": filing_form,
            "Filing_Date": filing_date,
        }

        for index in range(
            1,
            len(chunks) + 1,
        )
    ]

    collection.upsert(
        ids=chunk_ids,
        documents=chunks,
        embeddings=embeddings,
        metadatas=metadatas,
    )

    return (
        filing_status,
        len(chunks),
        file_name,
    )


# -----------------------------------------
# 7. PREPARE COMPANY DATA
# -----------------------------------------

def prepare_company(
    company: dict[str, str],
    force_refresh: bool = False,
) -> dict[str, Any]:

    """Prepare SEC Company Facts and ChromaDB filing data."""

    company = {
        "Company_Name": str(company["Company_Name"]),
        "Ticker": str(company["Ticker"]).upper().strip(),
        "CIK": str(company["CIK"]).zfill(10),
    }

    status_messages: list[str] = []

    # Retrieve SEC Company Facts.
    facts, facts_status = get_company_facts(
        company,
        force_download=force_refresh,
    )

    status_messages.append(facts_status)

    # Extract annual financial records.
    raw_financial_df = extract_company_annual_records(
        company,
        facts,
    )

    # Build integrated financial data.
    integrated_df = build_integrated_financial_data(
        raw_financial_df
    )

    if raw_financial_df.empty:

        status_messages.append(
            "No supported annual USD financial metrics were found "
            "in Company Facts. The filing-based assistant may still work."
        )

    else:

        status_messages.append(
            f"Prepared {len(raw_financial_df):,} "
            "annual/instant financial records"
        )

    # Open the existing persistent ChromaDB collection.
    _, collection = get_chroma_collection()

    # Index or reuse the company's annual SEC filing.
    filing_status, chunk_count, filing_name = index_company_filing(
        company,
        collection,
        force_download=force_refresh,
    )

    status_messages.append(filing_status)

    return {
        "company": company,
        "raw_financial_df": raw_financial_df,
        "financial_df": integrated_df,
        "filing_name": filing_name,
        "chunk_count": chunk_count,
        "status_messages": status_messages,
    }


# -----------------------------------------
# 8. GET COMPANY FILING STATUS
# -----------------------------------------

def get_company_filing_status(
    ticker: str,
) -> dict[str, Any]:

    """Return indexed filing information for a company."""

    _, collection = get_chroma_collection()

    chunk_count = get_company_chunk_count(
        collection,
        ticker,
    )

    return {
        "ticker": ticker.upper(),
        "chunk_count": chunk_count,
        "indexed": chunk_count > 0,
    }
