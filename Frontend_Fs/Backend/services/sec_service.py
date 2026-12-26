from __future__ import annotations

import json
import os
import re
import time

from pathlib import Path
from typing import Any

import pandas as pd
import requests

from dotenv import load_dotenv


# -----------------------------------------
# 1. PROJECT PATHS
# -----------------------------------------

# Project root: Frontend_Fs
PROJECT_PATH = Path(__file__).resolve().parents[2]

DATA_PATH = PROJECT_PATH / "data"

COMPANY_FACTS_FOLDER = (
    DATA_PATH / "raw" / "company_facts"
)

COMPANY_FACTS_FOLDER.mkdir(
    parents=True,
    exist_ok=True
)


# -----------------------------------------
# 2. ENVIRONMENT CONFIGURATION
# -----------------------------------------

ENV_FILE = next(
    (
        folder / ".env"
        for folder in (PROJECT_PATH, *PROJECT_PATH.parents)
        if (folder / ".env").is_file()
    ),
    PROJECT_PATH / ".env",
)

load_dotenv(ENV_FILE)

SEC_USER_AGENT = os.getenv(
    "SEC_USER_AGENT",
    "FinSightAI contact@example.com"
)

SEC_HEADERS = {
    "User-Agent": SEC_USER_AGENT
}


# -----------------------------------------
# 3. SEC REQUEST HELPER
# -----------------------------------------

def sec_get(
    url: str,
    timeout: int = 45,
    retries: int = 4
) -> requests.Response:
    """
    Send a request to SEC EDGAR.

    Handles temporary SEC errors and retries.
    """

    last_error = None

    for attempt in range(1, retries + 1):

        try:

            response = requests.get(
                url,
                headers=SEC_HEADERS,
                timeout=timeout
            )

            if response.status_code in {
                403, 429, 500, 502, 503, 504
            }:

                raise requests.HTTPError(
                    f"SEC returned HTTP {response.status_code}. "
                    "Check SEC_USER_AGENT in your .env file "
                    "and try again later.",
                    response=response
                )

            response.raise_for_status()

            time.sleep(0.15)

            return response

        except requests.RequestException as error:

            last_error = error

            status = getattr(
                getattr(error, "response", None),
                "status_code",
                None
            )

            if status == 404:
                raise

            if attempt < retries:
                time.sleep(
                    min(2 ** attempt, 8)
                )

    if last_error:
        raise last_error

    raise RuntimeError(
        "SEC request failed without a response."
    )


# -----------------------------------------
# 4. LOAD SEC COMPANY DIRECTORY
# -----------------------------------------

def get_company_directory() -> pd.DataFrame:
    """
    Retrieve the official SEC company ticker directory.

    Returns:
        DataFrame containing:
        Company_Name, Ticker and CIK.
    """

    url = "https://www.sec.gov/files/company_tickers.json"

    response = sec_get(
        url,
        timeout=45
    )

    payload = response.json()

    if not isinstance(payload, dict):
        raise ValueError(
            "SEC returned an invalid company directory."
        )

    companies = pd.DataFrame(
        payload.values()
    )

    required_columns = {
        "cik_str",
        "ticker",
        "title"
    }

    if not required_columns.issubset(companies.columns):
        raise ValueError(
            "SEC company directory is missing required columns."
        )

    companies = companies[
        ["cik_str", "ticker", "title"]
    ].copy()

    companies["cik_str"] = (
        companies["cik_str"]
        .astype(str)
        .str.replace(r"\.0$", "", regex=True)
        .str.zfill(10)
    )

    companies.columns = [
        "CIK",
        "Ticker",
        "Company_Name"
    ]

    companies["Ticker"] = (
        companies["Ticker"]
        .astype(str)
        .str.upper()
        .str.strip()
    )

    companies["Company_Name"] = (
        companies["Company_Name"]
        .astype(str)
        .str.strip()
    )

    return (
        companies
        .sort_values("Ticker")
        .reset_index(drop=True)
    )


# -----------------------------------------
# 5. SEARCH COMPANY
# -----------------------------------------

def search_company(
    search_term: str,
    limit: int = 20
) -> pd.DataFrame:
    """
    Search companies by ticker or company name.
    """

    term = str(search_term).strip()

    empty = pd.DataFrame(
        columns=[
            "Company_Name",
            "Ticker",
            "CIK"
        ]
    )

    if not term:
        return empty

    companies = get_company_directory()

    term_folded = term.casefold()

    exact = companies[
        (companies["Company_Name"].str.casefold() == term_folded)
        |
        (companies["Ticker"].str.casefold() == term_folded)
    ].copy()

    partial = companies[
        companies["Company_Name"].str.contains(
            term,
            case=False,
            na=False,
            regex=False
        )
        |
        companies["Ticker"].str.contains(
            term,
            case=False,
            na=False,
            regex=False
        )
    ].copy()

    results = (
        pd.concat([exact, partial])
        .drop_duplicates(subset=["Ticker"])
    )

    return (
        results[
            ["Company_Name", "Ticker", "CIK"]
        ]
        .head(limit)
        .reset_index(drop=True)
    )


# -----------------------------------------
# 6. GET COMPANY RECORD
# -----------------------------------------

def get_company_record(
    ticker: str
) -> dict[str, str]:
    """
    Return company information using its ticker.
    """

    ticker = str(ticker).strip().upper()

    companies = get_company_directory()

    match = companies[
        companies["Ticker"] == ticker
    ]

    if match.empty:

        raise ValueError(
            f"{ticker} was not found in the SEC ticker directory. "
            "Try another company name or ticker."
        )

    return match.iloc[0].to_dict()


# -----------------------------------------
# 7. GET SEC COMPANY FACTS
# -----------------------------------------

def get_company_facts(
    company: dict[str, str],
    force_download: bool = False
) -> tuple[dict[str, Any], str]:
    """
    Retrieve SEC Company Facts for a selected company.

    Reuses cached JSON when available.
    Downloads fresh information when necessary.
    """

    ticker = str(
        company["Ticker"]
    ).strip().upper()

    cik_value = str(
        company["CIK"]
    ).strip()

    cik_value = re.sub(
        r"\.0$",
        "",
        cik_value
    )

    if not re.fullmatch(r"[A-Z0-9.-]+", ticker):
        raise ValueError(
            "Invalid company ticker."
        )

    if not cik_value.isdigit():
        raise ValueError(
            f"Invalid SEC CIK for {ticker}."
        )

    cik = cik_value.zfill(10)

    facts_path = (
        COMPANY_FACTS_FOLDER
        / f"{ticker}_company_facts.json"
    )

    # -------------------------------------
    # CHECK LOCAL CACHE
    # -------------------------------------

    if facts_path.exists() and not force_download:

        try:

            with facts_path.open(
                "r",
                encoding="utf-8"
            ) as file:

                cached_facts = json.load(file)

            if (
                isinstance(cached_facts, dict)
                and "facts" in cached_facts
            ):

                return (
                    cached_facts,
                    "Reused saved Company Facts"
                )

        except (
            OSError,
            json.JSONDecodeError
        ):

            # Download fresh data if cache is damaged.
            pass

    # -------------------------------------
    # DOWNLOAD FROM SEC
    # -------------------------------------

    url = (
        "https://data.sec.gov/api/xbrl/companyfacts/"
        f"CIK{cik}.json"
    )

    try:

        facts = sec_get(
            url,
            timeout=60
        ).json()

    except requests.HTTPError as error:

        status = getattr(
            getattr(error, "response", None),
            "status_code",
            None
        )

        if status == 404:

            return (
                {"facts": {}},
                "SEC Company Facts not available for this filer"
            )

        raise

    if (
        not isinstance(facts, dict)
        or "facts" not in facts
    ):

        return (
            {"facts": {}},
            "SEC Company Facts response had no facts section"
        )

    # -------------------------------------
    # SAVE LOCAL CACHE
    # -------------------------------------

    temporary_path = facts_path.with_suffix(
        ".json.tmp"
    )

    with temporary_path.open(
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            facts,
            file
        )

    temporary_path.replace(facts_path)

    return (
        facts,
        "Downloaded and saved Company Facts"
    )