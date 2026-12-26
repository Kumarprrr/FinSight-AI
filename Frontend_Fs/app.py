# FinSight AI
# Financial Intelligence & Risk Analysis Platform
# Dynamic, on-demand Streamlit application

from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import requests
import streamlit as st
from bs4 import BeautifulSoup
from dotenv import load_dotenv

# 1. APPLICATION CONFIGURATION

BACKEND_URL = os.getenv(
    "BACKEND_URL",
    "https://finsight-ai-backend-unks.onrender.com"
).rstrip("/")

PROJECT_PATH = Path(__file__).resolve().parent
DATA_PATH = PROJECT_PATH / "data"
FILINGS_FOLDER = DATA_PATH / "raw" / "sec_filings"
COMPANY_FACTS_FOLDER = DATA_PATH / "raw" / "company_facts"
VECTOR_DB_PATH = DATA_PATH / "processed" / "chroma_db"

for folder in (FILINGS_FOLDER, COMPANY_FACTS_FOLDER, VECTOR_DB_PATH):
    folder.mkdir(parents=True, exist_ok=True)

# Find the project .env file even when app.py is inside a subfolder
# such as frontend/. Prefer the closest .env file to this app.
ENV_FILE = next(
    (folder / ".env" for folder in (PROJECT_PATH, *PROJECT_PATH.parents)
     if (folder / ".env").is_file()),
    PROJECT_PATH / ".env",
)
load_dotenv(ENV_FILE, override=True)

SEC_USER_AGENT = os.getenv(
    "SEC_USER_AGENT",
    "FinSightAI contact@example.com"
)
SEC_HEADERS = {"User-Agent": SEC_USER_AGENT}

# Support Groq and OpenRouter. Remove surrounding whitespace from key values.
GROQ_API_KEY = (os.getenv("GROQ_API_KEY") or "").strip()
OPENROUTER_API_KEY = (os.getenv("OPENROUTER_API_KEY") or "").strip()

if GROQ_API_KEY:
    LLM_API_KEY = GROQ_API_KEY
    LLM_BASE_URL = os.getenv(
        "LLM_BASE_URL", "https://api.groq.com/openai/v1"
    )
    DEFAULT_LLM_MODEL = "openai/gpt-oss-120b"
elif OPENROUTER_API_KEY:
    LLM_API_KEY = OPENROUTER_API_KEY
    LLM_BASE_URL = os.getenv(
        "LLM_BASE_URL", "https://openrouter.ai/api/v1"
    )
    DEFAULT_LLM_MODEL = "openai/gpt-oss-120b:free"
else:
    LLM_API_KEY = None
    LLM_BASE_URL = None
    DEFAULT_LLM_MODEL = "openai/gpt-oss-120b"

LLM_MODEL = (
    os.getenv("LLM_MODEL")
    or os.getenv("OPENROUTER_MODEL")
    or os.getenv("GROQ_MODEL")
    or DEFAULT_LLM_MODEL
)

ANNUAL_FILING_FORMS = {
    "10-K", "10-K/A", "20-F", "20-F/A", "40-F", "40-F/A"
}

# Standard SEC XBRL tags used by the updated notebook.
# A metric is extracted only when the selected company's SEC facts contain its tag.
DYNAMIC_METRIC_TAGS = {
    "us-gaap": {
        "Revenue": [
            "RevenueFromContractWithCustomerExcludingAssessedTax",
            "SalesRevenueNet",
            "Revenues",
        ],
        "Net Income": ["NetIncomeLoss", "ProfitLoss"],
        "Gross Profit": ["GrossProfit"],
        "Operating Income": ["OperatingIncomeLoss"],
        "Cost of Revenue": ["CostOfRevenue", "CostOfGoodsAndServicesSold"],
        "Operating Expenses": ["OperatingExpenses"],
        "Research and Development Expense": ["ResearchAndDevelopmentExpense"],
        "Selling, General and Administrative Expense": [
            "SellingGeneralAndAdministrativeExpense"
        ],
        "Interest Expense": [
            "InterestExpenseNonOperating",
            "InterestAndDebtExpense",
        ],
        "Income Tax Expense": ["IncomeTaxExpenseBenefit"],
        "Total Assets": ["Assets"],
        "Current Assets": ["AssetsCurrent"],
        "Cash and Cash Equivalents": [
            "CashAndCashEquivalentsAtCarryingValue"
        ],
        "Accounts Receivable": ["AccountsReceivableNetCurrent"],
        "Inventory": ["InventoryNet"],
        "Property, Plant and Equipment": ["PropertyPlantAndEquipmentNet"],
        "Total Liabilities": ["Liabilities"],
        "Current Liabilities": ["LiabilitiesCurrent"],
        "Long-Term Debt": ["LongTermDebtNoncurrent", "LongTermDebt"],
        "Short-Term Debt": ["ShortTermBorrowings", "ShortTermDebtCurrent"],
        "Stockholders' Equity": ["StockholdersEquity"],
        "Retained Earnings": ["RetainedEarningsAccumulatedDeficit"],
        "Operating Cash Flow": [
            "NetCashProvidedByUsedInOperatingActivities"
        ],
        "Investing Cash Flow": [
            "NetCashProvidedByUsedInInvestingActivities"
        ],
        "Financing Cash Flow": [
            "NetCashProvidedByUsedInFinancingActivities"
        ],
        "Capital Expenditures": [
            "PaymentsToAcquirePropertyPlantAndEquipment"
        ],
        "Dividends Paid": ["PaymentsOfDividendsCommonStock"],
    },
    "ifrs-full": {
        "Revenue": ["Revenue", "RevenueFromContractsWithCustomers"],
        "Net Income": ["ProfitLoss"],
        "Total Assets": ["Assets"],
        "Total Liabilities": ["Liabilities"],
        "Cash and Cash Equivalents": ["CashAndCashEquivalents"],
    },
}

FLOW_METRICS = {
    "Revenue",
    "Net Income",
    "Gross Profit",
    "Operating Income",
    "Cost of Revenue",
    "Operating Expenses",
    "Research and Development Expense",
    "Selling, General and Administrative Expense",
    "Interest Expense",
    "Income Tax Expense",
    "Operating Cash Flow",
    "Investing Cash Flow",
    "Financing Cash Flow",
    "Capital Expenditures",
    "Dividends Paid",
}

# Keep the familiar column names already used by the existing dashboard.
CORE_METRIC_COLUMNS = {
    "Revenue": "Revenue_Billion",
    "Net Income": "Net_Income_Billion",
    "Total Assets": "Total_Assets_Billion",
    "Total Liabilities": "Total_Liabilities_Billion",
    "Cash and Cash Equivalents": "Cash_Billion",
}


def metric_column_name(metric: str) -> str:
    """Convert a financial metric name into its USD-billions data column."""
    if metric in CORE_METRIC_COLUMNS:
        return CORE_METRIC_COLUMNS[metric]
    safe_name = re.sub(r"[^A-Za-z0-9]+", "_", metric).strip("_")
    return f"{safe_name}_Billion"


FINANCIAL_METRIC_COLUMNS = {
    metric: metric_column_name(metric)
    for metric in DYNAMIC_METRIC_TAGS["us-gaap"]
}

# Additional fields produced by the FastAPI financial_service.
# EPS values are USD per share; the remaining values use the units
# documented by the backend service.
FINANCIAL_METRIC_COLUMNS.update({
    "Depreciation and Amortization": "Depreciation_and_Amortization_Billion",
    "Basic EPS": "Basic_EPS_USD_Per_Share",
    "Diluted EPS": "Diluted_EPS_USD_Per_Share",
    "Total Debt": "Total_Debt_Billion",
    "Working Capital": "Working_Capital_Billion",
    "Current Ratio": "Current_Ratio",
    "Quick Ratio": "Quick_Ratio",
    "Debt-to-Equity Ratio": "Debt_to_Equity_Ratio",
    "Return on Equity": "Return_on_Equity_%",
    "Return on Assets": "Return_on_Assets_%",
    "Operating Profit Margin": "Operating_Profit_Margin_%",
    "EBITDA Margin": "EBITDA_Margin_%",
})


st.set_page_config(
    page_title="FinSight AI | Financial Intelligence",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# 2. PROFESSIONAL STREAMLIT THEME

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=Poppins:ital,wght@0,500;0,600;0,700;0,800;1,500;1,600;1,700&display=swap');

    :root {
        --finsight-bg: #1A0B10;
        --finsight-panel: #260F17;
        --finsight-panel-2: #32131E;
        --finsight-border: #5A1C30;
        --finsight-text: #F1F5F4;
        --finsight-muted: #C5A5AE;
        --finsight-accent: #C32148;
        --finsight-accent-strong: #C32148;
        --finsight-lavender: #A5B4FC;
    }

    html, body, [class*="css"], [data-testid="stAppViewContainer"] {
    font-family: "Palatino Linotype", serif;
    font-style: italic;
    font-weight: bold;
}

    .stApp {
        background: radial-gradient(ellipse at 78% 0%, rgba(195, 33, 72, 0.22), transparent 38%), #1A0B10;
        color: var(--finsight-text);
    }
    

    [data-testid="stHeader"] { background: rgba(26, 11, 16, 0.92); }
    [data-testid="stSidebar"] {
        background: #16080D !important;
        border-right: 1px solid #5A1C30;
    }
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p { color: #C2D0C9; }
    [data-testid="stSidebar"] [data-testid="stRadio"] label {
        border-radius: 10px;
        padding: 7px 9px;
        transition: background 0.18s ease, color 0.18s ease;
    }
    [data-testid="stSidebar"] [data-testid="stRadio"] label:hover { background: #3A1422; }
    /* SIDEBAR NAVIGATION FONT */
[data-testid="stSidebar"] [data-testid="stRadio"] label p {
    font-family: "Palatino Linotype", serif !important;
    font-size: 19px !important;
    font-style: italic !important;
    font-weight: 700 !important;
    line-height: 1.5 !important;
}

/* DATA & AI SERVICES HEADING */
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p strong {
    font-family: "Palatino Linotype", serif !important;
    font-size: 20px !important;
    font-style: italic !important;
    font-weight: 700 !important;
}

/* DATA & AI SERVICES DESCRIPTION */
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] p {
    font-family: "Palatino Linotype", serif !important;
    font-size: 16px !important;
    font-style: italic !important;
    font-weight: 700 !important;
    line-height: 1.6 !important;
}

    .brand-lockup { display: flex; align-items: center; gap: 12px; padding: 8px 2px 20px; }
    .brand-mark {
        width: 44px; height: 44px; border-radius: 14px; display: flex;
        align-items: center; justify-content: center; color: #FFFFFF;
        font: 800 23px 'Poppins', sans-serif;
        background: linear-gradient(135deg, #E85A7A, #C32148);
        box-shadow: 0 8px 26px rgba(195, 33, 72, 0.24);
    }
    .brand-name {
        color: #F4FBF7; font: italic 700 20px 'Poppins', sans-serif;
        letter-spacing: -0.7px; line-height: 1.15;
    }
    .brand-subtitle {
        color: #91A99D; font: 600 9px 'Inter', sans-serif;
        margin-top: 5px; letter-spacing: 1.45px; text-transform: uppercase;
    }

    .eyebrow {
        color: var(--finsight-accent); text-transform: uppercase;
        letter-spacing: 1.8px; font: 800 10px 'Inter', sans-serif; margin-bottom: 9px;
    }
    .page-title {
        color: #F3F8F5; font: italic 700 clamp(28px, 3vw, 38px) 'Poppins', sans-serif;
        line-height: 1.18; letter-spacing: -1.25px; margin: 0 0 8px;
    }
    .page-subtitle { color: var(--finsight-muted); font-size: 13px; line-height: 1.7; margin-bottom: 25px; }

    .hero-panel {
        padding: 29px 31px; margin: 8px 0 23px; border-radius: 19px;
        border: 1px solid #70233B;
        background: linear-gradient(115deg, rgba(66, 18, 34, 0.98), rgba(35, 12, 21, 0.97));
        box-shadow: 0 16px 42px rgba(0, 0, 0, 0.24), inset 0 1px rgba(255,255,255,0.025);
    }
    .hero-heading {
        color: #F2FBF6; font: italic 700 26px 'Poppins', sans-serif;
        letter-spacing: -0.7px; margin-bottom: 9px;
    }
    .hero-copy { color: #B8CDC2; font-size: 13px; line-height: 1.85; max-width: 850px; }

    .section-heading {
        color: #EAF4EE; font: 600 18px 'Poppins', sans-serif;
        letter-spacing: -0.25px; margin: 24px 0 12px;
    }
    .section-caption { color: var(--finsight-muted); font-size: 12px; margin-top: -7px; margin-bottom: 15px; }

    .metric-card {
        min-height: 128px; padding: 19px 20px; border-radius: 16px;
        border: 1px solid #572033;
        background: linear-gradient(145deg, #32131E, #210D15 78%);
        box-shadow: 0 10px 27px rgba(0,0,0,0.19);
        transition: transform 0.2s ease, border-color 0.2s ease, box-shadow 0.2s ease;
    }
    .metric-card:hover { transform: translateY(-3px); border-color: #C32148; box-shadow: 0 14px 30px rgba(0,0,0,0.25); }
    .metric-label { color: #A8BDB1; font-size: 13px; font-weight: 600; text-transform: uppercase; letter-spacing: 1px; }
.metric-value {
    color: var(--finsight-accent); font: 600 clamp(26px, 2.6vw, 36px) 'Inter', sans-serif;
    letter-spacing: -0.5px; margin-top: 13px; line-height: 1.2; overflow-wrap: anywhere;
}
.metric-note { color: #82998D; font-size: 12px; margin-top: 8px; }

    .info-strip {
        padding: 13px 16px; border-radius: 12px; border: 1px solid #5A1C30;
        background: rgba(55, 16, 30, 0.86); color: #C2D5CA; font-size: 12px; line-height: 1.65;
    }
    .status-dot { color: var(--finsight-accent); font-weight: 700; }

    div[data-testid="stButton"] button, div[data-testid="stFormSubmitButton"] button {
        border-radius: 10px; border: 1px solid #9E2342;
        background: linear-gradient(135deg, #C32148, #8F1836); color: #F2FFF7;
        font-weight: 700; min-height: 41px; transition: all 0.18s ease;
    }
    div[data-testid="stButton"] button:hover, div[data-testid="stFormSubmitButton"] button:hover {
        border-color: #F06A89; background: linear-gradient(135deg, #D9365D, #A51D3D);
        color: white; box-shadow: 0 6px 19px rgba(195, 33, 72, 0.24);
    }

    [data-testid="stTextInput"] input, [data-testid="stTextArea"] textarea,
    [data-testid="stSelectbox"] div[data-baseweb="select"] > div,
    [data-testid="stChatInput"] textarea {
    width: 100% !important;
    min-height: 65px !important;
    height: 65px !important;
    padding: 14px 18px !important;
    font-size: 18px !important;
    background: #210D15;
    border-color: #642238;
    border-radius: 12px;
    color: #EDF5F0;
}
    [data-testid="stTextInput"] input:focus, [data-testid="stTextArea"] textarea:focus {
        border-color: #C32148; box-shadow: 0 0 0 1px #C32148;
    }
    [data-testid="stDataFrame"] { border: 1px solid #572033; border-radius: 12px; overflow: hidden; }
    [data-testid="stMetric"] { background: #32131E; border: 1px solid #572033; padding: 14px 16px; border-radius: 12px; }
    [data-testid="stMetricLabel"] p { color: #A8BDB1; }
    [data-testid="stMetricValue"] { color: #C32148; font-family: 'Poppins', sans-serif; }
    [data-testid="stVerticalBlockBorderWrapper"] { border-color: #572033 !important; border-radius: 14px; }
    [data-testid="stChatMessage"] { background: #260F17; border: 1px solid #5A1C30; border-radius: 13px; }
    [data-testid="stAlert"] { border-radius: 11px; }
    hr { border-color: #572033; }
    .footer { text-align: center; color: #71877B; font-size: 10px; padding: 22px 0 9px; letter-spacing: 0.35px; line-height: 1.8; }

    /* 3. CONSISTENT APPLICATION-WIDE TYPOGRAPHY
       Keep the existing layout and colors; unify font family and style. */
    [data-testid="stAppViewContainer"],
    [data-testid="stAppViewContainer"] *,
    [data-testid="stSidebar"],
    [data-testid="stSidebar"] * {
        font-family: "Palatino Linotype", "Book Antiqua", Palatino, serif !important;
        font-style: italic !important;
    }

    /* Main application text */
    [data-testid="stAppViewContainer"] p,
    [data-testid="stAppViewContainer"] li,
    [data-testid="stAppViewContainer"] label,
    [data-testid="stAppViewContainer"] small,
    [data-testid="stAppViewContainer"] [data-testid="stMarkdownContainer"],
    [data-testid="stAppViewContainer"] [data-testid="stCaptionContainer"],
    [data-testid="stSidebar"] p,
    [data-testid="stSidebar"] label,
    [data-testid="stSidebar"] [data-testid="stCaptionContainer"] {
        font-weight: 700 !important;
    }

    /* Headings retain a clear size hierarchy */
    [data-testid="stAppViewContainer"] h1,
    [data-testid="stAppViewContainer"] h2,
    [data-testid="stAppViewContainer"] h3,
    [data-testid="stAppViewContainer"] h4,
    [data-testid="stAppViewContainer"] h5,
    [data-testid="stAppViewContainer"] h6 {
        font-family: "Palatino Linotype", "Book Antiqua", Palatino, serif !important;
        font-style: italic !important;
        font-weight: 700 !important;
    }

    /* Buttons, form controls and chat input */
    [data-testid="stAppViewContainer"] button,
    [data-testid="stAppViewContainer"] input,
    [data-testid="stAppViewContainer"] textarea,
    [data-testid="stAppViewContainer"] [role="combobox"],
    [data-testid="stAppViewContainer"] [data-baseweb="select"] *,
    [data-testid="stSidebar"] button,
    [data-testid="stSidebar"] input,
    [data-testid="stSidebar"] [role="combobox"],
    [data-testid="stSidebar"] [data-baseweb="select"] * {
        font-family: "Palatino Linotype", "Book Antiqua", Palatino, serif !important;
        font-style: italic !important;
        font-weight: 700 !important;
    }

    /* Metrics, dataframe/table text, alerts and chat messages */
    [data-testid="stMetric"] *,
    [data-testid="stDataFrame"] *,
    [data-testid="stTable"] *,
    [data-testid="stAlert"] *,
    [data-testid="stChatMessage"] * {
        font-family: "Palatino Linotype", "Book Antiqua", Palatino, serif !important;
        font-style: italic !important;
        font-weight: 700 !important;
    }

    /* Keep numerical metric values prominent and readable */
    [data-testid="stMetricValue"] {
        font-family: "Palatino Linotype", "Book Antiqua", Palatino, serif !important;
        font-style: italic !important;
        font-weight: 700 !important;
    }

    /* Preserve Streamlit Material Symbols icons while using the app-wide font. */
    .material-symbols-rounded,
    .material-symbols-outlined,
    .material-icons,
    [data-testid="stIconMaterial"] {
        font-family: "Material Symbols Rounded" !important;
        font-style: normal !important;
        font-weight: 400 !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def page_header(title: str, subtitle: str, eyebrow: str = "FINSIGHT AI") -> None:
    st.markdown(
        f'<div class="eyebrow">{eyebrow}</div>'
        f'<div class="page-title">{title}</div>'
        f'<div class="page-subtitle">{subtitle}</div>',
        unsafe_allow_html=True,
    )


def section_header(title: str, caption: str | None = None) -> None:
    st.markdown(
        f'<div class="section-heading">{title}</div>',
        unsafe_allow_html=True,
    )
    if caption:
        st.markdown(
            f'<div class="section-caption">{caption}</div>',
            unsafe_allow_html=True,
        )


def metric_card(label: str, value: str, note: str = "SEC EDGAR") -> None:
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">{label}</div>
            <div class="metric-value">{value}</div>
            <div class="metric-note">{note}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

# 3. SEC REQUEST HELPERS AND COMPANY DIRECTORY

def sec_get(url: str, timeout: int = 45, retries: int = 4) -> requests.Response:
    """Request SEC data politely and retry temporary server/rate-limit errors."""
    last_error: Exception | None = None

    for attempt in range(1, retries + 1):
        try:
            response = requests.get(url, headers=SEC_HEADERS, timeout=timeout)

            if response.status_code in {403, 429, 500, 502, 503, 504}:
                raise requests.HTTPError(
                    f"SEC returned HTTP {response.status_code}. Check SEC_USER_AGENT "
                    "in your .env file and try again later.",
                    response=response,
                )

            response.raise_for_status()
            time.sleep(0.15)
            return response

        except requests.RequestException as error:
            last_error = error
            status = getattr(getattr(error, "response", None), "status_code", None)
            if status == 404:
                raise
            if attempt < retries:
                time.sleep(min(2 ** attempt, 8))

    if last_error:
        raise last_error
    raise RuntimeError("SEC request failed without a response.")


@st.cache_data(ttl=24 * 60 * 60, show_spinner=False)
@st.cache_data(ttl=24 * 60 * 60, show_spinner=False)
def get_company_directory() -> pd.DataFrame:
    """Load and cache the SEC ticker directory used by the dynamic search."""
    url = "https://www.sec.gov/files/company_tickers.json"
    response = sec_get(url, timeout=45)
    companies = pd.DataFrame(response.json().values())

    companies["cik_str"] = (
        companies["cik_str"].astype(str).str.replace(r"\.0$", "", regex=True).str.zfill(10)
    )
    companies.columns = ["CIK", "Ticker", "Company_Name"]
    companies["Ticker"] = companies["Ticker"].astype(str).str.upper().str.strip()
    companies["Company_Name"] = companies["Company_Name"].astype(str).str.strip()
    return companies.sort_values("Ticker").reset_index(drop=True)


def search_company(search_term: str, limit: int = 20) -> pd.DataFrame:
    """Search the SEC ticker directory by exact or partial company name/ticker."""
    term = str(search_term).strip()
    empty = pd.DataFrame(columns=["Company_Name", "Ticker", "CIK"])
    if not term:
        return empty

    companies = get_company_directory()
    term_folded = term.casefold()

    exact = companies[
        (companies["Company_Name"].str.casefold() == term_folded)
        | (companies["Ticker"].str.casefold() == term_folded)
    ].copy()

    partial = companies[
        companies["Company_Name"].str.contains(term, case=False, na=False, regex=False)
        | companies["Ticker"].str.contains(term, case=False, na=False, regex=False)
    ].copy()

    # Remove duplicates by ticker so share classes (GOOG/GOOGL, BRK-A/BRK-B) are all shown.
    results = pd.concat([exact, partial]).drop_duplicates(subset=["Ticker"])
    return results[["Company_Name", "Ticker", "CIK"]].head(limit).reset_index(drop=True)


def get_company_record(ticker: str) -> dict[str, str]:
    """Return a company record from the SEC ticker directory."""
    ticker = str(ticker).strip().upper()
    companies = get_company_directory()
    match = companies[companies["Ticker"] == ticker]

    if match.empty:
        raise ValueError(
            f"{ticker} was not found in the SEC ticker directory. "
            "Try a different company name or ticker symbol."
        )

    return match.iloc[0].to_dict()

# 4. COMPANY FACTS CACHE AND FINANCIAL DATA EXTRACTION

def get_company_facts(company: dict[str, str], force_download: bool = False) -> tuple[dict[str, Any], str]:
    """Reuse a local Company Facts JSON file or download it from SEC EDGAR."""
    ticker = company["Ticker"].upper()
    cik = str(company["CIK"]).zfill(10)
    facts_path = COMPANY_FACTS_FOLDER / f"{ticker}_company_facts.json"

    if facts_path.exists() and not force_download:
        try:
            with facts_path.open("r", encoding="utf-8") as file:
                cached_facts = json.load(file)
            if isinstance(cached_facts, dict) and "facts" in cached_facts:
                return cached_facts, "Reused saved Company Facts"
        except (OSError, json.JSONDecodeError):
            # A damaged cache is downloaded again below.
            pass

    url = f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik}.json"
    try:
        facts = sec_get(url, timeout=60).json()
    except requests.HTTPError as error:
        status = getattr(getattr(error, "response", None), "status_code", None)
        if status == 404:
            return {"facts": {}}, "SEC Company Facts not available for this filer"
        raise

    if not isinstance(facts, dict) or "facts" not in facts:
        return {"facts": {}}, "SEC Company Facts response had no facts section"

    temporary_path = facts_path.with_suffix(".json.tmp")
    with temporary_path.open("w", encoding="utf-8") as file:
        json.dump(facts, file)
    temporary_path.replace(facts_path)

    return facts, "Downloaded and saved Company Facts"


def extract_company_annual_records(
    company: dict[str, str], facts: dict[str, Any]
) -> pd.DataFrame:
    """Extract annual flow and year-end balance-sheet values from XBRL facts."""
    records: list[dict[str, Any]] = []
    cik = str(company["CIK"]).zfill(10)
    facts_by_taxonomy = facts.get("facts", {})

    for taxonomy_priority, (taxonomy, metric_map) in enumerate(DYNAMIC_METRIC_TAGS.items()):
        taxonomy_facts = facts_by_taxonomy.get(taxonomy, {})

        for metric, tags in metric_map.items():
            for tag_priority, tag in enumerate(tags):
                if tag not in taxonomy_facts:
                    continue

                units = taxonomy_facts[tag].get("units", {})
                for unit, unit_records in units.items():
                    if unit not in {"USD", "USDm", "USDbn"}:
                        continue

                    multiplier = {
                        "USD": 1.0,
                        "USDm": 1_000_000.0,
                        "USDbn": 1_000_000_000.0,
                    }[unit]

                    for record in unit_records:
                        if record.get("form") not in ANNUAL_FILING_FORMS:
                            continue

                        end = record.get("end")
                        if not end:
                            continue

                        end_date = pd.to_datetime(end, errors="coerce")
                        if pd.isna(end_date):
                            continue

                        start = record.get("start")
                        if metric in FLOW_METRICS:
                            if not start:
                                continue
                            start_date = pd.to_datetime(start, errors="coerce")
                            if pd.isna(start_date):
                                continue
                            duration = (end_date - start_date).days + 1
                            if not 330 <= duration <= 380:
                                continue
                            period_type = "Annual"
                        else:
                            if start:
                                continue
                            period_type = "Instant"

                        value = record.get("val")
                        if value is None:
                            continue

                        records.append({
                            "Company_Name": company["Company_Name"],
                            "Ticker": company["Ticker"],
                            "CIK": cik,
                            "Metric": metric,
                            "Fiscal Year": int(end_date.year),
                            "Period_Type": period_type,
                            "XBRL_Tag": tag,
                            "Taxonomy": taxonomy,
                            "Tag_Priority": taxonomy_priority * 100 + tag_priority,
                            "Value": float(value) * multiplier,
                            "Value_Billion": float(value) * multiplier / 1_000_000_000,
                            "End Date": end_date,
                            "Filing Date": pd.to_datetime(record.get("filed"), errors="coerce"),
                        })

    if not records:
        return pd.DataFrame()

    result = pd.DataFrame(records)
    result = (
        result.sort_values(
            ["Tag_Priority", "Filing Date"],
            ascending=[True, False],
            na_position="last",
        )
        .drop_duplicates(
            subset=["CIK", "Metric", "End Date"],
            keep="first",
        )
        .drop(columns="Tag_Priority")
        .reset_index(drop=True)
    )
    return result


def build_integrated_financial_data(records: pd.DataFrame) -> pd.DataFrame:
    """Create annual company rows containing every supported notebook metric and ratios."""
    dynamic_columns = list(FINANCIAL_METRIC_COLUMNS.values())
    columns = [
        "Company_Name", "Ticker", "Fiscal Year",
        *dynamic_columns,
        "Net_Profit_Margin_%", "Liabilities_to_Assets_Ratio_%",
        "Cash_to_Liabilities_Ratio_%",
    ]

    if records.empty:
        return pd.DataFrame(columns=list(dict.fromkeys(columns)))

    records = records.copy()
    records["Filing Date"] = pd.to_datetime(records["Filing Date"], errors="coerce")
    records["End Date"] = pd.to_datetime(records["End Date"], errors="coerce")

    # Keep the latest reported value for each metric and fiscal year.
    records = records.sort_values(
        ["Metric", "Fiscal Year", "End Date", "Filing Date"],
        ascending=[True, True, False, False],
        na_position="last",
    ).drop_duplicates(subset=["Ticker", "Metric", "Fiscal Year"], keep="first")

    integrated_rows: list[dict[str, Any]] = []
    for (ticker, fiscal_year), group in records.groupby(["Ticker", "Fiscal Year"]):
        metrics = group.set_index("Metric")["Value_Billion"].to_dict()
        revenue = metrics.get("Revenue", np.nan)
        net_income = metrics.get("Net Income", np.nan)
        assets = metrics.get("Total Assets", np.nan)
        liabilities = metrics.get("Total Liabilities", np.nan)
        cash = metrics.get("Cash and Cash Equivalents", np.nan)

        row = {
            "Company_Name": group["Company_Name"].iloc[0],
            "Ticker": ticker,
            "Fiscal Year": int(fiscal_year),
        }

        # Add every supported metric, not only the five original dashboard metrics.
        for metric, column in FINANCIAL_METRIC_COLUMNS.items():
            row[column] = metrics.get(metric, np.nan)

        row.update({
            "Net_Profit_Margin_%": (
                net_income / revenue * 100
                if pd.notna(net_income) and pd.notna(revenue) and revenue != 0
                else np.nan
            ),
            "Liabilities_to_Assets_Ratio_%": (
                liabilities / assets * 100
                if pd.notna(liabilities) and pd.notna(assets) and assets != 0
                else np.nan
            ),
            "Cash_to_Liabilities_Ratio_%": (
                cash / liabilities * 100
                if pd.notna(cash) and pd.notna(liabilities) and liabilities != 0
                else np.nan
            ),
        })
        integrated_rows.append(row)

    return pd.DataFrame(integrated_rows).reindex(columns=list(dict.fromkeys(columns))).sort_values(
        ["Ticker", "Fiscal Year"]
    ).reset_index(drop=True)


# 5. CHROMADB, EMBEDDINGS AND ON-DEMAND SEC FILING INDEXING

@st.cache_resource(show_spinner=False)
def get_chroma_collection():
    """Open the persistent company-specific ChromaDB collection."""
    import chromadb

    client = chromadb.PersistentClient(path=str(VECTOR_DB_PATH))
    collection = client.get_or_create_collection(
        name="finsight_company_filings",
        metadata={"hnsw:space": "cosine"},
    )
    return client, collection


@st.cache_resource(show_spinner=False)
def get_embedding_model():
    """Load the same SentenceTransformer model used when notebook chunks were made."""
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer("all-MiniLM-L6-v2")


def get_company_chunk_count(collection: Any, ticker: str) -> int:
    """Return the number of filing chunks indexed for one ticker."""
    try:
        result = collection.get(
            where={"Ticker": ticker},
            include=["metadatas"],
        )
        return len(result.get("ids", []))
    except Exception:
        return 0


def find_local_filing(ticker: str) -> Path | None:
    """Find the latest annual filing already downloaded for a ticker (originals first)."""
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
            target.append((match.group(3), path))

    # Use an amendment (10-K/A) only when no original annual report is saved.
    candidates = originals or amendments
    if not candidates:
        return None

    candidates.sort(key=lambda item: item[0], reverse=True)
    return candidates[0][1]


def find_latest_annual_filing(company: dict[str, str]) -> dict[str, str]:
    """Find the latest annual 10-K, 20-F or 40-F in SEC submissions."""
    cik = str(company["CIK"]).zfill(10)
    url = f"https://data.sec.gov/submissions/CIK{cik}.json"
    submissions_data = sec_get(url, timeout=45).json()
    recent = submissions_data.get("filings", {}).get("recent", {})
    submissions = pd.DataFrame(recent)

    if submissions.empty or not {"form", "primaryDocument", "accessionNumber", "filingDate"}.issubset(submissions.columns):
        raise ValueError(f"SEC did not return usable filing details for {company['Ticker']}.")

    annual = submissions[
        submissions["form"].isin(ANNUAL_FILING_FORMS)
        & submissions["primaryDocument"].notna()
        & submissions["accessionNumber"].notna()
        & submissions["filingDate"].notna()
    ].copy()

    # If recent submissions contain no annual filing, inspect the SEC's older filing index.
    if annual.empty:
        older_files = submissions_data.get("filings", {}).get("files", [])
        if older_files:
            older_name = older_files[0].get("name")
            if older_name:
                older_url = f"https://data.sec.gov/submissions/{older_name}"
                older = pd.DataFrame(sec_get(older_url, timeout=45).json())
                if not older.empty:
                    annual = older[
                        older["form"].isin(ANNUAL_FILING_FORMS)
                        & older["primaryDocument"].notna()
                        & older["accessionNumber"].notna()
                        & older["filingDate"].notna()
                    ].copy()

    if annual.empty:
        raise ValueError(
            f"No recent 10-K, 20-F or 40-F annual filing was found for {company['Ticker']}."
        )

    # Prefer the original annual report. Amendments such as 10-K/A are often short
    # and may not contain the financial statements, so they are used only as a fallback.
    originals = annual[~annual["form"].str.endswith("/A")]
    if not originals.empty:
        annual = originals

    row = annual.sort_values("filingDate", ascending=False).iloc[0]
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


def extract_filing_chunks(file_path: Path) -> list[str]:
    """Convert an SEC HTML filing into overlapping text chunks."""
    with file_path.open("r", encoding="utf-8", errors="ignore") as file:
        soup = BeautifulSoup(file.read(), "html.parser")

    for element in soup(["script", "style", "ix:header"]):
        element.decompose()

    filing_text = " ".join(soup.get_text(separator=" ", strip=True).split())

    if not filing_text:
        raise ValueError(f"No readable text could be extracted from {file_path.name}.")

    chunk_size = 1000
    chunk_overlap = 200
    step = chunk_size - chunk_overlap

    chunks = [
        filing_text[start:start + chunk_size]
        for start in range(0, len(filing_text), step)
        if filing_text[start:start + chunk_size].strip()
    ]

    if not chunks:
        raise ValueError(f"No text chunks were created from {file_path.name}.")

    return chunks


def index_company_filing(
    company: dict[str, str], collection: Any, force_download: bool = False
) -> tuple[str, int, str]:
    """Reuse indexed/local filing data or download and index the latest annual filing."""
    ticker = company["Ticker"].upper()
    chunk_count = get_company_chunk_count(collection, ticker)

    if chunk_count and not force_download:
        return "Reused existing ChromaDB filing chunks", chunk_count, ""

    local_file = None if force_download else find_local_filing(ticker)

    if local_file is not None:
        file_path = local_file
        file_name = file_path.name
        match = re.match(
            r"^[^_]+_(10-K|20-F|40-F)(-A)?_([0-9]{4}-[0-9]{2}-[0-9]{2})",
            file_name,
        )
        filing_form = (match.group(1) + ("/A" if match.group(2) else "")) if match else "Annual filing"
        filing_date = match.group(3) if match else ""
        accession = file_path.stem
        filing_status = f"Reused local SEC filing: {file_name}"

    else:
        filing = find_latest_annual_filing(company)
        filing_form = filing["form"]
        filing_date = filing["filing_date"]
        accession = filing["accession"]
        # "10-K/A" contains "/", which is not allowed in a file name.
        safe_form = filing_form.replace("/", "-")
        file_name = f"{ticker}_{safe_form}_{filing_date}_{accession}.html"
        file_path = FILINGS_FOLDER / file_name

        response = sec_get(filing["url"], timeout=90)
        content = response.content
        if len(content) < 10_000 or b"Request Rate Threshold" in content[:5000]:
            raise ValueError(
                f"SEC returned an invalid or incomplete filing document for {ticker}."
            )

        temporary_path = file_path.with_suffix(file_path.suffix + ".tmp")
        temporary_path.write_bytes(content)
        temporary_path.replace(file_path)
        filing_status = f"Downloaded latest {filing_form} from SEC EDGAR"

    chunks = extract_filing_chunks(file_path)
    model = get_embedding_model()
    embeddings = model.encode(
        chunks,
        batch_size=64,
        show_progress_bar=False,
    ).tolist()

    # When refreshing, remove this ticker's old chunks only after new text has
    # been extracted and embedded successfully.
    if force_download and get_company_chunk_count(collection, ticker):
        collection.delete(where={"Ticker": ticker})

    chunk_ids = [
        f"{ticker}_{accession}_chunk_{index}"
        for index in range(1, len(chunks) + 1)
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
        for index in range(1, len(chunks) + 1)
    ]

    collection.upsert(
        ids=chunk_ids,
        documents=chunks,
        embeddings=embeddings,
        metadatas=metadatas,
    )

    return filing_status, len(chunks), file_name


# 6. DYNAMIC COMPANY LOADER

def ensure_company_ready(
    company: dict[str, str],
    force_refresh: bool = False,
) -> dict[str, Any]:
    """Prepare company data through the FastAPI backend."""

    ticker = str(company["Ticker"]).upper().strip()

    response = requests.post(
        f"{BACKEND_URL}/companies/prepare",
        json={
            "ticker": ticker,
            "force_refresh": force_refresh,
        },
        timeout=300,
    )
    if not response.ok:
        st.error(f"Backend status code: {response.status_code}")
        st.error(f"Backend error details: {response.text}")
        response.raise_for_status()
    
    result = response.json()
    
    if result.get("status") != "success":
        raise RuntimeError(
            result.get("detail", "Company preparation failed.")
        )

    raw_financial_df = pd.DataFrame(
        result.get("raw_financial_data", [])
    )

    financial_df = pd.DataFrame(
        result.get("financial_data", [])
    )
    
    return {
        "company": result["company"],
        "raw_financial_df": raw_financial_df,
        "financial_df": financial_df,
        "filing_name": result.get("filing_name"),
        "chunk_count": result.get("chunk_count", 0),
        "status_messages": result.get("status_messages", []),
    }


# 7. LLM AND RAG QUESTION ANSWERING

def get_llm_client():
    """Create an OpenAI-compatible client for the configured provider."""
    if not LLM_API_KEY or not LLM_BASE_URL:
        return None

    from openai import OpenAI

    return OpenAI(
        api_key=LLM_API_KEY,
        base_url=LLM_BASE_URL,
        timeout=90,
        # Avoid automatic retries that can repeat requests during a provider rate limit.
        max_retries=0,
    )


# Common natural-language names for the financial metrics supported by the notebook.
FINANCIAL_METRIC_ALIASES = {
    "Revenue": ["revenue", "sales", "net sales", "total sales", "turnover", "top line", "top-line"],
    "Net Income": [
        "net income", "netincome", "net profit", "net earnings",
        "earnings after tax", "profit after tax", "bottom line", "bottom-line",
    ],
    "Gross Profit": ["gross profit"],
    "Operating Income": [
        "operating income", "operating profit", "income from operations",
    ],
    "Cost of Revenue": [
        "cost of revenue", "cost of sales", "cost of goods sold", "cogs",
    ],
    "Operating Expenses": ["operating expenses", "opex"],
    "Research and Development Expense": [
        "research and development", "r&d", "research development expense",
    ],
    "Selling, General and Administrative Expense": [
        "selling general and administrative", "sg&a", "sga expense",
    ],
    "Interest Expense": ["interest expense", "finance costs"],
    "Income Tax Expense": ["income tax expense", "tax expense"],
    "Total Assets": ["total assets", "assets", "asset base"],
    "Current Assets": ["current assets"],
    "Cash and Cash Equivalents": [
        "cash and cash equivalents", "cash equivalents", "cash balance", "cash",
    ],
    "Accounts Receivable": ["accounts receivable", "receivables"],
    "Inventory": ["inventory", "inventories"],
    "Property, Plant and Equipment": [
        "property plant and equipment", "property and equipment", "fixed assets", "ppe",
    ],
    "Total Liabilities": ["total liabilities", "liabilities", "total obligations"],
    "Current Liabilities": ["current liabilities"],
    "Long-Term Debt": ["long term debt", "long-term debt", "noncurrent debt"],
    "Short-Term Debt": ["short term debt", "short-term debt", "current debt"],
    "Stockholders' Equity": [
        "stockholders equity", "shareholders equity", "total equity",
    ],
    "Retained Earnings": ["retained earnings"],
    "Operating Cash Flow": [
        "operating cash flow", "cash flow from operations", "cash from operations",
        "cash generated from operations",
    ],
    "Investing Cash Flow": [
        "investing cash flow", "cash flow from investing",
    ],
    "Financing Cash Flow": [
        "financing cash flow", "cash flow from financing",
    ],
    "Capital Expenditures": [
        "capital expenditures", "capital expenditure", "capex", "investment in property plant and equipment",
    ],
    "Dividends Paid": ["dividends paid", "cash dividends"],
}


def _normalize_financial_text(value: str) -> str:
    """Normalize text so 'NetIncome' and 'net income' are both recognized."""
    return re.sub(r"[^a-z0-9]", "", str(value).lower())


def _identify_requested_metrics(question: str) -> list[str]:
    """Identify all supported financial metrics explicitly mentioned in a question."""
    normalized_question = _normalize_financial_text(question)
    aliases = [
        (metric, _normalize_financial_text(alias))
        for metric, metric_aliases in FINANCIAL_METRIC_ALIASES.items()
        for alias in metric_aliases
    ]
    matches: list[str] = []

    for metric, alias in sorted(aliases, key=lambda item: len(item[1]), reverse=True):
        if not alias or alias not in normalized_question:
            continue
        has_more_specific_match = any(
            len(other_alias) > len(alias)
            and alias in other_alias
            and other_alias in normalized_question
            for _, other_alias in aliases
        )
        if not has_more_specific_match and metric not in matches:
            matches.append(metric)

    return matches


def build_financial_context(
    financial_df: pd.DataFrame, question: str
) -> tuple[str, str]:
    """Select the requested metric(s), year and available ratios for the LLM."""
    if financial_df.empty:
        return "No structured annual financial metrics are available.", "Financial information"

    query = question.casefold()
    requested_years = [
        int(value) for value in re.findall(r"\b20\d{2}\b", question)
    ]
    requested_metrics = _identify_requested_metrics(question)
    requested_ratios = []

    if any(term in query for term in [
        "net profit margin", "net profit percentage", "profit margin",
    ]):
        requested_ratios.append("Net_Profit_Margin_%")
    if any(term in query for term in [
        "liabilities to assets", "liabilities-to-assets",
        "debt to asset", "debt-to-asset",
    ]):
        requested_ratios.append("Liabilities_to_Assets_Ratio_%")
    if any(term in query for term in [
        "cash to liabilities", "cash-to-liabilities",
    ]):
        requested_ratios.append("Cash_to_Liabilities_Ratio_%")

    broad_question = any(term in query for term in [
        "overall", "financial performance", "financial position",
        "financial health", "financial analysis", "financial summary",
        "financial overview", "company overview", "company analysis",
        "summarize", "summary", "all metrics", "all financial metrics",
        "key metrics", "complete financials", "full financials",
        "show me the numbers", "financial results", "financials",
        "how is the company doing", "how did the company do",
        "overall performance", "company performance", "key figures",
    ])

    if broad_question:
        question_type = "Overall Financial Analysis"
        metric_columns = [
            column for column in FINANCIAL_METRIC_COLUMNS.values()
            if column in financial_df.columns
        ]
        metric_columns += [
            "Net_Profit_Margin_%", "Liabilities_to_Assets_Ratio_%",
            "Cash_to_Liabilities_Ratio_%",
        ]
    else:
        question_type = ", ".join(requested_metrics) if requested_metrics else "Business and Risk Information"
        metric_columns = [
            FINANCIAL_METRIC_COLUMNS[metric]
            for metric in requested_metrics
            if metric in FINANCIAL_METRIC_COLUMNS
        ] + requested_ratios

    data = financial_df.copy()
    if requested_years:
        data = data[data["Fiscal Year"].isin(requested_years)]
    elif not data.empty:
        latest_year = data["Fiscal Year"].max()
        data = data[data["Fiscal Year"] == latest_year]

    available_columns = [
        column for column in metric_columns if column in data.columns
    ]
    selected_columns = [
        column for column in ["Company_Name", "Ticker", "Fiscal Year"] + available_columns
        if column in data.columns
    ]

    if selected_columns and not data.empty:
        context = data[selected_columns].to_string(index=False)
    elif requested_metrics or requested_ratios:
        requested_names = requested_metrics + requested_ratios
        context = (
            "No matching annual structured records were found for: "
            + ", ".join(requested_names)
            + ". Do not substitute a different metric."
        )
    else:
        context = "No catalogued structured metric was identified. Use SEC filing passages for qualitative questions."

    return context, question_type



def financial_qa(
    question: str,
    company: dict[str, str],
    financial_df: pd.DataFrame,
    chat_history: list[dict[str, str]],
) -> tuple[str, list[str]]:
    """Answer using structured company data plus ticker-filtered SEC filing chunks."""
    ticker = company["Ticker"].upper()
    llm_client = get_llm_client()
    if llm_client is None:
        raise ValueError(
            "No LLM API key was found. Add GROQ_API_KEY or OPENROUTER_API_KEY to .env."
        )

    _, collection = get_chroma_collection()
    model = get_embedding_model()

    financial_context, question_type = build_financial_context(financial_df, question)
    question_embedding = model.encode(question).tolist()

    results = collection.query(
        query_embeddings=[question_embedding],
        # Fewer chunks reduce prompt tokens while retaining relevant filing evidence.
        n_results=4,
        where={"Ticker": ticker},
        include=["documents", "metadatas"],
    )

    documents = (results.get("documents") or [[]])[0]
    metadata_rows = (results.get("metadatas") or [[]])[0]
    # Keep only a small amount of relevant filing text in each request.
    retrieved_context = "\n\n".join(
        str(document)[:1600] for document in documents[:4]
    )
    source_files = list(dict.fromkeys(
        item.get("File_Name")
        for item in metadata_rows
        if item and item.get("File_Name")
    ))

    if not documents and financial_df.empty:
        raise ValueError(
            f"No structured financial data or SEC filing chunks are available for {ticker}."
        )

    system_prompt = f"""You are FinSight AI, a clear and professional financial research assistant.

Company: {ticker}
Question type: {question_type}

Use supplied SEC financial data for numerical answers and filing passages for explanations or risks.
You are allowed and expected to calculate derived financial metrics
using the numerical values provided in Structured Financial Information.

For example:
- Free Cash Flow = Operating Cash Flow - Capital Expenditure.
- Free Cash Flow Margin (%) = (Free Cash Flow / Revenue) * 100.

When all required input values are available:
1. Perform the calculation.
2. Show the formula and substitute the actual values.
3. Show the final result with appropriate units.
4. Label calculated values as "Calculated by FinSight AI", not "SEC-reported".
5. Never refuse a calculation merely because the result is not directly disclosed in the SEC filing.

If a required input is missing, explain which input is unavailable. Never invent values.
Keep metric names, fiscal years and units accurate. Revenue is not net income.
Values ending in _Billion are USD billions; values ending in _% are percentages.
Do not invent figures, causes, predictions or filing claims. State when information is unavailable.
Describe liabilities/assets as the Liabilities-to-Assets Ratio, not total debt.
Describe cash/liabilities only as a comparison, not proof of short-term liquidity.
Answer directly in simple professional English. Use headings or a compact table when useful.
For follow-ups, use recent chat context. Always answer for {ticker}.
"""

    messages: list[dict[str, str]] = [{"role": "system", "content": system_prompt}]
    # Include only the last two exchanges and trim long messages to control input tokens.
    recent_history = chat_history[-4:]
    messages.extend([
        {"role": item["role"], "content": str(item["content"])[:1000]}
        for item in recent_history
        if item.get("role") in {"user", "assistant"}
    ])
    messages.append({
        "role": "user",
        "content": f"""
Structured Financial Information:
{financial_context}

SEC Filing Context:
{retrieved_context}

User Question:
{question}
""",
    })

    try:
        response = llm_client.chat.completions.create(
            model=LLM_MODEL,
            messages=messages,
            temperature=0.1,
            max_tokens=700,
        )
    except Exception as error:
        if getattr(error, "status_code", None) == 429:
            raise RuntimeError(
                "The LLM provider rate limit was reached. Wait for the provider's reset window. "
                "A 429 can mean a requests-per-minute or tokens-per-minute limit, "
                "not only the daily token allowance."
            ) from error
        raise

    answer = response.choices[0].message.content or "The language model returned an empty response."
    if source_files:
        answer += "\n\n**SEC Filing Sources:**\n" + "\n".join(
            f"- {source}" for source in source_files
        )
    else:
        answer += "\n\n**SEC Filing Sources:** No source file was returned for this question."

    chat_history.append({"role": "user", "content": question})
    chat_history.append({"role": "assistant", "content": answer})

    return answer, source_files


def generate_comparison_summary(
    comparison_table: pd.DataFrame,
    company_names: list[str],
) -> str:
    """
    Generate an AI comparison summary through the FastAPI backend.
    """

    comparison_data = (
        comparison_table
        .astype(object)
        .where(pd.notna(comparison_table), None)
        .to_dict(orient="records")
    )

    response = requests.post(
        f"{BACKEND_URL}/comparison/summary",
        json={
            "comparison_data": comparison_data,
            "company_names": company_names,
        },
        timeout=120,
    )
    if not response.ok:
        try:
            error_detail = response.json().get("detail", response.text)
        except ValueError:
            error_detail = response.text

        raise RuntimeError(
            f"Comparison API error ({response.status_code}): "
            f"{error_detail}"
        )

    result = response.json()

    if result.get("status") != "success":
        raise RuntimeError(
            result.get(
                "detail",
                "Comparison summary generation failed."
            )
        )

    return result["summary"]

# 8. DATA PRESENTATION HELPERS

def format_billions(value: Any) -> str:
    if pd.isna(value):
        return "N/A"
    return f"${float(value):,.2f}B"


def format_percent(value: Any) -> str:
    if pd.isna(value):
        return "N/A"
    return f"{float(value):,.2f}%"


def style_chart(fig: Any, height: int = 390) -> Any:
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, sans-serif", color="#D6E3DC", size=12),
        title=dict(font=dict(size=16, color="#edf4fb"), x=0.02),
        margin=dict(l=16, r=16, t=55, b=18),
        height=height,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        xaxis=dict(showgrid=False, zeroline=False),
        yaxis=dict(gridcolor="rgba(148,166,189,0.12)", zeroline=False),
    )
    return fig


def show_financial_table(data: pd.DataFrame) -> None:
    if data.empty:
        st.info("No financial records are available for this company.")
        return

    display = data.copy()
    numeric_columns = display.select_dtypes(include=[np.number]).columns
    for column in numeric_columns:
        if column.endswith("_Billion"):
            display[column] = display[column].map(
                lambda value: f"${value:,.2f}B" if pd.notna(value) else "N/A"
            )
        elif column.endswith("_%"):
            display[column] = display[column].map(
                lambda value: f"{value:,.2f}%" if pd.notna(value) else "N/A"
            )
        elif column.endswith("_USD_Per_Share"):
            display[column] = display[column].map(
                lambda value: f"${value:,.2f}" if pd.notna(value) else "N/A"
            )
        elif column in {"Current_Ratio", "Quick_Ratio", "Debt_to_Equity_Ratio"}:
            display[column] = display[column].map(
                lambda value: f"{value:,.2f}x" if pd.notna(value) else "N/A"
            )
    st.dataframe(display, use_container_width=True, hide_index=True)


def companies_mentioned_in_question(question: str) -> list[dict[str, str]]:
    """Return SEC companies explicitly named by company name or ticker."""
    companies = get_company_directory()
    normalized_question = _normalize_financial_text(question)
    matches: dict[str, dict[str, str]] = {}

    suffixes = (
        "incorporated", "corporation", "company", "limited",
        "holdings", "group", "inc", "corp", "co", "ltd", "plc",
    )

    for row in companies.itertuples(index=False):
        ticker = str(row.Ticker).upper()
        ticker_pattern = rf"(?<![A-Z0-9]){re.escape(ticker)}(?![A-Z0-9])"
        ticker_found = (
            len(ticker) >= 3
            and re.search(ticker_pattern, question.upper()) is not None
        )

        company_name = str(row.Company_Name)
        base_name = company_name
        for suffix in suffixes:
            base_name = re.sub(
                rf"\b{re.escape(suffix)}\b",
                " ",
                base_name,
                flags=re.IGNORECASE,
            )
        normalized_name = _normalize_financial_text(base_name)
        name_found = (
            len(normalized_name) >= 4
            and normalized_name in normalized_question
        )

        if ticker_found or name_found:
            matches[ticker] = {
                "Company_Name": company_name,
                "Ticker": ticker,
                "CIK": str(row.CIK).zfill(10),
            }

    return list(matches.values())


def find_company_in_question(question: str, default_company: dict[str, str]) -> dict[str, str]:
    """Use an explicitly mentioned SEC company name/ticker, otherwise keep the current company."""
    matches = companies_mentioned_in_question(question)

    if not matches:
        return default_company

    if len(matches) > 1:
        names = ", ".join(
            f"{item['Company_Name']} ({item['Ticker']})"
            for item in matches
        )
        raise ValueError(
            f"Your question mentions more than one company: {names}. "
            "Please ask about one company at a time, or use the Company Comparison page."
        )

    return matches[0]


def current_company_data() -> tuple[dict[str, str] | None, pd.DataFrame]:
    ticker = st.session_state.get("active_ticker")
    if not ticker:
        return None, pd.DataFrame()

    loaded = st.session_state.get("loaded_companies", {}).get(ticker)
    if not loaded:
        return None, pd.DataFrame()

    return loaded["company"], loaded["financial_df"]


def select_company_from_query(label: str, query_key: str, select_key: str) -> dict[str, str] | None:
    """Reusable name/ticker lookup for multi-company comparison."""
    query = st.text_input(
        label,
        placeholder="Enter a company name or ticker...",
        key=query_key,
    )
    if not query.strip():
        return None

    try:
        matches = search_company(query, limit=20)
    except Exception as error:
        st.error(f"Company search failed: {error}")
        return None

    if matches.empty:
        st.caption("No ticker-mapped SEC company matched this search.")
        return None

    options = matches["Ticker"].tolist()
    ticker = st.selectbox(
        "Choose matching company",
        options,
        format_func=lambda value: (
            f"{matches.loc[matches['Ticker'] == value, 'Company_Name'].iloc[0]} ({value})"
        ),
        key=select_key,
    )
    return matches.loc[matches["Ticker"] == ticker].iloc[0].to_dict()

# 9. SESSION STATE

if "loaded_companies" not in st.session_state:
    st.session_state.loaded_companies = {}
if "active_ticker" not in st.session_state:
    st.session_state.active_ticker = None
if "company_search_results" not in st.session_state:
    st.session_state.company_search_results = pd.DataFrame(
        columns=["Company_Name", "Ticker", "CIK"]
    )
if "chat_histories" not in st.session_state:
    st.session_state.chat_histories = {}
if "risk_reports" not in st.session_state:
    st.session_state.risk_reports = {}

# 10. SIDEBAR: DYNAMIC COMPANY SEARCH AND NAVIGATION

with st.sidebar:
    st.markdown(
        """
        <div class="brand-lockup">
            <div class="brand-mark">F</div>
            <div>
                <div class="brand-name">FinSight AI</div>
                <div class="brand-subtitle">Financial Intelligence</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("**COMPANY WORKSPACE**")

    # Keep the search input and submit button as separate UI elements.
    # This removes Streamlit's "Press Enter to submit form" hint from the input.
    with st.container():
        search_term = st.text_input(
            "Search SEC company directory",
            placeholder="Company name or ticker (e.g. Tesla / TSLA)",
            key="company_directory_search_input",
        )

    with st.container():
        search_clicked = st.button(
            "Search companies",
            use_container_width=True,
            key="company_directory_search_button",
        )

    if search_clicked:
        try:
            st.session_state.company_search_results = search_company(search_term, limit=20)
            if st.session_state.company_search_results.empty:
                st.warning("No matching ticker-mapped SEC company was found.")
        except Exception as error:
            st.error(f"SEC company search failed: {error}")

    search_results = st.session_state.company_search_results
    if not search_results.empty:
        selected_search_ticker = st.selectbox(
            "Search results",
            search_results["Ticker"].tolist(),
            format_func=lambda value: (
                f"{search_results.loc[search_results['Ticker'] == value, 'Company_Name'].iloc[0]} ({value})"
            ),
            key="sidebar_company_choice",
        )

        if st.button("Load company", use_container_width=True, type="primary"):
            selected_company = search_results.loc[
                search_results["Ticker"] == selected_search_ticker
            ].iloc[0].to_dict()

            try:
                with st.spinner(
                    f"Preparing {selected_company['Company_Name']} — reusing saved data "
                    "or downloading missing SEC information..."
                ):
                    loaded_result = ensure_company_ready(selected_company)

                st.session_state.loaded_companies[selected_search_ticker] = loaded_result
                st.session_state.active_ticker = selected_search_ticker
                st.rerun()

            except Exception as error:
                st.error(f"Could not prepare {selected_search_ticker}: {error}")

    st.divider()

    active_ticker = st.session_state.get("active_ticker")
    loaded_companies = st.session_state.get("loaded_companies", {})

    if active_ticker and active_ticker in loaded_companies:
        active_company = loaded_companies[active_ticker]["company"]
        st.markdown("**ACTIVE COMPANY**")
        st.markdown(f"**{active_company['Company_Name']}**")
        st.caption(f"{active_ticker}  ·  CIK {active_company['CIK']}")
        st.markdown(
            f'<div class="info-strip"><span class="status-dot">●</span> Company data loaded</div>',
            unsafe_allow_html=True,
        )
        # Show what was reused or downloaded (kept in session state, so it survives st.rerun()).
        for message in loaded_companies[active_ticker]["status_messages"]:
            st.caption(f"• {message}")
    else:
        st.info("Search for a company above to load its SEC financial data and filing documents.")

    st.divider()
    page_icons = {
    "Dashboard": "◈",
    "Company Research": "⌕",
    "Financial Analysis": "▤",
    "Company Comparison": "⇄",
    "Risk Analysis": "◉",
    "AI Financial Assistant": "✧",
}

    page = st.radio(
    "NAVIGATION",
    [
        "Dashboard",
        "Company Research",
        "Financial Analysis",
        "Company Comparison",
        "Risk Analysis",
        "AI Financial Assistant",
    ],
    format_func=lambda item: f"{page_icons[item]}     {item}",
    label_visibility="collapsed",
)

    st.divider()
    st.markdown("**DATA & AI SERVICES**")
    st.caption("● SEC EDGAR · Company Facts and filings")
    st.caption("● ChromaDB · Company-specific retrieval")
    st.caption(
        "● LLM connected" if LLM_API_KEY else "○ LLM key not configured"
    )
    st.caption("The SEC ticker directory covers ticker-mapped filers, not every SEC entity.")

# 11. GET ACTIVE COMPANY

active_company, active_financial_df = current_company_data()


def require_active_company() -> bool:
    if active_company is None:
        st.markdown(
            """
            <div class="hero-panel">
                <div class="eyebrow">GET STARTED</div>
                <div class="hero-heading">Bring a company into your workspace</div>
                <div class="hero-copy">
                    Search by company name or ticker in the left sidebar. FinSight AI will
                    reuse saved Company Facts, SEC filing files and ChromaDB embeddings.
                    Missing resources are retrieved and indexed on demand.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.info("Start by searching for a company in the sidebar.")
        return False
    return True

# 12. DASHBOARD

if page == "Dashboard":
    page_header(
        "Financial Intelligence Dashboard",
        "A clear view of company performance, financial position and SEC filing intelligence.",
        "WORKSPACE OVERVIEW",
    )

    if require_active_company():
        company = active_company
        data = active_financial_df.sort_values("Fiscal Year").copy()

        st.markdown(
            f"""
            <div class="hero-panel">
                <div class="eyebrow">ACTIVE COMPANY · {company['Ticker']}</div>
                <div class="hero-heading">{company['Company_Name']}</div>
                <div class="hero-copy">
                    Explore annual financial metrics and ask questions grounded in the
                    company's SEC disclosures. Data is loaded from local caches or SEC EDGAR.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        if data.empty:
            st.warning("Company filing data is ready, but no supported annual USD metrics were found.")
        else:
            latest = data.iloc[-1]
            fiscal_year = int(latest["Fiscal Year"])
            st.caption(f"Latest available structured fiscal year: {fiscal_year}")

            available_metric_columns = [
                column for column in FINANCIAL_METRIC_COLUMNS.values()
                if column in data.columns and data[column].notna().any()
            ]
            preferred_columns = [
                "Revenue_Billion", "Net_Income_Billion",
                "Gross_Profit_Billion", "Operating_Income_Billion",
                "Total_Assets_Billion", "Total_Liabilities_Billion",
                "Cash_Billion",
            ]
            card_columns = [
                column for column in preferred_columns
                if column in available_metric_columns and column.endswith("_Billion")
            ]
            card_columns += [
                column for column in available_metric_columns
                if column.endswith("_Billion") and column not in card_columns
            ]
            card_columns = card_columns[:4]

            if card_columns:
                cols = st.columns(len(card_columns))
                for column, metric_column in zip(cols, card_columns):
                    metric_name = next(
                        (name for name, mapped_column in FINANCIAL_METRIC_COLUMNS.items()
                         if mapped_column == metric_column),
                        metric_column.replace("_Billion", "").replace("_", " "),
                    )
                    with column:
                        metric_card(
                            metric_name,
                            format_billions(latest[metric_column]),
                            f"FY {fiscal_year} · SEC reported",
                        )

            section_header(
                "Financial performance",
                "Choose any supported metric available in the selected company's SEC Company Facts.",
            )
            trend_metric_columns = [
                column for column in available_metric_columns
                if column.endswith("_Billion")
            ]
            default_trends = [
                column for column in ["Revenue_Billion", "Net_Income_Billion"]
                if column in trend_metric_columns
            ]
            selected_trends = st.multiselect(
                "Metrics to display",
                options=trend_metric_columns,
                default=default_trends,
                format_func=lambda column: next(
                    (name for name, mapped_column in FINANCIAL_METRIC_COLUMNS.items()
                     if mapped_column == column),
                    column.replace("_Billion", "").replace("_", " "),
                ),
                key="dashboard_trend_metrics",
            )
            if selected_trends:
                trend_data = data.melt(
                    id_vars=["Fiscal Year"],
                    value_vars=selected_trends,
                    var_name="Metric",
                    value_name="USD (Billions)",
                ).dropna(subset=["USD (Billions)"])
                trend_data["Metric"] = trend_data["Metric"].map(
                    lambda column: next(
                        (name for name, mapped_column in FINANCIAL_METRIC_COLUMNS.items()
                         if mapped_column == column),
                        column.replace("_Billion", "").replace("_", " "),
                    )
                )
                fig = px.line(
                    trend_data,
                    x="Fiscal Year",
                    y="USD (Billions)",
                    color="Metric",
                    markers=True,
                    title=f"{company['Ticker']} · Annual financial metrics",
                )
                st.plotly_chart(style_chart(fig), use_container_width=True)
            else:
                st.info("Select one or more available metrics to view their annual trends.")

            col1, col2 = st.columns(2)
            with col1:
                section_header("Profitability")
                metric_card(
                    "Net profit margin",
                    format_percent(latest["Net_Profit_Margin_%"]),
                    f"FY {fiscal_year} · Net income ÷ revenue",
                )
            with col2:
                section_header("Balance sheet")
                metric_card(
                    "Cash and cash equivalents",
                    format_billions(latest["Cash_Billion"]),
                    f"FY {fiscal_year} · Year-end value",
                )

            section_header("Recent annual financial records")
            show_financial_table(data.sort_values("Fiscal Year", ascending=False))

# 13. COMPANY RESEARCH

elif page == "Company Research":
    page_header(
        "Company Research",
        "Explore company identity, annual filings and structured SEC financial records.",
        "COMPANY INTELLIGENCE",
    )

    if require_active_company():
        company = active_company
        data = active_financial_df.sort_values(
            "Fiscal Year",
            ascending=False
        )

        # Get filing status through FastAPI
        try:
            filing_response = requests.get(
                f"{BACKEND_URL}/companies/{company['Ticker']}/filing-status",
                timeout=30,
            )
            filing_response.raise_for_status()

            filing_info = filing_response.json()
            chunk_count = filing_info["chunk_count"]

            collection_status = (
                "ChromaDB filing chunks are available"
                if filing_info["indexed"]
                else "No indexed filing chunks found"
            )

        except requests.RequestException as error:
            chunk_count = 0
            collection_status = (
                f"Could not retrieve filing status from backend: {error}"
            )

        col1, col2, col3 = st.columns(3)

        with col1:
            metric_card(
                "Company",
                company["Company_Name"],
                f"Ticker: {company['Ticker']}"
            )

        with col2:
            metric_card(
                "SEC CIK",
                company["CIK"],
                "Central Index Key"
            )

        with col3:
            metric_card(
                "Indexed filing chunks",
                f"{chunk_count:,}",
                "Company-specific ChromaDB"
            )

        section_header("Annual financial information")

        if data.empty:
            st.info(
                "SEC Company Facts did not provide supported annual USD metrics for this filer."
            )
        else:
            show_financial_table(data)

            research_metrics = [
                column for column in FINANCIAL_METRIC_COLUMNS.values()
                if column in data.columns and data[column].notna().any()
            ]

            if research_metrics:
                chart_metric = st.selectbox(
                    "Choose a metric to explore",
                    research_metrics,
                    format_func=lambda column: next(
                        (
                            name
                            for name, mapped_column
                            in FINANCIAL_METRIC_COLUMNS.items()
                            if mapped_column == column
                        ),
                        column.replace("_Billion", "").replace("_", " "),
                    ),
                )

                valid_data = data.dropna(
                    subset=[chart_metric]
                ).sort_values("Fiscal Year")

                if not valid_data.empty:
                    metric_label = next(
                        (
                            name
                            for name, mapped_column
                            in FINANCIAL_METRIC_COLUMNS.items()
                            if mapped_column == chart_metric
                        ),
                        chart_metric.replace("_Billion", "").replace("_", " "),
                    )

                    if chart_metric.endswith("_%"):
                        metric_unit = "Percentage (%)"
                    elif chart_metric.endswith("_USD_Per_Share"):
                        metric_unit = "USD per share"
                    elif chart_metric in {
                        "Current_Ratio",
                        "Quick_Ratio",
                        "Debt_to_Equity_Ratio",
                    }:
                        metric_unit = "Ratio"
                    else:
                        metric_unit = "USD billions"

                    fig = px.bar(
                        valid_data,
                        x="Fiscal Year",
                        y=chart_metric,
                        title=f"{metric_label} · {metric_unit}",
                        color_discrete_sequence=["#C32148"],
                    )

                    st.plotly_chart(
                        style_chart(fig, 340),
                        use_container_width=True
                    )

            else:
                st.info(
                    "No supported annual financial metrics are available to chart."
                )

        section_header("SEC filing data status")

        st.markdown(
            f'<div class="info-strip">{collection_status}. FinSight AI reuses indexed data for later questions.</div>',
            unsafe_allow_html=True,
        )

        if st.button(
            "Refresh this company's SEC data",
            help="Downloads the latest company facts and annual filing, then rebuilds this company's index."
        ):
            try:
                with st.spinner(
                    "Refreshing company facts and annual SEC filing..."
                ):
                    refresh_response = requests.post(
                        f"{BACKEND_URL}/companies/prepare",
                        json={
                            "ticker": company["Ticker"],
                            "force_refresh": True,
                        },
                        timeout=300,
                    )

                    refresh_response.raise_for_status()

                    refresh_data = refresh_response.json()

                    # Rebuild the existing Streamlit session structure.
                    refreshed = {
                        "company": refresh_data["company"],
                        "raw_financial_df": pd.DataFrame(
                            refresh_data.get("raw_financial_data", [])
                        ),
                        "financial_df": pd.DataFrame(
                            refresh_data.get("financial_data", [])
                        ),
                        "filing_name": refresh_data.get("filing_name", ""),
                        "chunk_count": refresh_data.get("chunk_count", 0),
                        "status_messages": refresh_data.get(
                            "status_messages", []
                        ),
                    }

                st.session_state.loaded_companies[
                    company["Ticker"]
                ] = refreshed

                st.session_state.risk_reports.pop(
                    company["Ticker"],
                    None
                )

                st.success(
                    "Company data refreshed successfully."
                )

                st.rerun()

            except Exception as error:
                st.error(f"Refresh failed: {error}")


# 14. FINANCIAL ANALYSIS

elif page == "Financial Analysis":
    page_header(
        "Financial Analysis",
        "Inspect reported financial metrics and calculated indicators across fiscal years.",
        "PERFORMANCE & RATIOS",
    )

    if require_active_company():
        data = active_financial_df.sort_values("Fiscal Year").copy()
        if data.empty:
            st.warning("No structured annual financial metrics are available for this company.")
        else:
            metric_map = {
                metric: column
                for metric, column in FINANCIAL_METRIC_COLUMNS.items()
                if column in data.columns and data[column].notna().any()
            }
            metric_map.update({
                "Net profit margin": "Net_Profit_Margin_%",
                "Liabilities-to-assets ratio": "Liabilities_to_Assets_Ratio_%",
                "Cash-to-liabilities ratio": "Cash_to_Liabilities_Ratio_%",
            })
            metric_map = {
                label: column for label, column in metric_map.items()
                if column in data.columns and data[column].notna().any()
            }

            if metric_map:
                selected_metric_label = st.selectbox(
                    "Financial metric",
                    list(metric_map),
                )
                selected_column = metric_map[selected_metric_label]
                chart_data = data.dropna(subset=[selected_column])

                if chart_data.empty:
                    st.info(
                        f"{selected_metric_label} is not available in the retrieved SEC data."
                    )
                else:
                    if selected_column.endswith("_%"):
                        unit = "Percentage (%)"
                    elif selected_column.endswith("_USD_Per_Share"):
                        unit = "USD per share"
                    elif selected_column in {
                        "Current_Ratio",
                        "Quick_Ratio",
                        "Debt_to_Equity_Ratio",
                    }:
                        unit = "Ratio"
                    else:
                        unit = "USD (Billions)"
                    fig = px.line(
                        chart_data,
                        x="Fiscal Year",
                        y=selected_column,
                        markers=True,
                        title=f"{selected_metric_label} · {unit}",
                        color_discrete_sequence=["#C32148"],
                    )
                    st.plotly_chart(style_chart(fig), use_container_width=True)
            else:
                st.info(
                    "No supported financial metrics with available values were returned by the backend."
                )

            section_header("Financial ratio interpretation")
            st.markdown(
                """
                - **Net profit margin:** net income divided by revenue. It shows how much net income is reported for each 100 units of revenue.
                - **Liabilities-to-assets ratio:** total liabilities divided by total assets. It describes the proportion of reported assets financed by liabilities; it is not a direct measure of interest-bearing debt.
                - **Cash-to-liabilities ratio:** cash and cash equivalents divided by total liabilities. It compares cash with total liabilities and should not be used alone as proof of short-term liquidity.
                """
            )
            section_header("Financial data table")
            show_financial_table(data.sort_values("Fiscal Year", ascending=False))

# 15. DYNAMIC COMPANY COMPARISON

elif page == "Company Comparison":
    page_header(
        "Company Comparison",
        "Compare any two ticker-mapped SEC companies. Companies are loaded only when selected.",
        "MULTI-COMPANY ANALYSIS",
    )

    st.markdown(
        '<div class="info-strip">Search any company name or ticker. If its data is already saved, FinSight AI reuses it; otherwise, it retrieves and indexes the missing SEC data.</div>',
        unsafe_allow_html=True,
    )

    left, right = st.columns(2)
    with left:
        company_one = select_company_from_query(
            "First company · name or ticker",
            "compare_query_one",
            "compare_select_one",
        )
    with right:
        company_two = select_company_from_query(
            "Second company · name or ticker",
            "compare_query_two",
            "compare_select_two",
        )

    if st.button("Load companies and compare", use_container_width=True, type="primary"):
        if not company_one or not company_two:
            st.warning("Search for and select both companies before comparing.")
        elif company_one["Ticker"] == company_two["Ticker"]:
            st.warning("Choose two different companies to compare.")
        else:
            try:
                prepared: dict[str, dict[str, Any]] = {}
                progress = st.progress(0, text="Preparing first company...")
                for index, selected_company in enumerate([company_one, company_two], start=1):
                    result = ensure_company_ready(selected_company)
                    prepared[selected_company["Ticker"]] = result
                    st.session_state.loaded_companies[selected_company["Ticker"]] = result
                    progress.progress(index / 2, text=f"Prepared {selected_company['Ticker']}")
                progress.empty()
                st.session_state.comparison_tickers = [
                    company_one["Ticker"],
                    company_two["Ticker"],
                ]
                st.session_state.pop("comparison_summary", None)
                st.session_state.pop("comparison_metric", None)
                st.success("Both companies are ready for comparison.")
                st.rerun()
            except Exception as error:
                st.error(f"Company comparison could not be prepared: {error}")

    comparison_tickers = st.session_state.get("comparison_tickers", [])
    if len(comparison_tickers) == 2 and all(
        ticker in st.session_state.loaded_companies for ticker in comparison_tickers
    ):
        comparison_frames = [
            st.session_state.loaded_companies[ticker]["financial_df"]
            for ticker in comparison_tickers
        ]
        combined = pd.concat(comparison_frames, ignore_index=True)

        if combined.empty:
            st.warning("Neither selected company has supported annual USD financial metrics.")
        else:
            latest_years = combined.groupby("Ticker")["Fiscal Year"].max().rename("Latest_Fiscal_Year")
            latest = combined.merge(latest_years, left_on="Ticker", right_index=True)
            latest = latest[latest["Fiscal Year"] == latest["Latest_Fiscal_Year"]].copy()

            compare_metrics = [
                column for column in FINANCIAL_METRIC_COLUMNS.values()
                if column in latest.columns and latest[column].notna().any()
            ]
            compare_metrics += [
                column for column in [
                    "Net_Profit_Margin_%", "Liabilities_to_Assets_Ratio_%",
                    "Cash_to_Liabilities_Ratio_%",
                ]
                if column in latest.columns and latest[column].notna().any()
            ]
            section_header(
                "Latest available annual metrics",
                "Each company uses its own latest fiscal year.",
            )
            display_columns = ["Company_Name", "Ticker", "Fiscal Year"] + compare_metrics
            show_financial_table(latest[display_columns])

            if compare_metrics:
                metric_choice = st.selectbox(
                    "Metric to compare",
                    compare_metrics,
                    format_func=lambda value: next(
                        (
                            name
                            for name, column in FINANCIAL_METRIC_COLUMNS.items()
                            if column == value
                        ),
                        value.replace("_Billion", "").replace("_", " ").replace(" %", " (%)"),
                    ),
                    key="comparison_metric",
                )
                plot_data = latest.dropna(subset=[metric_choice])
                if metric_choice.endswith("_%"):
                    metric_unit = "Percentage (%)"
                elif metric_choice.endswith("_USD_Per_Share"):
                    metric_unit = "USD per share"
                elif metric_choice in {
                    "Current_Ratio",
                    "Quick_Ratio",
                    "Debt_to_Equity_Ratio",
                }:
                    metric_unit = "Ratio"
                else:
                    metric_unit = "USD billions"

                if not plot_data.empty:
                    fig = px.bar(
                        plot_data,
                        x="Ticker",
                        y=metric_choice,
                        color="Ticker",
                        hover_data=["Company_Name", "Fiscal Year"],
                        title=f"{metric_choice.replace('_', ' ')} comparison · {metric_unit}",
                        color_discrete_sequence=["#C32148", "#E6A1B1"],
                    )
                    st.plotly_chart(style_chart(fig, 350), use_container_width=True)

                if st.button("Generate AI comparison summary", use_container_width=True):
                    try:
                        with st.spinner("Writing a comparison from the available SEC figures..."):
                            summary = generate_comparison_summary(
                                latest[display_columns],
                                latest["Company_Name"].tolist(),
                            )
                        st.session_state.comparison_summary = summary
                    except Exception as error:
                        st.error(f"AI comparison could not be generated: {error}")

                if st.session_state.get("comparison_summary"):
                    section_header("AI comparison insights")
                    st.markdown(st.session_state.comparison_summary)
            else:
                st.info(
                    "No supported financial metrics with available values were returned "
                    "for these companies, so a metric comparison cannot be plotted."
                )

# 16. RISK ANALYSIS

elif page == "Risk Analysis":
    page_header(
        "Financial Risk Analysis",
        "Review risk disclosures retrieved from the selected company's own SEC annual filing.",
        "RISK INTELLIGENCE",
    )

    if require_active_company():
        company = active_company
        ticker = company["Ticker"]
        data = active_financial_df

        if not data.empty:
            latest = data.sort_values("Fiscal Year").iloc[-1]
            cols = st.columns(3)
            with cols[0]:
                metric_card("Net profit margin", format_percent(latest["Net_Profit_Margin_%"]), f"FY {int(latest['Fiscal Year'])}")
            with cols[1]:
                metric_card("Liabilities / assets", format_percent(latest["Liabilities_to_Assets_Ratio_%"]), "Calculated from reported values") 
            with cols[2]:
                metric_card("Cash / liabilities", format_percent(latest["Cash_to_Liabilities_Ratio_%"]), "Calculated from reported values")

        st.markdown(
            '<div class="info-strip">Risk observations are generated from passages retrieved from this company\'s SEC filing. They are disclosures and analysis, not a guarantee of future outcomes.</div>',
            unsafe_allow_html=True,
        )

        
        if st.button("Generate SEC filing-based risk analysis", use_container_width=True, type="primary"):
            try:
                with st.spinner(f"Retrieving {ticker} filing evidence and preparing the risk analysis..."):

                    response = requests.post(
                        f"{BACKEND_URL}/risk/analyze",
                        json={
                            "ticker": ticker
                        },
                        timeout=300
                    )

                    response.raise_for_status()

                    result = response.json()

                st.session_state.risk_reports[ticker] = {
                    "report": result["report"],
                    "sources": result["sources"],
                }

            except Exception as error:
                st.error(f"Risk analysis could not be generated: {error}")


        saved_report = st.session_state.risk_reports.get(ticker)
        if saved_report:
            section_header("Company risk analysis")
            st.markdown(saved_report["report"])

# 17. AI FINANCIAL ASSISTANT

elif page == "AI Financial Assistant":
    page_header(
        "AI Financial Assistant",
        "Ask natural-language questions about any SEC-listed company and its reported financial metrics.",
        "COMPANY-AWARE FINANCIAL RAG",
    )

    if require_active_company():
        default_company = active_company
        st.markdown(
            f'<div class="info-strip">Current workspace company: <b>{default_company["Company_Name"]} ({default_company["Ticker"]})</b>. '
            "You can ask about this company or mention another company by name or ticker in your question. "
            "FinSight AI will load that company's SEC data when needed.</div>",
            unsafe_allow_html=True,
        )

        if not LLM_API_KEY:
            st.warning(
                "The SEC data and filing index can be prepared without an LLM key, "
                "but chatbot answers require GROQ_API_KEY or OPENROUTER_API_KEY in .env."
            )

        # Keep the conversation separate for each company.
        chat_ticker = default_company["Ticker"]
        chat_company_data = st.session_state.loaded_companies[chat_ticker]

        chat_company = chat_company_data["company"]
        chat_history = st.session_state.chat_histories.setdefault(chat_ticker, [])

        st.caption(f"Chat context: {chat_company['Company_Name']} ({chat_ticker})")

        for message in chat_history:
            with st.chat_message(message["role"]):
                formatted_content = re.sub(
                    r"<br\s*/?>",
                    " · ",
                    message["content"],
                    flags=re.IGNORECASE,
                )
                st.markdown(formatted_content)

               # Send chatbot questions to FastAPI backend
        prompt = st.chat_input(
            "Ask about revenue, profit, assets, debt, cash flow, risks, or compare companies..."
        )

        if prompt:
            try:
                # The backend /ask endpoint accepts only a question and detects
                # companies from the question text. Add the active company when
                # the user has not explicitly mentioned an SEC company or ticker.
                chatbot_aliases = (
                    "nvidia", "nvda", "apple", "aapl", "microsoft", "msft",
                    "amazon", "amzn", "google", "alphabet", "googl", "meta",
                    "tesla", "tsla", "pathward",
                )
                normalized_prompt = prompt.lower()
                mentions_backend_company = any(
                    re.search(rf"\b{re.escape(alias)}\b", normalized_prompt)
                    for alias in chatbot_aliases
                )
                mentions_sec_company = bool(
                    companies_mentioned_in_question(prompt)
                )
                backend_question = prompt
                if not mentions_backend_company and not mentions_sec_company:
                    backend_question = (
                        f"{prompt} for {chat_company['Company_Name']}"
                    )

                with st.spinner("FinSight AI is analyzing SEC filing information..."):

                    response = requests.post(
                        f"{BACKEND_URL}/ask",
                        json={"question": backend_question,"history": chat_history[-8:],},
                        timeout=120,
                    )

                    response.raise_for_status()

                    result = response.json()

                answer = result.get(
                    "answer",
                    "No answer was returned by the backend."
                )

                if result.get("status") == "success":

                    # Save the question and answer in chat history
                    chat_history.append({
                        "role": "user",
                        "content": prompt
                    })

                    chat_history.append({
                        "role": "assistant",
                        "content": answer
                    })

                    st.rerun()

                else:
                    st.error(answer)

            except requests.exceptions.ConnectionError:
                st.error(
                    "Cannot connect to FinSight AI Backend. "
                    "Please make sure the FastAPI server is running."
                )

            except requests.exceptions.Timeout:
                st.error(
                    "The backend request timed out. Please try again."
                )

            except requests.exceptions.RequestException as error:
                st.error(f"Backend API error: {error}")

            except Exception as error:
                st.error(f"The question could not be answered: {error}")

        if chat_history and st.button("Clear this company's conversation"):
            st.session_state.chat_histories[chat_ticker] = []
            st.rerun()

        st.caption(
            "Try: latest revenue · net income in 2024 · cash and cash equivalents · total debt · "
            "operating cash flow · all financial metrics · explain major business risks · "
            "compare Apple and Microsoft on the Company Comparison page"
        )

# 18. FOOTER

st.markdown(
    """
    <div class="footer">
        FINSIGHT AI · FINANCIAL INTELLIGENCE & RISK ANALYSIS PLATFORM<br>
        Financial information sourced from SEC EDGAR. AI-generated explanations should be checked against the cited filings.
    </div>
    """,
    unsafe_allow_html=True,
)


