
import re

# Company name and ticker mapping
COMPANY_MAPPING = {
    "nvidia": "NVDA",
    "nvda": "NVDA",
    "apple": "AAPL",
    "aapl": "AAPL",
    "microsoft": "MSFT",
    "msft": "MSFT",
    "amazon": "AMZN",
    "amzn": "AMZN",
    "google": "GOOGL",
    "alphabet": "GOOGL",
    "googl": "GOOGL",
    "meta": "META",
    "tesla": "TSLA",
    "tsla": "TSLA",
    "pathward": "CASH"
}


def detect_companies(user_question: str):

    question = user_question.lower()

    detected_companies = []

    for company_name, ticker in COMPANY_MAPPING.items():

        pattern = r"\b" + re.escape(company_name) + r"\b"

        if re.search(pattern, question):

            if ticker not in detected_companies:
                detected_companies.append(ticker)

    return detected_companies
