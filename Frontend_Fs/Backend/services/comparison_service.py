
import re
import json

from services.rag_service import (
    retrieve_documents,
    get_llm_client,
)

from services.financial_service import (
    load_company_financial_data,
    build_financial_context,
)

from config import LLM_MODEL


# -----------------------------------------
# 1. BUILD DEFAULT COMPARISON CONTEXT
# -----------------------------------------

def build_default_comparison_context(
    financial_df,
    question: str,
) -> str:
    """
    Select the latest available financial metrics
    when the user does not specify particular metrics.

    If fiscal years are specified, select those years.
    """

    if financial_df.empty:
        return "No structured financial information is available."

    data = financial_df.copy()

    requested_years = [
        int(year)
        for year in re.findall(r"\b20\d{2}\b", question)
    ]

    if requested_years:
        data = data[
            data["Fiscal Year"].isin(requested_years)
        ]
    else:
        latest_year = data["Fiscal Year"].max()

        data = data[
            data["Fiscal Year"] == latest_year
        ]

    if data.empty:
        return (
            "No structured financial records were found "
            "for the requested fiscal years."
        )

    preferred_columns = [
        "Company_Name",
        "Ticker",
        "Fiscal Year",
        "Revenue_Billion",
        "Net_Income_Billion",
        "Gross_Profit_Billion",
        "Operating_Income_Billion",
        "Total_Assets_Billion",
        "Total_Liabilities_Billion",
        "Cash_Billion",
        "Net_Profit_Margin_%",
        "Liabilities_to_Assets_Ratio_%",
        "Cash_to_Liabilities_Ratio_%",
    ]

    available_columns = [
        column
        for column in preferred_columns
        if column in data.columns
    ]

    return data[available_columns].to_string(index=False)


# -----------------------------------------
# 2. GENERATE COMPANY COMPARISON ANSWER
# -----------------------------------------

def get_comparison_answer(
    question: str,
    tickers: list[str],
):
    """
    Compare multiple companies using:

    1. Structured SEC Company Facts.
    2. Existing ChromaDB SEC filing retrieval.
    3. Groq or OpenRouter LLM.
    """

    company_contexts = []

    structured_sources = []

    filing_sources = []

    available_company_count = 0

    # -------------------------------------
    # PROCESS EACH COMPANY
    # -------------------------------------

    for ticker in tickers:

        ticker = ticker.upper().strip()

        financial_context = (
            "Structured financial information is unavailable."
        )

        structured_available = False

        retrieved_context = ""

        # ---------------------------------
        # A. LOAD STRUCTURED FINANCIAL DATA
        # ---------------------------------

        try:

            financial_result = load_company_financial_data(
                ticker=ticker
            )

            financial_df = financial_result["financial_df"]

            financial_context, question_type = build_financial_context(
                financial_df=financial_df,
                question=question,
            )

            unavailable_messages = (
                "No structured annual financial metrics are available.",
                "No matching annual structured records were found for:",
                "No catalogued structured metric was identified.",
            )

            if (
                not financial_df.empty
                and financial_context.startswith(
                    "No catalogued structured metric was identified."
                )
            ):

                financial_context = build_default_comparison_context(
                    financial_df,
                    question,
                )

            structured_available = (
                not financial_df.empty
                and not any(
                    financial_context.startswith(message)
                    for message in unavailable_messages[:2]
                )
                and not financial_context.startswith(
                    "No structured financial records were found"
                )
            )

            if structured_available:

                structured_sources.append(ticker)

        except Exception as error:

            print(
                f"Structured financial data unavailable "
                f"for {ticker}: {error}"
            )

        # ---------------------------------
        # B. RETRIEVE SEC FILING INFORMATION
        # ---------------------------------

        try:

            retrieved_context, sources = retrieve_documents(
                question=question,
                ticker=ticker,
            )

            for source in sources:

                source_entry = (
                    ticker,
                    source,
                )

                if source_entry not in filing_sources:

                    filing_sources.append(source_entry)

        except Exception as error:

            print(
                f"SEC filing retrieval failed "
                f"for {ticker}: {error}"
            )

        # ---------------------------------
        # C. PREPARE COMPANY CONTEXT
        # ---------------------------------

        if structured_available or retrieved_context:

            available_company_count += 1

        else:

            financial_context = (
                "No structured financial information was found."
            )

            retrieved_context = (
                "No relevant SEC filing information was found."
            )

        company_contexts.append(
            f"""
COMPANY: {ticker}

STRUCTURED SEC FINANCIAL INFORMATION:

{financial_context}


SEC FILING INFORMATION:

{retrieved_context if retrieved_context else "No relevant filing passages were retrieved."}
"""
        )

    # -------------------------------------
    # CHECK DATA AVAILABILITY
    # -------------------------------------

    if available_company_count == 0:

        raise ValueError(
            "No structured financial data or SEC filing "
            "information was found for the selected companies."
        )

    combined_context = "\n\n".join(
        company_contexts
    )

    # -------------------------------------
    # CREATE LLM CLIENT
    # -------------------------------------

    llm_client = get_llm_client()

    # -------------------------------------
    # SYSTEM PROMPT
    # -------------------------------------

    system_prompt = """
You are FinSight AI, a professional financial research assistant.

Compare multiple companies using the supplied structured
SEC financial data and SEC filing information.

GENERAL INSTRUCTIONS:

1. Compare only the companies provided.
2. Never invent financial figures.
3. Use exact reported figures and fiscal years.
4. Preserve units such as USD millions and USD billions.
5. Do not confuse revenue, net income and gross profit.
6. Clearly mention unavailable information.
7. Do not assume different fiscal year periods are identical.
8. Answer in simple professional English.
9. Use Markdown tables whenever useful.

STRUCTURED FINANCIAL DATA:

1. Use structured SEC financial information as the primary
   source for numerical financial comparisons.
2. Values ending in _Billion represent USD billions.
3. Values ending in _% represent percentages.
4. Do not substitute one company's metric for another.
5. Clearly identify each company's ticker and fiscal year.
6. Do not invent missing financial values.

SEC FILING INFORMATION:

1. Use filing passages for explanations and supporting evidence.
2. Do not use segment figures as consolidated company figures.
3. Do not make unsupported claims about company performance.

COMPARISON FORMAT:

1. Identify each company.
2. Present a comparison table when appropriate.
3. Mention the fiscal year for every company's figures.
4. Explain important differences using the supplied data.
5. Finish with a short conclusion.

Use only the information supplied in the context.
"""

    # -------------------------------------
    # PREPARE USER MESSAGE
    # -------------------------------------

    user_message = f"""
COMPANY FINANCIAL INFORMATION:

{combined_context}


USER QUESTION:

{question}


Compare the companies using the supplied information.
Clearly identify each company's figures, fiscal years and units.
"""

    messages = [
        {
            "role": "system",
            "content": system_prompt,
        },
        {
            "role": "user",
            "content": user_message,
        },
    ]

    # -------------------------------------
    # GENERATE COMPARISON
    # -------------------------------------

    try:

        response = llm_client.chat.completions.create(
            model=LLM_MODEL,
            messages=messages,
            temperature=0.1,
            max_tokens=900,
        )

    except Exception as error:

        if getattr(error, "status_code", None) == 429:

            raise RuntimeError(
                "LLM provider rate limit reached. "
                "Please try again later."
            ) from error

        raise

    answer = (
        response.choices[0].message.content
        or "No comparison answer was returned."
    )

    # -------------------------------------
    # ADD STRUCTURED FINANCIAL SOURCES
    # -------------------------------------

    if structured_sources:

        answer += (
            "\n\n**Structured Financial Data Sources:**\n"
        )

        answer += "\n".join(
            f"- SEC EDGAR Company Facts ({ticker})"
            for ticker in structured_sources
        )

    # -------------------------------------
    # ADD SEC FILING SOURCES
    # -------------------------------------

    if filing_sources:

        answer += (
            "\n\n**SEC Filing Sources (Retrieved from ChromaDB):**\n"
        )

        answer += "\n".join(
            f"- {ticker}: {source}"
            for ticker, source in filing_sources
        )

    return answer


# -----------------------------------------
# 3. GENERATE COMPARISON TABLE SUMMARY
# -----------------------------------------

def generate_comparison_table_summary(
    comparison_data: list[dict],
    company_names: list[str],
) -> str:
    """
    Generate an AI summary using only the
    financial figures supplied by the comparison table.
    """

    if not comparison_data:
        raise ValueError(
            "No comparison financial data was provided."
        )

    llm_client = get_llm_client()

    
    prompt = """
You are FinSight AI, a professional financial research assistant.

Your task is to compare the companies using ONLY the financial
figures supplied in the comparison table.

STRICT FINANCIAL ANALYSIS RULES:

1. DATA ACCURACY
- Never invent financial figures.
- Never assume missing values are zero.
- If a metric is missing, write "Not available".
- Use the fiscal year and units supplied in the data.
- Do not mix figures from different fiscal years without clearly
  identifying the difference.

2. REVENUE AND PROFITABILITY
- Compare revenue, gross profit, operating income and net income.
- Explain profit margin differences using the supplied figures.
- Higher revenue does not automatically mean higher profitability.

3. COST STRUCTURE
- Compare cost of revenue, operating expenses and R&D expenses.
- Do not assume that higher spending means inefficiency.
- Do not invent reasons for differences in expenses.
- Do not claim that expense differences are caused by product mix,
  business strategy or operating structure unless the supplied data
  explicitly supports that explanation.
- When comparing expense amounts, consider each company's revenue
  base and supplied expense ratios, if available.

4. BALANCE SHEET
- Compare assets, liabilities, debt, cash and equity.
- Distinguish total liabilities from interest-bearing debt.
- IMPORTANT: Total liabilities divided by total assets
  must NEVER be called a debt-to-asset ratio.
- Always call this the liabilities-to-assets ratio.
- Do not describe total liabilities as total debt.
- Only compare interest-bearing debt when the actual
  debt figures are available.
- If the supplied table contains a mislabeled ratio,
  correct its label in your output.
- Higher assets alone do not prove better financial health.
- Do not describe a company as financially stronger based
  on only one metric.
- LIQUIDITY ANALYSIS:
  - Compare the current ratio and quick ratio only when those
    ratios are supplied in the comparison data.
  - If either ratio is unavailable, write "Not available".
  - Do not conclude that a company has stronger short-term liquidity
    based only on its cash balance or cash-to-liabilities ratio.
  - Consider current assets and current liabilities separately
    when those figures are supplied.

5. CASH FLOW
- Compare operating, investing and financing cash flows.
- Compare capital expenditure when available.
- For negative financing cash flow, report only the
  negative amount.
- Never suggest debt repayment, share buybacks or dividends
  as its cause unless the supplied data explicitly confirms it.
- Do not speculate about cash flow movements.
- Higher capital expenditure does not automatically mean
  better investment performance.
- Do not invent reasons for cash flow movements.

6. SHAREHOLDER RETURNS
- Compare dividends only when supplied.
- Never assume missing dividend information means zero.

7. COMPARISON LANGUAGE
- Clearly distinguish facts from interpretations.
- Support every conclusion with supplied figures.
- When stating a difference, use the supplied figures and ensure
  the arithmetic and units are consistent.
- Do not make causal claims from financial amounts alone.
- Avoid unsupported explanations, predictions and assumptions.
- Use simple, professional and objective English.
- Do not declare an overall winner without considering
  the different financial metrics.

OUTPUT FORMAT:

1. Fiscal Year & Units
2. Revenue & Profitability
3. Cost Structure
4. Balance-Sheet Strength
5. Cash Flow & Capital Allocation
6. Shareholder Returns
7. Final Conclusion

Use concise tables and key points where appropriate.
Finish with a balanced conclusion highlighting the main
strengths and differences of both companies.

Use ONLY the supplied comparison data.
    """


    user_message = f"""
Companies: {', '.join(company_names)}

Latest available annual financial data:

{json.dumps(comparison_data, indent=2, default=str)}
    """

    try:

        response = llm_client.chat.completions.create(
            model=LLM_MODEL,
            messages=[
                {"role": "system", "content": prompt},
                {"role": "user", "content": user_message},
            ],
            temperature=0.2,
            max_tokens=4000,
        )

    except Exception as error:

        if getattr(error, "status_code", None) == 429:

            raise RuntimeError(
                "LLM provider rate limit reached. "
                "Please try again later."
            ) from error

        raise

    return (
        response.choices[0].message.content
        or "No comparison summary was returned."
    )

