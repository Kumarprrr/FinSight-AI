
import os
import re
from pathlib import Path
from functools import lru_cache

import chromadb
from openai import OpenAI

from config import (
    LLM_API_KEY,
    LLM_BASE_URL,
    LLM_MODEL,
)

from services.financial_service import (
    load_company_financial_data,
    build_financial_context,
)


# -----------------------------------------
# 1. PROJECT PATHS
# -----------------------------------------

BASE_DIR = Path(__file__).resolve().parents[2]

VECTOR_DB_PATH = BASE_DIR / "data" / "processed" / "chroma_db"


# -----------------------------------------
# 2. LOAD CHROMADB
# -----------------------------------------

# Use a separate collection for Jina's 1024-dimensional vectors.
# Do not mix these vectors with the previous Gemini collection.

COLLECTION_NAME = "finsight_company_filings_jina_v5_small"


@lru_cache(maxsize=1)
def get_chroma_collection():

    client = chromadb.PersistentClient(
        path=str(VECTOR_DB_PATH)
    )

    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"}
    )

    return client, collection


# -----------------------------------------
# 3. JINA EMBEDDING API
# -----------------------------------------

EMBEDDING_MODEL = "jina-embeddings-v5-text-small"

EMBEDDING_DIMENSION = 1024

JINA_BASE_URL = "https://api.jina.ai/v1"


@lru_cache(maxsize=1)
def get_embedding_client():

    jina_api_key = os.getenv("JINA_API_KEY")

    if not jina_api_key:
        raise ValueError(
            "JINA_API_KEY is missing. "
            "Add it to your environment variables."
        )

    return OpenAI(
        api_key=jina_api_key,
        base_url=JINA_BASE_URL,
        timeout=90,
        max_retries=2,
    )


def generate_embeddings(
    texts,
    task_type="RETRIEVAL_DOCUMENT"
):

    if isinstance(texts, str):
        texts = [texts]

    if not texts:
        return []

    # Keep the existing function signature so company_service.py
    # can continue calling this function without changes.
    task_mapping = {
        "RETRIEVAL_DOCUMENT": "retrieval.passage",
        "RETRIEVAL_QUERY": "retrieval.query",
        "retrieval.passage": "retrieval.passage",
        "retrieval.query": "retrieval.query",
    }

    jina_task = task_mapping.get(task_type)

    if jina_task is None:
        raise ValueError(
            f"Unsupported Jina embedding task: {task_type}"
        )

    client = get_embedding_client()

    all_embeddings = []

    # Keep batches moderate for the Render Free memory limit.
    # company_service.py can pass larger batches later to reduce RPM usage.
    batch_size = 32

    for start in range(0, len(texts), batch_size):

        batch = texts[start:start + batch_size]

        response = client.embeddings.create(
            model=EMBEDDING_MODEL,
            input=batch,
            dimensions=EMBEDDING_DIMENSION,
            extra_body={"task": jina_task},
        )

        if not response.data:
            raise ValueError(
                "Jina returned empty embeddings."
            )

        # Sort by the API-provided input index to preserve the
        # exact relationship between each text and its vector.
        batch_data = sorted(
            response.data,
            key=lambda item: item.index,
        )

        batch_embeddings = [
            item.embedding
            for item in batch_data
        ]

        for embedding in batch_embeddings:
            if len(embedding) != EMBEDDING_DIMENSION:
                raise ValueError(
                    "Jina returned an unexpected embedding dimension. "
                    f"Expected {EMBEDDING_DIMENSION}, got {len(embedding)}."
                )

        all_embeddings.extend(batch_embeddings)

    if len(all_embeddings) != len(texts):
        raise ValueError(
            "Jina embedding count does not match input count."
        )

    return all_embeddings


# -----------------------------------------
# 4. CREATE LLM CLIENT
# -----------------------------------------

@lru_cache(maxsize=1)
def get_llm_client():

    if not LLM_API_KEY or not LLM_BASE_URL:
        raise ValueError(
            "Add GROQ_API_KEY or OPENROUTER_API_KEY to your .env file."
        )

    client = OpenAI(
        api_key=LLM_API_KEY,
        base_url=LLM_BASE_URL,
        timeout=90,
        max_retries=0
    )

    return client


# -----------------------------------------
# 5. RETRIEVE RELEVANT DOCUMENTS
# -----------------------------------------

def retrieve_documents(question: str, ticker: str):

    _, collection = get_chroma_collection()

    question_lower = question.lower()

    # -----------------------------------------
    # IDENTIFY QUESTION TYPE
    # -----------------------------------------

    total_revenue_question = (
        "revenue" in question_lower
        and any(
            term in question_lower
            for term in [
                "total",
                "overall",
                "annual",
                "fiscal year",
                "fy"
            ]
        )
    )

    total_assets_question = (
        "asset" in question_lower
        and any(
            term in question_lower
            for term in [
                "total",
                "overall",
                "fiscal year",
                "fy"
            ]
        )
    )

    # -----------------------------------------
    # CREATE JINA QUESTION EMBEDDING
    # -----------------------------------------

    question_embedding = generate_embeddings(
        [question],
        task_type="RETRIEVAL_QUERY"
    )[0]

    # Retrieve more chunks for total-assets questions.
    n_results = 50 if total_assets_question else 15

    results = collection.query(
        query_embeddings=[question_embedding],
        n_results=n_results,
        where={"Ticker": ticker.upper()},
        include=["documents", "metadatas", "distances"]
    )

    documents = (results.get("documents") or [[]])[0]
    metadata_rows = (results.get("metadatas") or [[]])[0]
    distances = (results.get("distances") or [[]])[0]

    retrieved_items = []

    for document, metadata, distance in zip(
        documents,
        metadata_rows,
        distances
    ):

        if not document:
            continue

        retrieved_items.append({
            "document": document,
            "metadata": metadata or {},
            "distance": distance
        })

    # -----------------------------------------
    # DIRECT RETRIEVAL FOR TOTAL ASSETS
    # -----------------------------------------

    if total_assets_question:

        existing_documents = {
            item["document"]
            for item in retrieved_items
        }

        asset_row_pattern = re.compile(
            r"\\btotal\\s+assets\\s*\\$",
            re.IGNORECASE
        )

        # Read filing chunks page by page instead of loading the whole
        # company's document set into memory at once.
        page_size = 100
        offset = 0

        while True:
            page = collection.get(
                where={"Ticker": ticker.upper()},
                include=["documents", "metadatas"],
                limit=page_size,
                offset=offset,
            )

            page_documents = page.get("documents") or []
            page_metadatas = page.get("metadatas") or []

            for document, metadata in zip(page_documents, page_metadatas):
                if not document:
                    continue

                if asset_row_pattern.search(document):
                    if document not in existing_documents:
                        retrieved_items.append({
                            "document": document,
                            "metadata": metadata or {},
                            "distance": 0.0
                        })
                        existing_documents.add(document)

            if len(page_documents) < page_size:
                break

            offset += len(page_documents)
            del page_documents, page_metadatas, page


    # -----------------------------------------
    # RANK FINANCIAL STATEMENT CHUNKS
    # -----------------------------------------

    def calculate_relevance(item):

        document = item["document"].lower()

        score = 0

        if total_assets_question:

            if "consolidated balance sheets" in document:
                score += 30

            if "consolidated balance sheet" in document:
                score += 30

            if re.search(
                r"\btotal\s+assets\s*\$",
                document,
                re.IGNORECASE
            ):
                score += 50

            elif "total assets" in document:
                score += 20

            if "balance sheet" in document:
                score += 10

            if "segment" in document and "total assets" in document:
                score -= 20

            if "consolidated statements of income" in document:
                score -= 15

            if "consolidated statements of operations" in document:
                score -= 15

        if not total_assets_question:

            if "consolidated statements of income" in document:
                score += 15

            if "consolidated statements of operations" in document:
                score += 15

            if "consolidated statement of income" in document:
                score += 15

            if "consolidated statement of operations" in document:
                score += 15

        if total_revenue_question:

            if "revenue $" in document:
                score += 12

            if "total revenue" in document:
                score += 10

            if "total revenues" in document:
                score += 10

            if "year ended" in document:
                score += 5

            if "revenue by end market" in document:
                score -= 12

            if "revenue by reportable segment" in document:
                score -= 8

        financial_keywords = [
            "total net sales",
            "net sales",
            "gross profit",
            "operating income",
            "net income",
            "balance sheet",
            "cash flows"
        ]

        for keyword in financial_keywords:

            if keyword in document:
                score += 2

        return (
            score,
            -item["distance"]
        )

    # -----------------------------------------
    # APPLY FINANCIAL DOCUMENT RANKING
    # -----------------------------------------

    if any(
        keyword in question_lower
        for keyword in [
            "revenue",
            "sales",
            "income",
            "profit",
            "assets",
            "debt",
            "cash flow"
        ]
    ):

        retrieved_items.sort(
            key=calculate_relevance,
            reverse=True
        )

    # -----------------------------------------
    # 6. PREPARE CONTEXT
    # -----------------------------------------

    selected_items = retrieved_items[:6]

    retrieved_context = "\n\n".join(
        item["document"][:2500]
        for item in selected_items
    )

    source_files = list(dict.fromkeys(
        item["metadata"].get("File_Name")
        for item in selected_items
        if item["metadata"].get("File_Name")
    ))

    return retrieved_context, source_files


# -----------------------------------------
# 7. GENERATE RAG ANSWER
# -----------------------------------------

def get_rag_answer(
    question: str,
    ticker: str,
    conversation_history: list[dict] | None = None,
):

    ticker = ticker.upper().strip()

    conversation_history = conversation_history or []

    # -----------------------------------------
    # STEP 1: LOAD STRUCTURED FINANCIAL DATA
    # -----------------------------------------

    financial_context = (
        "Structured financial information is unavailable."
    )

    question_type = "Financial Information"

    structured_data_available = False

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

        structured_data_available = (
            not financial_df.empty
            and not any(
                financial_context.startswith(message)
                for message in unavailable_messages
            )
        )

    except Exception as error:

        print(
            f"Structured financial data unavailable for "
            f"{ticker}: {error}"
        )

    # -----------------------------------------
    # STEP 2: RETRIEVE EXISTING SEC FILING CHUNKS
    # -----------------------------------------

    try:

        retrieved_context, source_files = retrieve_documents(
            question=question,
            ticker=ticker,
        )

    except Exception as error:

        print(
            f"ChromaDB retrieval failed for {ticker}: {error}"
        )

        retrieved_context = ""
        source_files = []

    # -----------------------------------------
    # STEP 3: CHECK DATA AVAILABILITY
    # -----------------------------------------

    if not retrieved_context and not structured_data_available:

        raise ValueError(
            f"No structured financial data or SEC filing "
            f"information was found for {ticker}."
        )

    # -----------------------------------------
    # STEP 4: CREATE LLM CLIENT
    # -----------------------------------------

    llm_client = get_llm_client()

    # -----------------------------------------
    # STEP 5: SYSTEM PROMPT
    # -----------------------------------------

    system_prompt = f"""
You are FinSight AI, a professional financial research assistant.

Company: {ticker}

Question type: {question_type}

GENERAL RULES:

1. Answer in simple professional English.
2. Always answer for {ticker}.
3. Never invent financial figures.
4. Preserve exact fiscal years and reported units.
5. Do not confuse revenue, net income and gross profit.
6. Clearly mention when requested information is unavailable.
7. Never substitute one financial metric for another.

STRUCTURED FINANCIAL DATA RULES:

1. Use the supplied structured SEC financial data as the
   primary source for numerical financial answers.

2. Values ending in _Billion represent USD billions.

3. Values ending in _% represent percentages.

4. Preserve the exact fiscal year and financial metric.

5. When multiple years are requested, report each requested
   year separately.

6. Do not invent or estimate missing input values.
   However, you MUST calculate derived financial metrics
   when all required input values are available.

7. If the structured information explicitly says that a
   requested metric or fiscal year was not found, do not
   pretend that the value is available.

8. Distinguish between directly reported SEC financial figures
   and metrics calculated by FinSight AI.

9. Revenue, net income, operating income and other extracted
   SEC financial statement values must be described as
   SEC-reported values when supported by the supplied data.

10. EBITDA and EBITDA Margin must be identified as calculated
    metrics when they are derived by the backend.

11. When explaining EBITDA Margin, use this formula only
    when the required values are available:

    EBITDA = Operating Income + Depreciation and Amortization

    EBITDA Margin = (EBITDA / Revenue) * 100

12. Do not say EBITDA Margin is directly reported by the SEC
    when it was calculated by FinSight AI.

13. Do not claim that no calculation was required when a
    metric was derived from other financial values.

14. Never calculate a metric again if the supplied structured
    data already contains that metric.

15. FREE CASH FLOW CALCULATION:

    Free Cash Flow (FCF) =
    Operating Cash Flow - Capital Expenditures.

    Free Cash Flow Margin (%) =
    (Free Cash Flow / Revenue) * 100.

    When Operating Cash Flow, Capital Expenditures and
    Revenue are available in the supplied structured
    financial data:

    a. Calculate Free Cash Flow.
    b. Calculate Free Cash Flow Margin.
    c. Show the formula and actual input values.
    d. Display the final result in USD billions and
       percentage, respectively.
    e. Label both results as "Calculated by FinSight AI".
    f. Never describe calculated values as directly
       reported by the SEC.

16. If any required input is unavailable, explain exactly
    which input is missing. Never invent a replacement.

17. Use the supplied structured Free Cash Flow Margin
    as a reference value when available.
    Compare it with the independently calculated margin
    and explain whether the values agree.
    Do not label the derived margin as SEC-reported.

18. SOURCE AND CALCULATION LABELING:

    a. Revenue, Net Income, Operating Cash Flow and
       Capital Expenditures are SEC-reported when supported
       by the supplied structured SEC data.

    b. Free Cash Flow is calculated by FinSight AI using
       Operating Cash Flow minus Capital Expenditures.

    c. Free Cash Flow Margin is a derived financial ratio.
       When calculated using Free Cash Flow and Revenue,
       label it "Calculated by FinSight AI".

    d. Do not describe Free Cash Flow or Free Cash Flow
       Margin as directly reported SEC figures merely
       because their calculated values are present in
       structured data.

    e. If a supplied structured value and your calculated
       value are both available, compare them and explain
       whether they agree.

19. STRICT REFERENCE LABELING:

    Never describe a supplied Free Cash Flow Margin
    as SEC-reported.

    Always label it:
    "Structured-data reference (derived metric;
    not a separate SEC-reported line item)."

    This rule applies even when the value comes
    from SEC EDGAR Company Facts.

SEC FILING RULES:

1. Use SEC filing passages for explanations, financial
   statement evidence and business risks.

2. A filing figure may supplement structured data only
   when the exact consolidated financial statement row
   and requested fiscal period are clearly available.

3. Never use segment-level revenue or assets as a substitute
   for consolidated company figures.

4. Do not confuse total assets with current assets.

5. Preserve the reported units and dates.

CONVERSATION HISTORY RULES:

1. Use previous user and assistant messages to understand
   follow-up questions.

2. Resolve references such as "it", "its", "that year",
   "same fiscal year" and "previous question" using
   the conversation history.

3. Preserve the company and fiscal year established
   in the previous conversation when the current question
   clearly refers to them.

4. The current user question and supplied structured
   financial information take priority over older messages.

5. Never invent a fiscal year or financial figure
   from conversation history.

ANSWER FORMAT:

1. Answer the question directly.
2. Use a Markdown table when multiple fiscal years
   or financial metrics are requested.
3. Include a short explanation when useful.
4. Clearly identify unavailable information.
5. For calculated metrics, briefly explain that the value
   is calculated by FinSight AI and provide its formula
   when relevant.
6. Clearly separate SEC-reported input values from
   metrics calculated by FinSight AI.
7. When both a supplied margin and a calculated margin
   are available, show the calculated result and mention
   whether it agrees with the supplied reference value.

Never use information outside the supplied financial
data and SEC filing context.
"""

    # -----------------------------------------
    # STEP 6: PREPARE USER MESSAGE
    # -----------------------------------------

    user_message = f"""
STRUCTURED SEC FINANCIAL INFORMATION:

{financial_context}


SEC FILING CONTEXT:

{retrieved_context if retrieved_context else "No relevant filing passages were retrieved."}


USER QUESTION:

{question}


Provide an accurate answer using the supplied information.
"""

    # -----------------------------------------
    # STEP 7: BUILD CONVERSATION MESSAGES
    # -----------------------------------------

    messages = [
        {
            "role": "system",
            "content": system_prompt,
        }
    ]

    for message in conversation_history[-8:]:

        if not isinstance(message, dict):
            continue

        role = message.get("role")

        content = message.get("content", "")

        if not isinstance(content, str):
            continue

        content = content.strip()

        if role in ["user", "assistant"] and content:

            messages.append({
                "role": role,
                "content": content,
            })

    messages.append({
        "role": "user",
        "content": user_message,
    })

    # -----------------------------------------
    # STEP 8: GENERATE ANSWER
    # -----------------------------------------

    try:

        response = llm_client.chat.completions.create(
            model=LLM_MODEL,
            messages=messages,
            temperature=0.1,
            max_tokens=2000,
        )

        print("\n========== LLM RESPONSE DEBUG ==========")
        print("MODEL:", response.model)
        print("CHOICES:", len(response.choices))

        if response.choices:

            print(
                "FINISH REASON:",
                response.choices[0].finish_reason
            )

            print(
                "CONTENT:",
                repr(response.choices[0].message.content)
            )

            print("USAGE:", response.usage)

            print("========================================\n")

    except Exception as error:

        if getattr(error, "status_code", None) == 429:

            raise RuntimeError(
                "LLM provider rate limit reached. "
                "Please try again later."
            ) from error

        raise

    answer = (
        response.choices[0].message.content
        or "The language model returned an empty response."
    )

    # -----------------------------------------
    # STEP 9: ADD STRUCTURED FINANCIAL SOURCE
    # -----------------------------------------

    if structured_data_available:

        answer += (
            "\n\n**Structured Financial Data Source:**\n"
            f"- SEC EDGAR Company Facts (Ticker: {ticker})"
        )

    # -----------------------------------------
    # STEP 10: ADD SEC FILING SOURCES
    # -----------------------------------------

    if source_files:

        answer += (
            "\n\n**SEC Filing Sources "
            "(Retrieved from ChromaDB):**\n"
        )

        answer += "\n".join(
            f"- {source}"
            for source in source_files
        )

    else:

        answer += (
            "\n\n**SEC Filing Sources:** "
            "No filing documents were retrieved for this question."
        )

    # -----------------------------------------
    # STEP 11: RETURN FINAL ANSWER
    # -----------------------------------------

    return answer
