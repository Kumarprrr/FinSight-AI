
import re

from fastapi import APIRouter
from pydantic import BaseModel, Field

from services.company_router import route_company_question
from services.company_detector import detect_companies
from services.rag_service import get_rag_answer
from services.comparison_service import get_comparison_answer


router = APIRouter()


# -----------------------------------------
# 1. CHAT MESSAGE MODEL
# -----------------------------------------

class ChatMessage(BaseModel):
    role: str
    content: str


# -----------------------------------------
# 2. REQUEST MODEL
# -----------------------------------------

class QuestionRequest(BaseModel):
    question: str
    history: list[ChatMessage] = Field(default_factory=list)


# -----------------------------------------
# 3. RESPONSE MODEL
# -----------------------------------------

class AnswerResponse(BaseModel):
    user_question: str
    answer: str
    status: str
    route: str
    companies: list[str]


# -----------------------------------------
# 4. RESOLVE FOLLOW-UP CONTEXT
# -----------------------------------------

def resolve_follow_up_question(
    question: str,
    history: list[ChatMessage],
) -> str:

    if not history:
        return question

    previous_user_questions = [
        message.content
        for message in history
        if message.role == "user" and message.content.strip()
    ]

    if not previous_user_questions:
        return question

    query = question.casefold()

    # Do not override an explicitly requested fiscal year.
    current_years = re.findall(
        r"(?<!\d)(20\d{2})(?!\d)",
        question,
    )

    if current_years:
        return question

    # Detect follow-up references.
    follow_up_phrases = [
        "same fiscal year",
        "same year",
        "that year",
        "previous year",
        "previous question",
        "now calculate",
        "calculate its",
    ]

    is_follow_up = (
        any(phrase in query for phrase in follow_up_phrases)
        or bool(re.search(r"\b(its|it|there|those|that|also)\b", query))
    )

    if not is_follow_up:
        return question

    # Find the most recent previous user question
    # that explicitly contains a fiscal year.
    for previous_question in reversed(previous_user_questions):

        years = re.findall(
            r"(?<!\d)(20\d{2})(?!\d)",
            previous_question,
        )

        if years:
            fiscal_year = years[-1]

            return (
                f"{question} "
                f"Use the same fiscal year FY{fiscal_year} "
                f"as the previous question."
            )

    return question


# -----------------------------------------
# 5. RESOLVE COMPANY FROM CHAT HISTORY
# -----------------------------------------

def resolve_routing_question(
    question: str,
    history: list[ChatMessage],
) -> str:

    # First check whether the current question
    # already contains a supported company.
    if detect_companies(question):
        return question

    # If not, search previous user messages
    # for the most recent mentioned company.
    for message in reversed(history):

        if message.role != "user":
            continue

        previous_companies = detect_companies(message.content)

        if previous_companies:

            company_context = " ".join(previous_companies)

            return f"{question} {company_context}"

    return question


# -----------------------------------------
# 6. ASK QUESTION API
# -----------------------------------------

@router.post("/ask", response_model=AnswerResponse)
def ask_question(request: QuestionRequest):

    question = request.question.strip()

    history = [
        message
        for message in request.history[-8:]
        if message.role in ["user", "assistant"]
        and message.content.strip()
    ]

    # Resolve fiscal-year references.
    contextual_question = resolve_follow_up_question(
        question=question,
        history=history,
    )

    # Resolve company references from previous messages.
    routing_question = resolve_routing_question(
        question=contextual_question,
        history=history,
    )

    # Detect companies and select the route.
    routing_result = route_company_question(
        routing_question
    )

    # No supported company found.
    if routing_result["status"] == "error":

        return {
            "user_question": question,
            "answer": routing_result["message"],
            "status": "error",
            "route": "not_found",
            "companies": []
        }

    route = routing_result["route"]
    companies = routing_result["companies"]

    # -----------------------------------------
    # SINGLE-COMPANY RAG
    # -----------------------------------------

    if route == "single_company":

        ticker = companies[0]

        try:

            answer = get_rag_answer(
                question=contextual_question,
                ticker=ticker,
                conversation_history=[
                    message.model_dump()
                    for message in history
                ],
            )

            return {
                "user_question": question,
                "answer": answer,
                "status": "success",
                "route": route,
                "companies": companies
            }

        except Exception as error:

            return {
                "user_question": question,
                "answer": str(error),
                "status": "error",
                "route": route,
                "companies": companies
            }

    # -----------------------------------------
    # MULTI-COMPANY COMPARISON
    # -----------------------------------------

    if route == "company_comparison":

        try:

            answer = get_comparison_answer(
                question=contextual_question,
                tickers=companies
            )

            return {
                "user_question": question,
                "answer": answer,
                "status": "success",
                "route": route,
                "companies": companies
            }

        except Exception as error:

            return {
                "user_question": question,
                "answer": str(error),
                "status": "error",
                "route": route,
                "companies": companies
            }
