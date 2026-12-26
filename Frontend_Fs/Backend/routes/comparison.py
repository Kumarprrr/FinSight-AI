
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from services.comparison_service import (
    generate_comparison_table_summary,
    get_comparison_answer,
)


router = APIRouter()


# -----------------------------------------
# 1. REQUEST MODELS
# -----------------------------------------

class ComparisonSummaryRequest(BaseModel):
    comparison_data: list[dict]
    company_names: list[str]


class ComparisonAnalyzeRequest(BaseModel):
    question: str = Field(..., min_length=1)
    tickers: list[str] = Field(..., min_length=2)


# -----------------------------------------
# 2. GENERATE COMPARISON SUMMARY API
# -----------------------------------------

@router.post("/comparison/summary")
def generate_comparison_summary_api(
    request: ComparisonSummaryRequest,
):
    try:
        summary = generate_comparison_table_summary(
            comparison_data=request.comparison_data,
            company_names=request.company_names,
        )

        return {
            "status": "success",
            "summary": summary,
        }

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Comparison summary failed: {str(error)}",
        )


# -----------------------------------------
# 3. AUTOMATIC FINANCIAL COMPARISON API
# -----------------------------------------

@router.post("/comparison/analyze")
def analyze_company_comparison(
    request: ComparisonAnalyzeRequest,
):
    question = request.question.strip()

    tickers = list(
        dict.fromkeys(
            ticker.strip().upper()
            for ticker in request.tickers
            if ticker.strip()
        )
    )

    if len(tickers) < 2:
        raise HTTPException(
            status_code=400,
            detail="Please provide at least two valid company tickers.",
        )

    try:
        answer = get_comparison_answer(
            question=question,
            tickers=tickers,
        )

        return {
            "user_question": question,
            "answer": answer,
            "status": "success",
            "route": "company_comparison",
            "companies": tickers,
        }

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Company comparison failed: {str(error)}",
        )
