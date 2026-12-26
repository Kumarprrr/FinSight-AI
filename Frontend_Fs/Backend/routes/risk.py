
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from services.risk_service import generate_risk_analysis


router = APIRouter()


# -----------------------------------------
# REQUEST MODEL
# -----------------------------------------

class RiskAnalysisRequest(BaseModel):

    ticker: str


# -----------------------------------------
# RISK ANALYSIS API
# -----------------------------------------

@router.post("/risk/analyze")
def analyze_company_risk(request: RiskAnalysisRequest):

    try:

        result = generate_risk_analysis(
            ticker=request.ticker
        )

        return {
            "status": "success",
            "ticker": request.ticker.upper(),
            "report": result["report"],
            "sources": result["sources"]
        }

    except Exception as error:

        raise HTTPException(
            status_code=500,
            detail=f"Risk analysis failed: {str(error)}"
        )
