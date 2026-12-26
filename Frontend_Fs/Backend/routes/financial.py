
from typing import Any

import pandas as pd

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from services.financial_service import load_company_financial_data


router = APIRouter()


# -----------------------------------------
# 1. REQUEST MODEL
# -----------------------------------------

class FinancialDataRequest(BaseModel):
    ticker: str = Field(..., min_length=1, max_length=20)


# -----------------------------------------
# 2. DATAFRAME CONVERSION
# -----------------------------------------

def dataframe_to_records(dataframe: pd.DataFrame) -> list[dict[str, Any]]:

    if dataframe.empty:
        return []

    safe_df = dataframe.astype(object).where(pd.notna(dataframe), None)

    return safe_df.to_dict(orient="records")


# -----------------------------------------
# 3. FINANCIAL API STATUS
# -----------------------------------------

@router.get("/financial")
def get_financial_data():

    return {
        "message": "Financial API is working",
        "status": "success"
    }


# -----------------------------------------
# 4. GET COMPANY FINANCIAL DATA
# -----------------------------------------

@router.get("/financial/{ticker}")
def get_company_financial_data(ticker: str):

    ticker = ticker.strip().upper()

    try:

        result = load_company_financial_data(ticker)

        financial_df = result["financial_df"]

        return {
            "status": "success",
            "ticker": ticker,
            "financial_data": dataframe_to_records(financial_df)
        }

    except ValueError as error:

        raise HTTPException(
            status_code=400,
            detail=str(error)
        )

    except Exception as error:

        raise HTTPException(
            status_code=500,
            detail=f"Financial data retrieval failed: {str(error)}"
        )
