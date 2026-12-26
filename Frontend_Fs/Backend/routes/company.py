
from typing import Any

import pandas as pd

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from services.sec_service import get_company_record

from services.company_service import (
    prepare_company,
    get_company_filing_status,
)


router = APIRouter()


# -----------------------------------------
# 1. REQUEST MODEL
# -----------------------------------------

class CompanyPrepareRequest(BaseModel):

    ticker: str = Field(
        ...,
        min_length=1,
        max_length=20,
    )

    force_refresh: bool = False


# -----------------------------------------
# 2. CONVERT DATAFRAME TO JSON RECORDS
# -----------------------------------------

def dataframe_to_records(
    dataframe: pd.DataFrame,
) -> list[dict[str, Any]]:

    if dataframe.empty:
        return []

    safe_df = dataframe.astype(object).where(
        pd.notna(dataframe),
        None,
    )

    return safe_df.to_dict(
        orient="records"
    )


# -----------------------------------------
# 3. COMPANY API STATUS
# -----------------------------------------

@router.get("/companies")
def get_companies():

    return {
        "message": "Company Research API is working",
        "status": "success",
    }


# -----------------------------------------
# 4. PREPARE COMPANY RESEARCH DATA
# -----------------------------------------

@router.post("/companies/prepare")
def prepare_company_research(
    request: CompanyPrepareRequest,
):

    ticker = request.ticker.strip().upper()

    try:

        company = get_company_record(ticker)

        result = prepare_company(
            company,
            force_refresh=request.force_refresh,
        )

        return {
            "status": "success",
            "company": result["company"],
            "raw_financial_data": dataframe_to_records(
                result["raw_financial_df"]
            ),
            "financial_data": dataframe_to_records(
                result["financial_df"]
            ),
            "filing_name": result["filing_name"],
            "chunk_count": result["chunk_count"],
            "status_messages": result["status_messages"],
        }

    except ValueError as error:

        raise HTTPException(
            status_code=400,
            detail=str(error),
        )

    except Exception as error:

        raise HTTPException(
            status_code=500,
            detail=f"Company preparation failed: {error}",
        )


# -----------------------------------------
# 5. GET COMPANY FILING STATUS
# -----------------------------------------

@router.get("/companies/{ticker}/filing-status")
def company_filing_status(
    ticker: str,
):

    try:

        return {
            "status": "success",
            **get_company_filing_status(ticker),
        }

    except Exception as error:

        raise HTTPException(
            status_code=500,
            detail=f"Could not retrieve filing status: {error}",
        )
