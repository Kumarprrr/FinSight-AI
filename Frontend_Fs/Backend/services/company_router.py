
from services.company_detector import detect_companies


def route_company_question(user_question: str):

    # Step 1: Detect companies
    companies = detect_companies(user_question)

    # Step 2: Check whether any company is detected
    if len(companies) == 0:

        return {
            "status": "error",
            "message": "No supported company detected.",
            "companies": []
        }

    # Step 3: Single company routing
    elif len(companies) == 1:

        return {
            "status": "success",
            "route": "single_company",
            "companies": companies
        }

    # Step 4: Multiple company routing
    else:

        return {
            "status": "success",
            "route": "company_comparison",
            "companies": companies
        }
