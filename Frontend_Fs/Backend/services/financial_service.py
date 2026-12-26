from __future__ import annotations

import re
from typing import Any

import numpy as np
import pandas as pd

from services.sec_service import (
    get_company_record,
    get_company_facts,
)


# -----------------------------------------
# 1. ANNUAL SEC FILING FORMS
# -----------------------------------------

ANNUAL_FILING_FORMS = {
    "10-K",
    "10-K/A",
    "20-F",
    "20-F/A",
    "40-F",
    "40-F/A",
}


# -----------------------------------------
# 2. DYNAMIC FINANCIAL METRIC TAGS
# -----------------------------------------

DYNAMIC_METRIC_TAGS = {
    "us-gaap": {
        "Revenue": [
            "RevenueFromContractWithCustomerExcludingAssessedTax",
            "SalesRevenueNet",
            "Revenues",
        ],
        "Net Income": [
            "NetIncomeLoss",
            "ProfitLoss",
        ],
        "Gross Profit": [
            "GrossProfit",
        ],
        "Operating Income": [
            "OperatingIncomeLoss",
        ],
        "Cost of Revenue": [
            "CostOfRevenue",
            "CostOfGoodsAndServicesSold",
        ],
        "Operating Expenses": [
            "OperatingExpenses",
        ],
        "Research and Development Expense": [
            "ResearchAndDevelopmentExpense",
        ],
        "Selling, General and Administrative Expense": [
            "SellingGeneralAndAdministrativeExpense",
            "GeneralAndAdministrativeExpense",
            "SellingAndMarketingExpense",
        ],
        "Interest Expense": [
            "InterestExpense",
            "InterestExpenseNonoperating",
            "InterestAndDebtExpense",
        ],
        "Income Tax Expense": [
            "IncomeTaxExpenseBenefit",
        ],
        "Depreciation and Amortization": [
            "DepreciationDepletionAndAmortization",
            "Depreciation",
            "AmortizationOfIntangibleAssets",
        ],
        "Basic EPS": [
            "EarningsPerShareBasic",
            "EarningsPerShareBasicAndDiluted",
        ],
        "Diluted EPS": [
            "EarningsPerShareDiluted",
            "EarningsPerShareBasicAndDiluted",
        ],
        "Total Assets": [
            "Assets",
        ],
        "Current Assets": [
            "AssetsCurrent",
        ],
        "Cash and Cash Equivalents": [
            "CashAndCashEquivalentsAtCarryingValue",
        ],
        "Accounts Receivable": [
            "AccountsReceivableNetCurrent",
        ],
        "Inventory": [
            "InventoryNet",
        ],
        "Property, Plant and Equipment": [
            "PropertyPlantAndEquipmentNet",
        ],
        "Total Liabilities": [
            "Liabilities",
        ],
        "Current Liabilities": [
            "LiabilitiesCurrent",
        ],
        "Long-Term Debt": [
            "LongTermDebtNoncurrent",
            "LongTermDebt",
        ],
        "Short-Term Debt": [
            "ShortTermBorrowings",
            "ShortTermDebtCurrent",
            "LongTermDebtCurrent",
            "DebtCurrent",
        ],
        "Stockholders' Equity": [
            "StockholdersEquity",
        ],
        "Retained Earnings": [
            "RetainedEarningsAccumulatedDeficit",
        ],
        "Operating Cash Flow": [
            "NetCashProvidedByUsedInOperatingActivities",
        ],
        "Investing Cash Flow": [
            "NetCashProvidedByUsedInInvestingActivities",
        ],
        "Financing Cash Flow": [
            "NetCashProvidedByUsedInFinancingActivities",
        ],
        "Capital Expenditures": [
            "PaymentsToAcquirePropertyPlantAndEquipment",
            "PaymentsToAcquireProductiveAssets",
        ],
        "Dividends Paid": [
            "PaymentsOfDividends",
            "PaymentsOfDividendsCommonStock",
        ],
    },

    "ifrs-full": {
        "Revenue": [
            "Revenue",
            "RevenueFromContractsWithCustomers",
        ],
        "Net Income": [
            "ProfitLoss",
        ],
        "Total Assets": [
            "Assets",
        ],
        "Total Liabilities": [
            "Liabilities",
        ],
        "Cash and Cash Equivalents": [
            "CashAndCashEquivalents",
        ],
    },
}


# -----------------------------------------
# 3. FLOW METRICS
# -----------------------------------------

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
    "Depreciation and Amortization",
    "Basic EPS",
    "Diluted EPS",
    "Operating Cash Flow",
    "Investing Cash Flow",
    "Financing Cash Flow",
    "Capital Expenditures",
    "Dividends Paid",
}


# -----------------------------------------
# 4. FINANCIAL DATAFRAME COLUMN MAPPING
# -----------------------------------------

CORE_METRIC_COLUMNS = {
    "Revenue": "Revenue_Billion",
    "Net Income": "Net_Income_Billion",
    "Total Assets": "Total_Assets_Billion",
    "Total Liabilities": "Total_Liabilities_Billion",
    "Cash and Cash Equivalents": "Cash_Billion",
}


# EPS is measured in USD per share,
# not USD billions.
EPS_METRIC_COLUMNS = {
    "Basic EPS": "Basic_EPS_USD_Per_Share",
    "Diluted EPS": "Diluted_EPS_USD_Per_Share",
}


def metric_column_name(metric: str) -> str:
    """
    Convert a financial metric name into its DataFrame column name.

    Monetary metrics use USD billions.
    EPS metrics use USD per share.
    """

    if metric in CORE_METRIC_COLUMNS:
        return CORE_METRIC_COLUMNS[metric]

    if metric in EPS_METRIC_COLUMNS:
        return EPS_METRIC_COLUMNS[metric]

    safe_name = re.sub(
        r"[^A-Za-z0-9]+",
        "_",
        metric,
    ).strip("_")

    return f"{safe_name}_Billion"


FINANCIAL_METRIC_COLUMNS = {
    metric: metric_column_name(metric)
    for metric in DYNAMIC_METRIC_TAGS["us-gaap"]
}

# Derived financial metrics.
FINANCIAL_METRIC_COLUMNS["Total Debt"] = "Total_Debt_Billion"
FINANCIAL_METRIC_COLUMNS["Working Capital"] = "Working_Capital_Billion"
FINANCIAL_METRIC_COLUMNS["Current Ratio"] = "Current_Ratio"
FINANCIAL_METRIC_COLUMNS["Quick Ratio"] = "Quick_Ratio"
FINANCIAL_METRIC_COLUMNS["Debt-to-Equity Ratio"] = "Debt_to_Equity_Ratio"
FINANCIAL_METRIC_COLUMNS["Return on Equity"] = "Return_on_Equity_%"
FINANCIAL_METRIC_COLUMNS["Return on Assets"] = "Return_on_Assets_%"
FINANCIAL_METRIC_COLUMNS["Operating Profit Margin"] = "Operating_Profit_Margin_%"
FINANCIAL_METRIC_COLUMNS["EBITDA Margin"] = "EBITDA_Margin_%"


# -----------------------------------------
# 5. EXTRACT ANNUAL FINANCIAL RECORDS
# -----------------------------------------

def extract_company_annual_records(
    company: dict[str, str],
    facts: dict[str, Any],
) -> pd.DataFrame:
    """
    Extract annual financial records from SEC XBRL Company Facts.

    Supports:
    - US-GAAP
    - IFRS
    - Annual income statement metrics
    - Year-end balance sheet metrics
    - Microsoft SG&A component aggregation
    - Depreciation and Amortization extraction
    - Microsoft separate D&A component aggregation
    - Basic EPS and Diluted EPS
    - Annual EPS records in USD per share
    """

    records: list[dict[str, Any]] = []

    cik = str(company["CIK"]).zfill(10)
    ticker = str(company["Ticker"]).upper().strip()

    facts_by_taxonomy = facts.get("facts", {})

    for taxonomy_priority, (taxonomy, metric_map) in enumerate(
        DYNAMIC_METRIC_TAGS.items()
    ):

        taxonomy_facts = facts_by_taxonomy.get(
            taxonomy,
            {},
        )

        for metric, tags in metric_map.items():

            for tag_priority, tag in enumerate(tags):

                if tag not in taxonomy_facts:
                    continue

                units = taxonomy_facts[tag].get(
                    "units",
                    {},
                )

                for unit, unit_records in units.items():

                    if unit in {
                        "USD",
                        "USDm",
                        "USDbn",
                    }:

                        multiplier = {
                            "USD": 1.0,
                            "USDm": 1_000_000.0,
                            "USDbn": 1_000_000_000.0,
                        }[unit]

                    elif (
                        metric in EPS_METRIC_COLUMNS
                        and unit == "USD/shares"
                    ):

                        multiplier = 1.0

                    else:
                        continue

                    for record in unit_records:

                        if record.get("form") not in ANNUAL_FILING_FORMS:
                            continue

                        end = record.get("end")

                        if not end:
                            continue

                        end_date = pd.to_datetime(
                            end,
                            errors="coerce",
                        )

                        if pd.isna(end_date):
                            continue

                        start = record.get("start")

                        if metric in FLOW_METRICS:

                            if not start:
                                continue

                            start_date = pd.to_datetime(
                                start,
                                errors="coerce",
                            )

                            if pd.isna(start_date):
                                continue

                            duration = (
                                end_date - start_date
                            ).days + 1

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

                        value_usd = (
                            float(value) * multiplier
                        )

                        records.append({
                            "Company_Name": company["Company_Name"],
                            "Ticker": ticker,
                            "CIK": cik,
                            "Metric": metric,
                            "Fiscal Year": int(end_date.year),
                            "Period_Type": period_type,
                            "XBRL_Tag": tag,
                            "Taxonomy": taxonomy,
                            "Tag_Priority": (
                                taxonomy_priority * 100
                                + tag_priority
                            ),
                            "Value": value_usd,
                            "Value_Billion": (
                                value_usd / 1_000_000_000
                            ),
                            "End Date": end_date,
                            "Filing Date": pd.to_datetime(
                                record.get("filed"),
                                errors="coerce",
                            ),
                        })

    if not records:
        return pd.DataFrame()

    result = pd.DataFrame(records)

    # -----------------------------------------
    # SPECIAL HANDLING FOR DEPRECIATION AND AMORTIZATION
    # -----------------------------------------

    da_metric = "Depreciation and Amortization"

    if ticker == "MSFT":

        depreciation_tag = "Depreciation"
        amortization_tag = "AmortizationOfIntangibleAssets"

        da_records = result[
            result["Metric"] == da_metric
        ].copy()

        component_records = da_records[
            da_records["XBRL_Tag"].isin({
                depreciation_tag,
                amortization_tag,
            })
        ].copy()

        if not component_records.empty:

            component_records = (
                component_records
                .sort_values(
                    "Filing Date",
                    ascending=False,
                    na_position="last",
                )
                .drop_duplicates(
                    subset=[
                        "CIK",
                        "Metric",
                        "End Date",
                        "XBRL_Tag",
                    ],
                    keep="first",
                )
            )

            combined_rows = []

            for _, group in component_records.groupby(
                ["CIK", "Metric", "End Date"]
            ):

                available_tags = set(
                    group["XBRL_Tag"]
                )

                if {
                    depreciation_tag,
                    amortization_tag,
                }.issubset(available_tags):

                    combined = (
                        group
                        .sort_values(
                            "Filing Date",
                            ascending=False,
                            na_position="last",
                        )
                        .iloc[0]
                        .copy()
                    )

                    combined["Value"] = group["Value"].sum()

                    combined["Value_Billion"] = (
                        group["Value_Billion"].sum()
                    )

                    combined["XBRL_Tag"] = (
                        "Depreciation + AmortizationOfIntangibleAssets"
                    )

                    combined["Tag_Priority"] = 0

                    combined_rows.append(combined)

            combined_df = pd.DataFrame(
                combined_rows,
                columns=result.columns,
            )

            result = result[
                ~(
                    (result["Metric"] == da_metric)
                    & (
                        result["XBRL_Tag"].isin({
                            depreciation_tag,
                            amortization_tag,
                        })
                    )
                )
            ]

            result = pd.concat(
                [
                    result,
                    combined_df,
                ],
                ignore_index=True,
            )

    if ticker == "TSLA":

        result = result[
            ~(
                (result["Metric"] == da_metric)
                & (result["XBRL_Tag"] == "Depreciation")
            )
        ]

    # -----------------------------------------
    # SPECIAL HANDLING FOR MICROSOFT SG&A
    # -----------------------------------------

    if ticker == "MSFT":

        sga_metric = "Selling, General and Administrative Expense"

        component_tags = {
            "GeneralAndAdministrativeExpense",
            "SellingAndMarketingExpense",
        }

        sga_records = result[
            result["Metric"] == sga_metric
        ].copy()

        component_records = sga_records[
            sga_records["XBRL_Tag"].isin(component_tags)
        ].copy()

        if not component_records.empty:

            component_records = (
                component_records
                .sort_values(
                    "Filing Date",
                    ascending=False,
                    na_position="last",
                )
                .drop_duplicates(
                    subset=[
                        "CIK",
                        "Metric",
                        "End Date",
                        "XBRL_Tag",
                    ],
                    keep="first",
                )
            )

            combined_rows = []

            for _, group in component_records.groupby(
                ["CIK", "Metric", "End Date"]
            ):

                available_tags = set(
                    group["XBRL_Tag"]
                )

                if component_tags.issubset(available_tags):

                    combined = (
                        group
                        .sort_values(
                            "Filing Date",
                            ascending=False,
                            na_position="last",
                        )
                        .iloc[0]
                        .copy()
                    )

                    combined["Value"] = group["Value"].sum()

                    combined["Value_Billion"] = (
                        group["Value_Billion"].sum()
                    )

                    combined["XBRL_Tag"] = (
                        "GeneralAndAdministrativeExpense"
                        " + SellingAndMarketingExpense"
                    )

                    combined["Tag_Priority"] = 1

                    combined_rows.append(combined)

            combined_df = pd.DataFrame(
                combined_rows,
                columns=result.columns,
            )

            direct_sga = sga_records[
                ~sga_records["XBRL_Tag"].isin(component_tags)
            ]

            result = result[
                result["Metric"] != sga_metric
            ]

            result = pd.concat(
                [
                    result,
                    direct_sga,
                    combined_df,
                ],
                ignore_index=True,
            )

    # -----------------------------------------
    # REMOVE DUPLICATE FINANCIAL RECORDS
    # -----------------------------------------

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


# -----------------------------------------
# 6. BUILD INTEGRATED FINANCIAL DATA
# -----------------------------------------

def build_integrated_financial_data(
    records: pd.DataFrame,
) -> pd.DataFrame:
    """
    Create annual financial records and calculate financial ratios,
    including Total Debt, Working Capital, Current Ratio,
    Quick Ratio, Debt-to-Equity Ratio, Return on Equity,
    Return on Assets, Operating Profit Margin, EBITDA Margin,
    Net Profit Margin, Free Cash Flow Margin, and
    Operating Cash Flow Margin.

    EBITDA = Operating Income + Depreciation and Amortization.
    EBITDA Margin = EBITDA / Revenue * 100.

    Free Cash Flow Margin =
        (Operating Cash Flow - Capital Expenditures) / Revenue * 100.

    Operating Cash Flow Margin =
        Operating Cash Flow / Revenue * 100.

    EPS values are stored in USD per share.
    Other monetary metrics are stored in USD billions.
    """

    dynamic_columns = list(
        FINANCIAL_METRIC_COLUMNS.values()
    )

    columns = [
        "Company_Name",
        "Ticker",
        "Fiscal Year",
        *dynamic_columns,
        "Net_Profit_Margin_%",
        "Free_Cash_Flow_Margin_%",
        "Operating_Cash_Flow_Margin_%",
        "Liabilities_to_Assets_Ratio_%",
        "Cash_to_Liabilities_Ratio_%",
    ]

    if records.empty:

        return pd.DataFrame(
            columns=list(dict.fromkeys(columns))
        )

    records = records.copy()

    records["Filing Date"] = pd.to_datetime(
        records["Filing Date"],
        errors="coerce",
    )

    records["End Date"] = pd.to_datetime(
        records["End Date"],
        errors="coerce",
    )

    records = (
        records.sort_values(
            [
                "Metric",
                "Fiscal Year",
                "End Date",
                "Filing Date",
            ],
            ascending=[
                True,
                True,
                False,
                False,
            ],
            na_position="last",
        )
        .drop_duplicates(
            subset=[
                "Ticker",
                "Metric",
                "Fiscal Year",
            ],
            keep="first",
        )
    )

    integrated_rows: list[dict[str, Any]] = []

    for (ticker, fiscal_year), group in records.groupby(
        ["Ticker", "Fiscal Year"]
    ):

        metrics = (
            group.set_index("Metric")["Value_Billion"]
            .to_dict()
        )

        eps_metrics = (
            group[
                group["Metric"].isin(EPS_METRIC_COLUMNS)
            ]
            .drop_duplicates(
                subset=["Metric"],
                keep="first",
            )
            .set_index("Metric")["Value"]
            .to_dict()
        )

        metrics.update(eps_metrics)

        revenue = metrics.get("Revenue", np.nan)
        net_income = metrics.get("Net Income", np.nan)
        operating_income = metrics.get("Operating Income", np.nan)
        assets = metrics.get("Total Assets", np.nan)
        liabilities = metrics.get("Total Liabilities", np.nan)
        cash = metrics.get("Cash and Cash Equivalents", np.nan)

        row = {
            "Company_Name": group["Company_Name"].iloc[0],
            "Ticker": ticker,
            "Fiscal Year": int(fiscal_year),
        }

        # Include every supported financial metric.
        for metric, column in FINANCIAL_METRIC_COLUMNS.items():

            if metric in [
                "Total Debt",
                "Working Capital",
                "Current Ratio",
                "Quick Ratio",
                "Debt-to-Equity Ratio",
                "Return on Equity",
                "Return on Assets",
                "Operating Profit Margin",
                "EBITDA Margin",
            ]:
                continue

            row[column] = metrics.get(
                metric,
                np.nan,
            )

        # Calculate Total Debt only when both components are available.
        long_term_debt = row["Long_Term_Debt_Billion"]
        short_term_debt = row["Short_Term_Debt_Billion"]

        row["Total_Debt_Billion"] = (
            long_term_debt + short_term_debt
            if (
                pd.notna(long_term_debt)
                and pd.notna(short_term_debt)
            )
            else np.nan
        )

        # Calculate Working Capital.
        current_assets = row["Current_Assets_Billion"]
        current_liabilities = row["Current_Liabilities_Billion"]

        row["Working_Capital_Billion"] = (
            current_assets - current_liabilities
            if (
                pd.notna(current_assets)
                and pd.notna(current_liabilities)
            )
            else np.nan
        )

        # Calculate Current Ratio.
        row["Current_Ratio"] = (
            current_assets / current_liabilities
            if (
                pd.notna(current_assets)
                and pd.notna(current_liabilities)
                and current_liabilities != 0
            )
            else np.nan
        )

        # Calculate Quick Ratio.
        inventory = row["Inventory_Billion"]

        row["Quick_Ratio"] = (
            (current_assets - inventory) / current_liabilities
            if (
                pd.notna(current_assets)
                and pd.notna(inventory)
                and pd.notna(current_liabilities)
                and current_liabilities != 0
            )
            else np.nan
        )

        # Calculate Debt-to-Equity Ratio.
        total_debt = row["Total_Debt_Billion"]
        stockholders_equity = row["Stockholders_Equity_Billion"]

        row["Debt_to_Equity_Ratio"] = (
            total_debt / stockholders_equity
            if (
                pd.notna(total_debt)
                and pd.notna(stockholders_equity)
                and stockholders_equity != 0
            )
            else np.nan
        )

        # -----------------------------------------
        # CALCULATE RETURN ON EQUITY (ROE)
        # -----------------------------------------

        previous_year_equity_records = records[
            (records["Ticker"] == ticker)
            & (records["Fiscal Year"] == fiscal_year - 1)
            & (records["Metric"] == "Stockholders' Equity")
        ]

        previous_year_equity = (
            previous_year_equity_records.iloc[0]["Value_Billion"]
            if not previous_year_equity_records.empty
            else np.nan
        )

        average_equity = (
            (stockholders_equity + previous_year_equity) / 2
            if (
                pd.notna(stockholders_equity)
                and pd.notna(previous_year_equity)
            )
            else np.nan
        )

        row["Return_on_Equity_%"] = (
            net_income / average_equity * 100
            if (
                pd.notna(net_income)
                and pd.notna(average_equity)
                and average_equity != 0
            )
            else np.nan
        )

        # -----------------------------------------
        # CALCULATE RETURN ON ASSETS (ROA)
        # -----------------------------------------

        previous_year_assets_records = records[
            (records["Ticker"] == ticker)
            & (records["Fiscal Year"] == fiscal_year - 1)
            & (records["Metric"] == "Total Assets")
        ]

        previous_year_assets = (
            previous_year_assets_records.iloc[0]["Value_Billion"]
            if not previous_year_assets_records.empty
            else np.nan
        )

        average_assets = (
            (assets + previous_year_assets) / 2
            if (
                pd.notna(assets)
                and pd.notna(previous_year_assets)
            )
            else np.nan
        )

        row["Return_on_Assets_%"] = (
            net_income / average_assets * 100
            if (
                pd.notna(net_income)
                and pd.notna(average_assets)
                and average_assets != 0
            )
            else np.nan
        )

        # -----------------------------------------
        # CALCULATE EBITDA MARGIN
        # -----------------------------------------

        # EBITDA = Operating Income + Depreciation and Amortization.
        # EBITDA Margin = EBITDA / Revenue * 100.

        depreciation_amortization = metrics.get(
            "Depreciation and Amortization",
            np.nan,
        )

        ebitda = (
            operating_income + depreciation_amortization
            if (
                pd.notna(operating_income)
                and pd.notna(depreciation_amortization)
            )
            else np.nan
        )

        row["EBITDA_Margin_%"] = (
            ebitda / revenue * 100
            if (
                pd.notna(ebitda)
                and pd.notna(revenue)
                and revenue != 0
            )
            else np.nan
        )

        # -----------------------------------------
        # CALCULATE OPERATING PROFIT MARGIN (OPM)
        # -----------------------------------------

        # OPM = Operating Income / Revenue * 100.
        row["Operating_Profit_Margin_%"] = (
            operating_income / revenue * 100
            if (
                pd.notna(operating_income)
                and pd.notna(revenue)
                and revenue != 0
            )
            else np.nan
        )

        row.update({

            "Net_Profit_Margin_%": (
                net_income / revenue * 100
                if (
                    pd.notna(net_income)
                    and pd.notna(revenue)
                    and revenue != 0
                )
                else np.nan
            ),

            "Liabilities_to_Assets_Ratio_%": (
                liabilities / assets * 100
                if (
                    pd.notna(liabilities)
                    and pd.notna(assets)
                    and assets != 0
                )
                else np.nan
            ),

            "Cash_to_Liabilities_Ratio_%": (
                cash / liabilities * 100
                if (
                    pd.notna(cash)
                    and pd.notna(liabilities)
                    and liabilities != 0
                )
                else np.nan
            ),

        })

        # -----------------------------------------
        # CALCULATE OPERATING CASH FLOW MARGIN
        # -----------------------------------------

        # Operating Cash Flow Margin =
        # Operating Cash Flow / Revenue * 100.

        operating_cash_flow = metrics.get(
            "Operating Cash Flow",
            np.nan,
        )

        capex = metrics.get(
            "Capital Expenditures",
            np.nan,
        )

        row["Operating_Cash_Flow_Margin_%"] = (
            operating_cash_flow / revenue * 100
            if (
                pd.notna(operating_cash_flow)
                and pd.notna(revenue)
                and revenue != 0
            )
            else np.nan
        )

        # -----------------------------------------
        # CALCULATE FREE CASH FLOW MARGIN
        # -----------------------------------------

        # Free Cash Flow = Operating Cash Flow - Capital Expenditures.
        # Free Cash Flow Margin = Free Cash Flow / Revenue * 100.
        # SEC payments for capital expenditures are positive amounts.

        row["Free_Cash_Flow_Margin_%"] = (
            (operating_cash_flow - capex) / revenue * 100
            if (
                pd.notna(operating_cash_flow)
                and pd.notna(capex)
                and pd.notna(revenue)
                and revenue != 0
            )
            else np.nan
        )

        integrated_rows.append(row)

    result = pd.DataFrame(
        integrated_rows
    )

    return (
        result
        .reindex(
            columns=list(dict.fromkeys(columns))
        )
        .sort_values(
            ["Ticker", "Fiscal Year"]
        )
        .reset_index(drop=True)
    )


# -----------------------------------------
# 7. LOAD COMPANY FINANCIAL DATA
# -----------------------------------------

def load_company_financial_data(
    ticker: str,
    force_refresh: bool = False,
) -> dict[str, Any]:
    """
    Load structured SEC financial data for one company.

    Reuses cached SEC Company Facts when available.

    Returns:
        company
        raw_financial_df
        financial_df
        status_messages
    """

    ticker = str(ticker).strip().upper()

    company_record = get_company_record(ticker)

    company = {
        "Company_Name": str(
            company_record["Company_Name"]
        ),
        "Ticker": str(
            company_record["Ticker"]
        ).upper().strip(),
        "CIK": str(
            company_record["CIK"]
        ).zfill(10),
    }

    status_messages = []

    facts, facts_status = get_company_facts(
        company,
        force_download=force_refresh,
    )

    status_messages.append(facts_status)

    raw_financial_df = extract_company_annual_records(
        company,
        facts,
    )

    financial_df = build_integrated_financial_data(
        raw_financial_df
    )

    if raw_financial_df.empty:

        status_messages.append(
            "No supported annual USD financial metrics were found "
            "in SEC Company Facts."
        )

    else:

        status_messages.append(
            f"Prepared {len(raw_financial_df):,} financial records."
        )

    return {
        "company": company,
        "raw_financial_df": raw_financial_df,
        "financial_df": financial_df,
        "status_messages": status_messages,
    }


# -----------------------------------------
# 8. FINANCIAL METRIC ALIASES
# -----------------------------------------

FINANCIAL_METRIC_ALIASES = {

    "Revenue": [
        "revenue",
        "sales",
        "net sales",
        "total sales",
        "turnover",
        "top line",
        "top-line",
    ],

    "Net Income": [
        "net income",
        "netincome",
        "net profit",
        "net earnings",
        "earnings after tax",
        "profit after tax",
        "bottom line",
        "bottom-line",
    ],

    "Net Profit Margin": [
        "net profit margin",
        "net-profit-margin",
        "profit margin",
        "net margin",
        "npm",
    ],

    "Gross Profit": [
        "gross profit",
    ],

    "Operating Income": [
        "operating income",
        "operating profit",
        "income from operations",
    ],

    "Operating Profit Margin": [
        "operating profit margin",
        "operating-profit-margin",
        "operating margin",
        "opm",
    ],

    "EBITDA Margin": [
        "ebitda margin",
        "ebitda-margin",
        "ebitda percentage",
        "ebitda margin percentage",
        "ebitda %",
    ],

    "Cost of Revenue": [
        "cost of revenue",
        "cost of sales",
        "cost of goods sold",
        "cogs",
    ],

    "Operating Expenses": [
        "operating expenses",
        "opex",
    ],

    "Research and Development Expense": [
        "research and development",
        "r&d",
        "research development expense",
    ],

    "Selling, General and Administrative Expense": [
        "selling general and administrative",
        "sg&a",
        "sga expense",
    ],

    "Interest Expense": [
        "interest expense",
        "finance costs",
    ],

    "Income Tax Expense": [
        "income tax expense",
        "tax expense",
    ],

    "Depreciation and Amortization": [
        "depreciation and amortization",
        "depreciation & amortization",
        "depreciation amortization",
        "depreciation and amortisation",
        "d&a",
    ],

    "Basic EPS": [
        "basic eps",
        "basic earnings per share",
        "earnings per share basic",
        "basic earning per share",
    ],

    "Diluted EPS": [
        "diluted eps",
        "diluted earnings per share",
        "earnings per share diluted",
        "diluted earning per share",
    ],

    "Total Assets": [
        "total assets",
        "assets",
        "asset base",
    ],

    "Current Assets": [
        "current assets",
    ],

    "Cash and Cash Equivalents": [
        "cash and cash equivalents",
        "cash equivalents",
        "cash balance",
        "cash",
    ],

    "Accounts Receivable": [
        "accounts receivable",
        "receivables",
    ],

    "Inventory": [
        "inventory",
        "inventories",
    ],

    "Property, Plant and Equipment": [
        "property plant and equipment",
        "property and equipment",
        "fixed assets",
        "ppe",
    ],

    "Total Liabilities": [
        "total liabilities",
        "liabilities",
        "total obligations",
    ],

    "Current Liabilities": [
        "current liabilities",
    ],

    "Long-Term Debt": [
        "long term debt",
        "long-term debt",
        "noncurrent debt",
    ],

    "Short-Term Debt": [
        "short term debt",
        "short-term debt",
        "current debt",
    ],

    "Total Debt": [
        "total debt",
        "total borrowings",
        "total interest-bearing debt",
    ],

    "Working Capital": [
        "working capital",
        "net working capital",
    ],

    "Current Ratio": [
        "current ratio",
        "working capital ratio",
    ],

    "Quick Ratio": [
        "quick ratio",
        "acid test ratio",
        "acid-test ratio",
    ],

    "Debt-to-Equity Ratio": [
        "debt to equity ratio",
        "debt-to-equity ratio",
        "debt equity ratio",
        "debt-to-equity",
        "debt equity",
        "D/E ratio",
    ],

    "Return on Equity": [
        "return on equity",
        "return-on-equity",
        "roe",
    ],

    "Return on Assets": [
        "return on assets",
        "return-on-assets",
        "roa",
    ],

    "Stockholders' Equity": [
        "stockholders equity",
        "shareholders equity",
        "total equity",
    ],

    "Retained Earnings": [
        "retained earnings",
    ],

    "Operating Cash Flow": [
        "operating cash flow",
        "cash flow from operations",
        "cash from operations",
        "cash generated from operations",
    ],

    "Investing Cash Flow": [
        "investing cash flow",
        "cash flow from investing",
    ],

    "Financing Cash Flow": [
        "financing cash flow",
        "cash flow from financing",
    ],

    "Capital Expenditures": [
        "capital expenditures",
        "capital expenditure",
        "capex",
        "investment in property plant and equipment",
    ],

    "Dividends Paid": [
        "dividends paid",
        "cash dividends",
    ],

    "Free Cash Flow Margin": [
        "free cash flow margin",
        "free cash-flow margin",
        "fcf margin",
    ],

    "Operating Cash Flow Margin": [
        "operating cash flow margin",
        "operating cash-flow margin",
        "ocf margin",
    ],
}


# -----------------------------------------
# 9. NORMALIZE FINANCIAL QUESTION TEXT
# -----------------------------------------

def _normalize_financial_text(
    value: str,
) -> str:
    """
    Remove spaces and punctuation to simplify metric matching.
    """

    return re.sub(
        r"[^a-z0-9]",
        "",
        str(value).lower(),
    )


# -----------------------------------------
# 10. IDENTIFY REQUESTED METRICS
# -----------------------------------------

def _identify_requested_metrics(
    question: str,
) -> list[str]:
    """
    Identify all supported financial metrics mentioned in a question.
    """

    normalized_question = _normalize_financial_text(
        question
    )

    aliases = [
        (
            metric,
            _normalize_financial_text(alias),
        )

        for metric, metric_aliases
        in FINANCIAL_METRIC_ALIASES.items()

        for alias in metric_aliases
    ]

    matches = []

    for metric, alias in sorted(
        aliases,
        key=lambda item: len(item[1]),
        reverse=True,
    ):

        if not alias or alias not in normalized_question:
            continue

        has_more_specific_match = any(

            len(other_alias) > len(alias)

            and alias in other_alias

            and other_alias in normalized_question

            for _, other_alias in aliases
        )

        if (
            not has_more_specific_match
            and metric not in matches
        ):

            matches.append(metric)

    return matches


# -----------------------------------------
# 11. BUILD FINANCIAL QUESTION CONTEXT
# -----------------------------------------

def build_financial_context(
    financial_df: pd.DataFrame,
    question: str,
) -> tuple[str, str]:
    """
    Select the requested financial metrics and fiscal years.

    Returns:
        Financial context as text
        Question type
    """

    if financial_df.empty:

        return (
            "No structured annual financial metrics are available.",
            "Financial information",
        )

    query = question.casefold()

    # Recognize FY2025, FY 2025 and 2025.
    requested_years = [
        int(value)

        for value in re.findall(
            r"(?<!\d)(20\d{2})(?!\d)",
            question,
        )
    ]

    requested_metrics = _identify_requested_metrics(
        question
    )

    requested_ratios = []

    if any(
        term in query
        for term in [
            "net profit margin",
            "net profit percentage",
            "profit margin",
        ]
    ):

        requested_ratios.append(
            "Net_Profit_Margin_%"
        )

    if any(
        term in query
        for term in [
            "liabilities to assets",
            "liabilities-to-assets",
            "debt to asset",
            "debt-to-asset",
        ]
    ):

        requested_ratios.append(
            "Liabilities_to_Assets_Ratio_%"
        )

    if any(
        term in query
        for term in [
            "cash to liabilities",
            "cash-to-liabilities",
        ]
    ):

        requested_ratios.append(
            "Cash_to_Liabilities_Ratio_%"
        )

    # -----------------------------------------
    # RECOGNIZE FREE CASH FLOW MARGIN
    # -----------------------------------------

    if any(
        term in query
        for term in [
            "free cash flow margin",
            "free cash-flow margin",
            "fcf margin",
        ]
    ):

        requested_ratios.append(
            "Free_Cash_Flow_Margin_%"
        )

    # -----------------------------------------
    # RECOGNIZE OPERATING CASH FLOW MARGIN
    # -----------------------------------------

    if any(
        term in query
        for term in [
            "operating cash flow margin",
            "operating cash-flow margin",
            "ocf margin",
        ]
    ):

        requested_ratios.append(
            "Operating_Cash_Flow_Margin_%"
        )

    # Include ratios identified through the alias matcher,
    # including hyphenated and abbreviated variations.
    if "Free Cash Flow Margin" in requested_metrics:

        requested_ratios.append(
            "Free_Cash_Flow_Margin_%"
        )

    if "Operating Cash Flow Margin" in requested_metrics:

        requested_ratios.append(
            "Operating_Cash_Flow_Margin_%"
        )

    requested_ratios = list(dict.fromkeys(requested_ratios))

    # Identify broad financial-analysis questions.
    broad_question = any(

        term in query

        for term in [
            "overall",
            "financial performance",
            "financial position",
            "financial health",
            "financial analysis",
            "financial summary",
            "financial overview",
            "company overview",
            "company analysis",
            "summarize",
            "summary",
            "all metrics",
            "all financial metrics",
            "key metrics",
            "complete financials",
            "full financials",
            "show me the numbers",
            "financial results",
            "financials",
            "how is the company doing",
            "how did the company do",
            "overall performance",
            "company performance",
            "key figures",
        ]

    )

    if broad_question:

        question_type = "Overall Financial Analysis"

        metric_columns = [
            column

            for column in FINANCIAL_METRIC_COLUMNS.values()

            if column in financial_df.columns
        ]

        metric_columns += [
            "Net_Profit_Margin_%",
            "Free_Cash_Flow_Margin_%",
            "Operating_Cash_Flow_Margin_%",
            "Liabilities_to_Assets_Ratio_%",
            "Cash_to_Liabilities_Ratio_%",
        ]

    else:

        question_type = (
            ", ".join(requested_metrics)
            if requested_metrics
            else "Financial information"
            if requested_ratios
            else "Business and Risk Information"
        )

        metric_columns = [

            FINANCIAL_METRIC_COLUMNS[metric]

            for metric in requested_metrics

            if metric in FINANCIAL_METRIC_COLUMNS

        ] + requested_ratios
    # -----------------------------------------
    # INCLUDE FREE CASH FLOW CALCULATION INPUTS
    # -----------------------------------------

    if any(
        term in query
        for term in [
            "free cash flow",
            "free cash-flow",
            "fcf",
        ]
    ):

        fcf_required_metrics = [
            "Revenue",
            "Operating Cash Flow",
            "Capital Expenditures",
        ]

        for metric in fcf_required_metrics:

            column = FINANCIAL_METRIC_COLUMNS.get(metric)

            if column and column in financial_df.columns:

                metric_columns.append(column)


    # -----------------------------------------
    # INCLUDE EBITDA CALCULATION INPUTS
    # -----------------------------------------

    if any(
        term in query
        for term in [
            "ebitda",
            "ebitda margin",
            "depreciation and amortization",
            "depreciation & amortization",
            "d&a",
        ]
    ):

        ebitda_required_metrics = [
            "Revenue",
            "Operating Income",
            "Depreciation and Amortization",
        ]

        for metric in ebitda_required_metrics:

            column = FINANCIAL_METRIC_COLUMNS.get(metric)

            if column and column in financial_df.columns:

                metric_columns.append(column)

    data = financial_df.copy()

    if requested_years:

        data = data[
            data["Fiscal Year"].isin(requested_years)
        ]

    elif not data.empty:

        latest_year = data["Fiscal Year"].max()

        data = data[
            data["Fiscal Year"] == latest_year
        ]

    available_columns = [
        column

        for column in dict.fromkeys(metric_columns)

        if column in data.columns
    ]

    # Remove rows where all requested metric values are missing.
    if available_columns and not data.empty:

        data = data.dropna(
            subset=available_columns,
            how="all",
        )

    selected_columns = [

        column

        for column in [
            "Company_Name",
            "Ticker",
            "Fiscal Year",
            *available_columns,
        ]

        if column in data.columns

    ]

    if selected_columns and available_columns and not data.empty:

        context = data[
            selected_columns
        ].to_string(index=False)

    elif requested_metrics or requested_ratios:

        requested_names = (
            requested_metrics + requested_ratios
        )

        context = (
            "No reported values are available for: "
            + ", ".join(requested_names)
            + ". Do not estimate, calculate using substitute metrics, "
              "or invent missing financial values."
        )

    else:

        context = (
            "No catalogued structured metric was identified. "
            "Use SEC filing passages for qualitative questions."
        )

    return context, question_type