# FinSight AI – AI-Powered Financial Analysis & Intelligence Platform

## 1. Project Overview

FinSight AI is an AI-powered financial analysis platform that helps users understand a company's financial performance, compare companies, and explore financial risks.

The application uses financial data and annual reports collected from SEC EDGAR. It combines traditional financial analysis with Generative AI and Retrieval-Augmented Generation (RAG) to provide meaningful financial insights.

Users can select a company, explore its financial information, compare it with another company, and ask questions about its financial reports using a simple interface.

## 2. Problem Statement

Understanding a company's financial performance is not always easy.

Investors, students, researchers, and financial analysts often need to go through large financial reports to find important information.

Some common challenges are:

- Financial reports contain large amounts of information.
- Finding specific financial details takes time.
- Comparing two companies manually can be difficult.
- Understanding financial ratios and business risks requires financial knowledge.
- Traditional financial dashboards mainly display numbers and charts but may not explain what those numbers mean.
- Finding answers from annual reports requires reading and analysing multiple sections.

Because of these challenges, users need a simple platform that can collect financial information, analyse it, and provide useful insights in one place.

## 3. Project Objectives

The main objective of FinSight AI is to simplify financial research using AI and financial data.

The platform aims to:

- Collect company financial data from SEC EDGAR.
- Display important financial metrics and historical trends.
- Analyse financial ratios and company performance.
- Compare two companies using their financial information.
- Identify important financial and business risks.
- Allow users to ask questions about company annual reports.
- Generate answers using relevant financial information and AI.

## 4. Key Features

### 4.1 Financial Intelligence Dashboard

- Displays the selected company's financial overview.
- Shows Revenue, Net Income, Gross Profit and Operating Income.
- Displays financial performance charts.
- Shows profitability and balance-sheet information.
- Provides a table of recent annual financial records.

### 4.2 Company Research

- Allows users to search for companies using their name or ticker.
- Retrieves company financial information from SEC EDGAR.
- Prepares and stores company annual filing information.
- Reuses previously saved financial data and indexed filing content when available.

### 4.3 Financial Analysis

- Displays financial metrics across different fiscal years.
- Provides historical financial performance charts.
- Calculates important financial ratios.
- Explains the meaning of financial ratios.
- Displays financial information in tabular format.

### 4.4 Company Comparison

- Allows users to compare two companies.
- Compares Revenue, Net Income, Gross Profit and Operating Income.
- Analyses profitability ratios.
- Compares balance-sheet strength and debt.
- Reviews cash flow and shareholder returns.
- Generates AI-based comparison insights.

### 4.5 Risk Analysis

- Retrieves risk-related information from company SEC annual filings.
- Identifies important business and financial risks.
- Groups risks into different categories.
- Explains the possible business impact of each risk.
- Provides a summary of the company's major risk areas.

### 4.6 AI Financial Assistant

- Allows users to ask questions in natural language.
- Identifies the company mentioned in the question.
- Retrieves relevant information from the company's SEC filings.
- Uses structured financial data when required.
- Generates answers using the Groq LLM.
- Displays the source filing used for the answer.

## 5. Technologies Used

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| Streamlit | Frontend application |
| FastAPI | Backend API development |
| SEC EDGAR | Company financial data and annual filings |
| Pandas | Financial data processing |
| ChromaDB | Vector database for storing and retrieving filing information |
| Jina AI Embeddings | Converts filing text into vector embeddings |
| Groq API | Large Language Model response generation |
| OpenAI SDK | API client for compatible model services |
| Plotly | Financial charts and visualisations |
| Git and GitHub | Version control and project management |
| Render | Backend deployment |

## 6. How the Project Works

FinSight AI follows a simple workflow:

1. The user selects a company or enters a financial question.
2. The backend identifies the company and retrieves its financial information.
3. Financial data is collected from SEC EDGAR Company Facts.
4. Annual filing documents are processed and divided into smaller text chunks.
5. Jina AI generates embeddings for the filing text.
6. The embeddings and corresponding text are stored in ChromaDB.
7. When a user asks a question, the system converts the question into an embedding.
8. ChromaDB retrieves relevant filing information.
9. The retrieved information and available structured financial data are passed to the Groq LLM.
10. The LLM generates a clear answer based on the available information.
11. The result is displayed in the Streamlit application.

## 7. Financial Data Availability and Missing Values

While analysing company financial data, some metrics may not be available for every company or fiscal year. This can happen for different reasons.

FinSight AI considers three possible reasons for missing financial values.

### 7.1 Not Reported

Sometimes a company does not report a particular financial metric in its annual filing.

**Example:** A company may not separately disclose a specific expense or financial indicator.

**How FinSight AI handles it:** The value is displayed as N/A because the information is not available in the reported data.

### 7.2 Not Applicable

Some financial metrics may not meaningfully apply to a particular company or business situation.

**Example:** Certain industry-specific financial indicators may not be relevant to companies operating in other industries.

**How FinSight AI handles it:** The value is displayed as N/A, with an explanation where appropriate.

### 7.3 Data Extraction Issue

Sometimes a company reports a financial value in its SEC filing, but the backend may fail to identify or extract it correctly.

This can happen because of differences in reporting formats, XBRL tags, or financial statement structures.

**How FinSight AI handles it:** The extraction logic needs to be reviewed and improved so that the reported value can be captured correctly. Such cases should not be treated as genuinely unreported values.

### Why This Matters

Displaying N/A does not always mean that a company has no financial value for that metric.

Understanding the difference between unreported data, non-applicable metrics and extraction issues helps users interpret financial information more accurately.

The goal is to improve data quality and avoid presenting missing or incorrectly extracted values as actual financial results.

## 8. RAG Architecture

FinSight AI uses Retrieval-Augmented Generation (RAG) to answer questions from company annual reports.

The RAG workflow contains three main stages.

### 8.1 Document Processing

Annual reports are collected from SEC EDGAR, extracted, and divided into smaller text chunks.

### 8.2 Embedding and Retrieval

Jina AI converts the text chunks into numerical vectors. ChromaDB stores these vectors and retrieves relevant information when a user asks a question.

### 8.3 Answer Generation

The retrieved information is sent to the Groq LLM, which generates a natural-language answer based on the available context.

This approach helps the application answer questions using company-specific financial documents instead of depending only on general AI knowledge.

## 9. Advantages of FinSight AI

- **Saves Time:** Users can find financial information without manually searching through large annual reports.
- **Easy to Understand:** Financial metrics and ratios are presented in a simple format.
- **Historical Analysis:** Users can explore financial performance across multiple fiscal years.
- **Company Comparison:** Two companies can be compared using important financial indicators.
- **Risk Identification:** Users can explore business, financial, operational and regulatory risks.
- **AI-Powered Research:** Users can ask questions in natural language.
- **Source-Based Answers:** The AI assistant retrieves relevant information from SEC filings and displays source filing names.
- **Reusable Data:** Previously prepared company data and indexed filing chunks can be reused.
- **Integrated Platform:** Financial analysis, company comparison, risk analysis and AI assistance are available in one application.
- **Better Data Transparency:** The platform recognises that missing financial values can have different reasons, including reporting limitations and extraction issues.

## 10. Challenges Faced During Development

During development, I faced several technical challenges:

- Integrating the Streamlit frontend with the FastAPI backend.
- Collecting and processing large SEC annual filing documents.
- Managing memory limitations during document processing and embedding generation.
- Handling API rate limits from the embedding provider.
- Storing and retrieving filing information efficiently using ChromaDB.
- Deploying the backend within the resource limits of Render's free instance.
- Maintaining the existing Groq LLM integration while changing the embedding provider.

These challenges helped me understand API integration, memory optimisation, vector databases, RAG implementation and cloud deployment.

## 11. What We Solved

FinSight AI brings financial information and AI-based analysis together in one platform.

Through this project, we addressed the main problems of manual financial research:

- Reduced the need to manually search through lengthy financial reports.
- Automated the collection and processing of company financial information.
- Made historical financial analysis easier through charts and tables.
- Simplified company-to-company financial comparison.
- Organised important risk disclosures into understandable categories.
- Enabled users to ask questions directly about company annual reports.
- Implemented a RAG pipeline to retrieve relevant information before generating AI answers.
- Optimised embedding generation to work within the available deployment resources.
- Improved the handling and understanding of missing financial values.
- Successfully deployed the backend and tested the major application modules.

## 12. Future Improvements

Some possible improvements for future versions include:

- Supporting more companies and financial markets.
- Adding quarterly financial analysis.
- Improving financial forecasting.
- Adding more advanced risk-scoring methods.
- Providing downloadable financial reports.
- Improving source-level citations and verification.
- Adding more interactive financial visualisations.
- Improving the detection and reporting of financial data extraction issues.

## 13. Project Outcome

FinSight AI demonstrates how Artificial Intelligence, financial data processing, vector databases and Retrieval-Augmented Generation can be combined to simplify financial research.

The application successfully integrates financial analysis, company comparison, risk intelligence and an AI financial assistant into one platform.

The project also demonstrates practical experience in Python development, API integration, data extraction, embedding generation, vector database management, Generative AI and cloud deployment.

**The main goal of this project is simple: Make financial information easier to find, understand, compare and analyse using AI.**

---

**Developed as a practical AI and Generative AI project.**