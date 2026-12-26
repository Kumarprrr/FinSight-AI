
from fastapi import FastAPI

from routes.chatbot import router as chatbot_router
from routes.company import router as company_router
from routes.risk import router as risk_router
from routes.comparison import router as comparison_router
from routes.financial import router as financial_router


app = FastAPI(
    title="FinSight AI API",
    description="Backend API for FinSight AI",
    version="1.0.0"
)


# -----------------------------------------
# REGISTER API ROUTERS
# -----------------------------------------

app.include_router(chatbot_router)
app.include_router(company_router)
app.include_router(risk_router)
app.include_router(comparison_router)
app.include_router(financial_router)


# -----------------------------------------
# HOME ENDPOINT
# -----------------------------------------

@app.get("/")
def home():

    return {
        "message": "Welcome to FinSight AI Backend",
        "status": "success"
    }
