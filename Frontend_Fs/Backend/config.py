
import os
from dotenv import load_dotenv

load_dotenv()

# API Keys
GROQ_API_KEY = (os.getenv("GROQ_API_KEY") or "").strip()
OPENROUTER_API_KEY = (os.getenv("OPENROUTER_API_KEY") or "").strip()

# Select LLM provider
if GROQ_API_KEY:

    LLM_API_KEY = GROQ_API_KEY

    LLM_BASE_URL = os.getenv(
        "LLM_BASE_URL",
        "https://api.groq.com/openai/v1"
    )

    DEFAULT_LLM_MODEL = "openai/gpt-oss-120b"

elif OPENROUTER_API_KEY:

    LLM_API_KEY = OPENROUTER_API_KEY

    LLM_BASE_URL = os.getenv(
        "LLM_BASE_URL",
        "https://openrouter.ai/api/v1"
    )

    DEFAULT_LLM_MODEL = "openai/gpt-oss-120b:free"

else:

    LLM_API_KEY = None
    LLM_BASE_URL = None
    DEFAULT_LLM_MODEL = "openai/gpt-oss-120b"


# Final model selection
LLM_MODEL = (
    os.getenv("LLM_MODEL")
    or os.getenv("OPENROUTER_MODEL")
    or os.getenv("GROQ_MODEL")
    or DEFAULT_LLM_MODEL
)
