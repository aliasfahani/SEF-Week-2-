import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv


load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
PROMPTS_DIR = Path(__file__).resolve().parent / "prompts"


@dataclass
class Settings:
    gemini_api_key: str
    gemini_model_name: str
    host: str
    port: int


def get_settings() -> Settings:
    return Settings(
        gemini_api_key=os.getenv("GEMINI_API_KEY", ""),
        gemini_model_name=os.getenv("GEMINI_MODEL_NAME", "gemini-1.5-flash"),
        host=os.getenv("HOST", "0.0.0.0"),
        port=int(os.getenv("PORT", "8000")),
    )
