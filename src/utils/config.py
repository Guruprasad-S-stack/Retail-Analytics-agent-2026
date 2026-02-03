"""
Configuration Management
Loads environment variables and application settings
"""

import os
from pathlib import Path
from typing import Optional
from pydantic_settings import BaseSettings
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

class Settings(BaseSettings):
    """Application settings loaded from environment variables"""
    
    # API Keys
    openai_api_key: str = os.getenv("OPENAI_API_KEY", "")
    anthropic_api_key: Optional[str] = os.getenv("ANTHROPIC_API_KEY", None)
    gemini_api_key: str = os.getenv("GEMINI_API_KEY", "")
    
    # Paths
    database_path: str = os.getenv("DATABASE_PATH", "./data/returns.db")
    vector_store_path: str = os.getenv("VECTOR_STORE_PATH", "./data/vector_store")
    data_csv_path: str = "./data/sample.csv"
    reports_path: str = "./reports"
    
    # LLM Configuration
    llm_model: str = os.getenv("LLM_MODEL", "gpt-4o-mini")
    llm_temperature: float = float(os.getenv("LLM_TEMPERATURE", "0"))
    max_tokens: int = int(os.getenv("MAX_TOKENS", "2000"))
    
    # Gemini Configuration
    gemini_model: str = os.getenv("GEMINI_MODEL", "models/gemini-2.5-flash")
    gemini_temperature: float = float(os.getenv("GEMINI_TEMPERATURE", "0"))
    gemini_max_tokens: int = int(os.getenv("GEMINI_MAX_TOKENS", "2000"))
    use_gemini: bool = os.getenv("USE_GEMINI", "true").lower() == "true"
    
    # Security Settings
    enable_pii_detection: bool = os.getenv("ENABLE_PII_DETECTION", "true").lower() == "true"
    enable_prompt_injection_detection: bool = os.getenv("ENABLE_PROMPT_INJECTION_DETECTION", "true").lower() == "true"
    max_conversation_turns: int = int(os.getenv("MAX_CONVERSATION_TURNS", "20"))
    
    # Application Settings
    app_title: str = os.getenv("APP_TITLE", "Returns & Warranty Intelligence Platform")
    app_port: int = int(os.getenv("APP_PORT", "8501"))
    debug_mode: bool = os.getenv("DEBUG_MODE", "false").lower() == "true"
    
    class Config:
        env_file = ".env"
        extra = "allow"
    
    def ensure_directories(self):
        """Create necessary directories if they don't exist"""
        Path(self.database_path).parent.mkdir(parents=True, exist_ok=True)
        Path(self.vector_store_path).mkdir(parents=True, exist_ok=True)
        Path(self.reports_path).mkdir(parents=True, exist_ok=True)


# Global settings instance
settings = Settings()
settings.ensure_directories()
