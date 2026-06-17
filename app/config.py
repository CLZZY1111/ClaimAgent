"""集中配置。用 pydantic-settings 从 .env 读取，类型安全。"""

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    dashscope_api_key: str = ""
    dashscope_api_base: str = "https://dashscope.aliyuncs.com/compatible-mode/v1"
    llm_model: str = "qwen-plus"
    embedding_model: str = "text-embedding-v4"

    # 低于此置信度 -> 强制转人工，不允许低置信自动赔付
    confidence_escalate_threshold: float = 0.65

    policies_path: str = "data/policies.json"
    ledger_db: str = "ledger.db"


settings = Settings()
