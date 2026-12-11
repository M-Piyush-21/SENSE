"""Environment-based configuration for the SENSE FastAPI backend."""

from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict


PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent


class Settings(BaseSettings):
    """Application settings loaded from environment variables or .env file."""

    sense_env: str = "development"
    sense_api_host: str = "0.0.0.0"
    sense_api_port: int = 8000
    sense_cors_origins: str = "http://localhost:5173,http://127.0.0.1:5173"
    sense_artifacts_dir: str = "artifacts"
    sense_dataset_dir: str = "occupancy+detection"
    sense_vacancy_delay_seconds: int = 300
    sense_ac_min_restart_seconds: int = 300

    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    @property
    def cors_origins_list(self) -> list[str]:
        return [o.strip() for o in self.sense_cors_origins.split(",") if o.strip()]

    @property
    def artifacts_path(self) -> Path:
        p = Path(self.sense_artifacts_dir)
        return p if p.is_absolute() else PROJECT_ROOT / p

    @property
    def dataset_path(self) -> Path:
        p = Path(self.sense_dataset_dir)
        return p if p.is_absolute() else PROJECT_ROOT / p


settings = Settings()

