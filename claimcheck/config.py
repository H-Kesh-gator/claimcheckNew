"""Settings, read from environment variables or a local .env file."""

import os
from dataclasses import dataclass
from pathlib import Path


def _load_dotenv(path: Path = Path(".env")) -> None:
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip().strip("\"'"))


@dataclass(frozen=True)
class Settings:
    db_path: str = "claimcheck.db"
    llm_base_url: str = "https://api.openai.com/v1"
    llm_api_key: str = ""
    llm_model: str = ""  # empty: use the rule-based baseline, no LLM needed
    embed_model: str = ""  # empty: use the built-in hashing embedder
    max_steps: int = 6
    max_parallel_claims: int = 4
    request_timeout_s: float = 180.0

    @classmethod
    def from_env(cls) -> "Settings":
        _load_dotenv()
        env = os.environ.get
        return cls(
            db_path=env("CLAIMCHECK_DB", cls.db_path),
            llm_base_url=env("LLM_BASE_URL", cls.llm_base_url),
            llm_api_key=env("LLM_API_KEY", ""),
            llm_model=env("LLM_MODEL", ""),
            embed_model=env("EMBED_MODEL", ""),
            max_steps=int(env("MAX_STEPS", str(cls.max_steps))),
            max_parallel_claims=int(env("MAX_PARALLEL_CLAIMS", str(cls.max_parallel_claims))),
            request_timeout_s=float(env("REQUEST_TIMEOUT_S", str(cls.request_timeout_s))),
        )
