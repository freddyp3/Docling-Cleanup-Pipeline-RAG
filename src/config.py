"""Settings of the cascade and the workers, from environment variables or the .env file in the repo root.

A variable in the environment wins over the same one in .env. The plain pipeline (python -m src.pipeline --file) needs none
of this. Copy .env.example to .env and replace the placeholders. A value that still says `changeme` counts as not set,
so a forgotten placeholder is a clear message, not a connection to nowhere. .env is never committed.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass, field, fields
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
PLACEHOLDER = "changeme"
TRUE, FALSE = {"1", "true", "yes", "on"}, {"0", "false", "no", "off"}


@dataclass(frozen=True)
class Settings:
    """repr() shows no URL and no key, so settings can be logged."""

    database_url: str | None = field(default=None, repr=False)
    redis_url: str | None = field(default=None, repr=False)

    # Cascade, tier 2: a small vision model on this machine, served by Ollama.
    vlm_enabled: bool = True
    vlm_url: str = field(default="http://localhost:11434", repr=False)
    vlm_model: str = "qwen2.5vl:3b"
    vlm_timeout_s: float = 60.0
    vlm_min_conf: float = 0.8  # below this, the question goes on to the frontier model

    # Cascade, tier 3: a frontier model. Off unless switched on, because it sends pictures from the reports to another company.
    frontier_enabled: bool = False
    frontier_model: str = "claude-opus-5-5"
    frontier_timeout_s: float = 120.0
    frontier_min_conf: float = 0.5  # below this, nobody is sure: the picture stays
    anthropic_api_key: str | None = field(default=None, repr=False)

    # Workers
    lease_s: float = 300.0  # a worker that gives no sign of life for this long has lost its document
    max_attempts: int = 3  # after this many tries a document is marked failed and left alone

    @classmethod
    def load(cls, env: Mapping[str, str] | None = None, env_file: Path | None = REPO / ".env") -> Settings:
        """env: instead of os.environ (for tests). env_file: None reads no file."""
        values: dict[str, str | None] = {}
        if env_file is not None and env_file.is_file():
            from dotenv import dotenv_values  # only needed if there is a file

            values.update(dotenv_values(env_file, interpolate=False))
        values.update(os.environ if env is None else env)
        kwargs = {}
        for f in fields(cls):
            raw = (values.get(f.name.upper()) or "").strip()
            if raw and PLACEHOLDER not in raw.lower():
                kwargs[f.name] = _parse(f.name.upper(), raw, f.type)
        settings = cls(**kwargs)
        settings._check()
        return settings

    def _check(self) -> None:
        for name in ("vlm_min_conf", "frontier_min_conf"):
            if not 0 <= getattr(self, name) <= 1:
                raise SystemExit(f"{name.upper()} must be between 0 and 1")
        for name in ("vlm_timeout_s", "frontier_timeout_s", "lease_s", "max_attempts"):
            if not 0 < getattr(self, name) < float("inf"):
                raise SystemExit(f"{name.upper()} must be more than 0")

    def need(self, name: str) -> str:
        """The value of database_url or redis_url, or a message that says what to fill in."""
        value = getattr(self, name)
        if not value:
            raise SystemExit(f"{name.upper()} is not set: copy .env.example to .env and replace the placeholder")
        return value


def _parse(name: str, raw: str, kind: str):
    """The messages name the variable but never show its value: it may be a password."""
    if kind == "bool":
        if raw.lower() in TRUE | FALSE:
            return raw.lower() in TRUE
        raise SystemExit(f"{name} must be true or false")
    if kind in ("int", "float"):
        try:
            return int(raw) if kind == "int" else float(raw)
        except ValueError:
            raise SystemExit(f"{name} must be a number") from None
    return raw
