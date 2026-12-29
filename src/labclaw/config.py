"""Layered configuration management and Git-style workspace discovery for labclaw."""

from __future__ import annotations

import os
import tomllib
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from labclaw.errors import ConfigError, WorkspaceNotFoundError

STATE_DIR_NAME = ".labclaw"
CONFIG_FILE_NAME = "config.toml"
DB_FILE_NAME = "state.db"
GLOBAL_CONFIG_PATH = Path.home() / ".config" / "labclaw" / "config.toml"


class LLMModelConfig(BaseModel):
    """Configuration for a BYOK model endpoint (never stores raw API keys)."""

    provider: Literal["openai_compat", "anthropic"] = "openai_compat"
    model: str = "gpt-4o-mini"
    base_url: str | None = None
    api_key_env: str = "OPENAI_API_KEY"
    timeout_seconds: float = 240.0
    max_retries: int = 3
    temperature: float = 0.2
    max_tokens: int | None = None
    stream: bool = False
    extra_body: dict[str, Any] = Field(default_factory=dict)

    def resolve_api_key(self) -> str:
        """Resolve the API key from the configured environment variable."""
        key = os.environ.get(self.api_key_env)
        if key:
            return key
        # Allow local OpenAI-compatible servers (e.g., Ollama / vLLM) without real keys
        if self.provider == "openai_compat" and self.base_url and (
            "localhost" in self.base_url or "127.0.0.1" in self.base_url
        ):
            return os.environ.get("LABCLAW_API_KEY", "local-no-key")
        raise ConfigError(
            f"Missing API key in environment variable '{self.api_key_env}' "
            f"for provider '{self.provider}' (model '{self.model}').\n"
            f"Next step: run `export {self.api_key_env}=\"<your-api-key>\"` and retry "
            "(or use zero-cost mode: `labclaw weekly .`, `labclaw demo`, or `labclaw lit \"<query>\" --no-llm`)."
        )

    def resolved_base_url(self) -> str:
        """Return explicit or default base URL for the provider."""
        if self.base_url:
            return self.base_url.rstrip("/")
        if self.provider == "anthropic":
            return "https://api.anthropic.com"
        return "https://api.openai.com/v1"


class PricingOverride(BaseModel):
    """User-specified USD per 1M token prices for custom or private models."""

    input_per_1m: float = Field(ge=0.0)
    output_per_1m: float = Field(ge=0.0)
    cached_input_per_1m: float | None = Field(default=None, ge=0.0)


class LiteratureConfig(BaseModel):
    """Settings for OpenAlex / arXiv retrieval, full-text reading, and citation guard."""

    openalex_mailto: str | None = None
    openalex_api_key_env: str = "OPENALEX_API_KEY"
    default_top_k: int = Field(default=5, ge=1, le=50)
    max_fulltext_chars: int = Field(default=24000, ge=2000)
    require_verified_citations: bool = True


class ExecutionConfig(BaseModel):
    """Settings for Docker-free local execution and detached SSH remote execution."""

    python_bin: str | None = None
    timeout_seconds: int = Field(default=300, ge=5)
    auto_approve: bool = False
    default_ssh_host: str | None = None
    remote_base_dir: str = "~/.labclaw_jobs"
    ssh_poll_interval_seconds: int = Field(default=10, ge=1)


class PPTConfig(BaseModel):
    """Settings for weekly academic group-meeting PPTX generation."""

    default_days: int = Field(default=7, ge=1, le=365)
    default_lang: Literal["zh", "en"] = "zh"
    theme: str = "academic_blue"
    author: str = ""
    lab_name: str = ""
    template_path: str | None = None
    logo_path: str | None = None


class ProjectConfig(BaseModel):
    """Top-level labclaw project configuration."""

    project_name: str = "Untitled Research"
    default_max_budget_usd: float = Field(default=2.0, gt=0.0)
    default_max_steps: int = Field(default=40, ge=1)
    strong_model: LLMModelConfig = Field(default_factory=LLMModelConfig)
    fast_model: LLMModelConfig | None = None
    pricing_overrides: dict[str, PricingOverride] = Field(default_factory=dict)
    literature: LiteratureConfig = Field(default_factory=LiteratureConfig)
    execution: ExecutionConfig = Field(default_factory=ExecutionConfig)
    ppt: PPTConfig = Field(default_factory=PPTConfig)

    def get_fast_model(self) -> LLMModelConfig:
        """Return fast_model if configured, otherwise reuse strong_model."""
        return self.fast_model or self.strong_model


class WorkspacePaths:
    """Resolved canonical paths for an initialized labclaw project directory."""

    def __init__(self, root: Path) -> None:
        self.root = root.resolve()
        self.state_dir = self.root / STATE_DIR_NAME
        self.config_path = self.state_dir / CONFIG_FILE_NAME
        self.db_path = self.state_dir / DB_FILE_NAME
        self.venv_dir = self.state_dir / "venv"
        self.logs_dir = self.state_dir / "logs"
        self.papers_dir = self.root / "papers"
        self.pdfs_dir = self.papers_dir / "pdfs"
        self.bibtex_path = self.papers_dir / "library.bib"
        self.digest_path = self.papers_dir / "digest.md"
        self.experiments_dir = self.root / "experiments"
        self.reports_dir = self.root / "reports"

    def ensure_dirs(self) -> None:
        """Create standard workspace directories if missing."""
        for directory in (
            self.state_dir,
            self.logs_dir,
            self.papers_dir,
            self.pdfs_dir,
            self.experiments_dir,
            self.reports_dir,
        ):
            directory.mkdir(parents=True, exist_ok=True)


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for key, val in override.items():
        if isinstance(val, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], val)
        else:
            merged[key] = val
    return merged


def _load_toml_if_exists(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        with path.open("rb") as fh:
            return tomllib.load(fh)
    except Exception as exc:
        raise ConfigError(f"Failed to parse TOML config at {path}: {exc}") from exc


def _apply_env_overrides(data: dict[str, Any]) -> dict[str, Any]:
    """Allow lightweight environment overrides for CI/CLI convenience."""
    strong = dict(data.get("strong_model", {}))
    if env_provider := os.environ.get("LABCLAW_PROVIDER"):
        strong["provider"] = env_provider
    if env_model := os.environ.get("LABCLAW_MODEL"):
        strong["model"] = env_model
    if env_base_url := os.environ.get("LABCLAW_BASE_URL"):
        strong["base_url"] = env_base_url
    if env_key_env := os.environ.get("LABCLAW_API_KEY_ENV"):
        strong["api_key_env"] = env_key_env
    if strong:
        data["strong_model"] = strong

    lit = dict(data.get("literature", {}))
    if env_mailto := os.environ.get("LABCLAW_OPENALEX_MAILTO"):
        lit["openalex_mailto"] = env_mailto
    if lit:
        data["literature"] = lit
    return data


def find_workspace_root(start: Path | None = None) -> Path:
    """Walk upward from `start` (default cwd) to locate a `.labclaw` workspace."""
    current = (start or Path.cwd()).resolve()
    for candidate in (current, *current.parents):
        state_dir = candidate / STATE_DIR_NAME
        if state_dir.is_dir() and (
            (state_dir / DB_FILE_NAME).exists() or (state_dir / CONFIG_FILE_NAME).exists()
        ):
            return candidate
    raise WorkspaceNotFoundError(
        f"No labclaw workspace found in '{current}' or parent directories.\n"
        "Next step: want a group-meeting PPT directly from this folder with zero setup? "
        "Run `labclaw weekly . --lang zh`. "
        "Starting a managed multi-phase study here? Run `labclaw init` first."
    )


def load_config(
    workspace_root: Path | None = None,
    *,
    global_config_path: Path | None = None,
) -> ProjectConfig:
    """Load merged configuration: defaults <- global config <- project config <- env vars."""
    merged: dict[str, Any] = {}
    gpath = global_config_path or GLOBAL_CONFIG_PATH
    merged = _deep_merge(merged, _load_toml_if_exists(gpath))
    if workspace_root is not None:
        project_cfg = workspace_root / STATE_DIR_NAME / CONFIG_FILE_NAME
        merged = _deep_merge(merged, _load_toml_if_exists(project_cfg))
    merged = _apply_env_overrides(merged)
    try:
        return ProjectConfig.model_validate(merged)
    except Exception as exc:
        raise ConfigError(f"Invalid labclaw configuration: {exc}") from exc


def render_default_config_toml(
    project_name: str,
    *,
    provider: str = "openai_compat",
    model: str = "gpt-4o-mini",
    api_key_env: str = "OPENAI_API_KEY",
    base_url: str | None = None,
    ssh_host: str | None = None,
    author: str = "",
    lab_name: str = "",
    stream: bool = True,
    max_tokens: int | None = 8192,
    extra_body: dict[str, Any] | None = None,
) -> str:
    """Render a clean, human-editable .labclaw/config.toml without any secrets."""
    base_url_line = f'base_url = "{base_url}"\n' if base_url else '# base_url = "https://api.deepseek.com/v1"\n'
    ssh_line = f'default_ssh_host = "{ssh_host}"\n' if ssh_host else '# default_ssh_host = "lab-gpu"\n'
    max_tok_line = f"max_tokens = {max_tokens}\n" if max_tokens is not None else ""
    extra_line = ""
    if extra_body:
        pairs = []
        for k, v in extra_body.items():
            if isinstance(v, bool):
                pairs.append(f'{k} = {"true" if v else "false"}')
            elif isinstance(v, (int, float)):
                pairs.append(f"{k} = {v}")
            else:
                safe_v = str(v).replace('"', '\\"')
                pairs.append(f'{k} = "{safe_v}"')
        extra_line = f"extra_body = {{ {', '.join(pairs)} }}\n"

    safe_name = project_name.replace('"', '\\"')
    safe_author = author.replace('"', '\\"')
    safe_lab = lab_name.replace('"', '\\"')
    return (
        "# labclaw project configuration (never store raw API keys here)\n"
        f'project_name = "{safe_name}"\n'
        "default_max_budget_usd = 2.0\n"
        "default_max_steps = 40\n\n"
        "[strong_model]\n"
        f'provider = "{provider}"\n'
        f'model = "{model}"\n'
        f"{base_url_line}"
        f'api_key_env = "{api_key_env}"\n'
        "timeout_seconds = 240.0\n"
        "max_retries = 3\n"
        f"stream = {'true' if stream else 'false'}\n"
        f"{max_tok_line}"
        f"{extra_line}\n"
        "[literature]\n"
        '# openalex_mailto = "you@university.edu"\n'
        '# openalex_api_key_env = "OPENALEX_API_KEY"\n'
        "default_top_k = 5\n"
        "max_fulltext_chars = 24000\n"
        "require_verified_citations = true\n\n"
        "[execution]\n"
        "timeout_seconds = 300\n"
        "auto_approve = false\n"
        f"{ssh_line}"
        'remote_base_dir = "~/.labclaw_jobs"\n'
        "ssh_poll_interval_seconds = 10\n\n"
        "[ppt]\n"
        "default_days = 7\n"
        'default_lang = "zh"\n'
        'theme = "academic_blue"\n'
        f'author = "{safe_author}"\n'
        f'lab_name = "{safe_lab}"\n'
    )


MODEL_PRESETS: dict[str, dict[str, Any]] = {
    "openai": {
        "provider": "openai_compat",
        "model": "gpt-4o-mini",
        "base_url": None,
        "api_key_env": "OPENAI_API_KEY",
        "stream": True,
        "max_tokens": 8192,
        "extra_body": {},
    },
    "deepseek": {
        "provider": "openai_compat",
        "model": "deepseek-chat",
        "base_url": "https://api.deepseek.com/v1",
        "api_key_env": "DEEPSEEK_API_KEY",
        "stream": True,
        "max_tokens": 8192,
        "extra_body": {},
    },
    "glm": {
        "provider": "openai_compat",
        "model": "glm-5.3-flash",
        "base_url": "https://open.bigmodel.cn/api/paas/v4",
        "api_key_env": "ZHIPU_API_KEY",
        "stream": True,
        "max_tokens": 8192,
        "extra_body": {"reasoning_effort": "low"},
    },
    "claude": {
        "provider": "anthropic",
        "model": "claude-sonnet-4-20250514",
        "base_url": None,
        "api_key_env": "ANTHROPIC_API_KEY",
        "stream": False,
        "max_tokens": 8192,
        "extra_body": {},
    },
    "gemini": {
        "provider": "openai_compat",
        "model": "gemini-2.5-flash",
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai",
        "api_key_env": "GEMINI_API_KEY",
        "stream": True,
        "max_tokens": 8192,
        "extra_body": {},
    },
    "qwen": {
        "provider": "openai_compat",
        "model": "qwen-plus",
        "base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1",
        "api_key_env": "DASHSCOPE_API_KEY",
        "stream": True,
        "max_tokens": 8192,
        "extra_body": {},
    },
    "openrouter": {
        "provider": "openai_compat",
        "model": "deepseek/deepseek-chat",
        "base_url": "https://openrouter.ai/api/v1",
        "api_key_env": "OPENROUTER_API_KEY",
        "stream": True,
        "max_tokens": 8192,
        "extra_body": {},
    },
    "ollama": {
        "provider": "openai_compat",
        "model": "qwen2.5:14b",
        "base_url": "http://localhost:11434/v1",
        "api_key_env": "OLLAMA_API_KEY",
        "stream": True,
        "max_tokens": 8192,
        "extra_body": {},
    },
}
