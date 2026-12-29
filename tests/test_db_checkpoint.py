"""Phase 0 tests: config layering, workspace init, SQLite WAL, schema migrations, and repo CRUD."""

from __future__ import annotations

from pathlib import Path

import pytest
from typer.testing import CliRunner

from labclaw import __version__
from labclaw.cli import app
from labclaw.config import WorkspacePaths, find_workspace_root, load_config
from labclaw.db import Database, Repository
from labclaw.errors import WorkspaceNotFoundError

runner = CliRunner()


def test_cli_version_flag() -> None:
    result = runner.invoke(app, ["--version"])
    assert result.exit_code == 0, result.output
    assert f"labclaw {__version__}" in result.output


def test_cli_init_and_workspace_discovery(tmp_path: Path) -> None:
    project_dir = tmp_path / "my_study"
    result = runner.invoke(app, ["init", str(project_dir), "--name", "KV Cache Study"])
    assert result.exit_code == 0, result.output

    paths = WorkspacePaths(project_dir)
    assert paths.config_path.is_file()
    assert paths.db_path.is_file()
    assert paths.papers_dir.is_dir()
    assert paths.pdfs_dir.is_dir()
    assert paths.experiments_dir.is_dir()
    assert paths.reports_dir.is_dir()

    # Discovery works from nested subdirectories like git
    nested = paths.experiments_dir / "exp_001"
    nested.mkdir(parents=True)
    assert find_workspace_root(nested) == project_dir.resolve()

    cfg = load_config(project_dir)
    assert cfg.project_name == "KV Cache Study"
    assert cfg.default_max_budget_usd == 2.0


def test_cli_init_presets_roundtrip(tmp_path: Path) -> None:
    glm_dir = tmp_path / "glm_proj"
    res = runner.invoke(app, ["init", str(glm_dir), "--preset", "glm", "--name", "GLM Study"])
    assert res.exit_code == 0, res.output
    cfg_glm = load_config(glm_dir)
    assert cfg_glm.strong_model.model == "glm-5.3-flash"
    assert cfg_glm.strong_model.api_key_env == "ZHIPU_API_KEY"
    assert cfg_glm.strong_model.stream is True
    assert cfg_glm.strong_model.extra_body == {"reasoning_effort": "low"}

    ds_dir = tmp_path / "ds_proj"
    res2 = runner.invoke(app, ["init", str(ds_dir), "--preset", "deepseek"])
    assert res2.exit_code == 0, res2.output
    cfg_ds = load_config(ds_dir)
    assert cfg_ds.strong_model.model == "deepseek-chat"
    assert cfg_ds.strong_model.api_key_env == "DEEPSEEK_API_KEY"

    gem_dir = tmp_path / "gemini_proj"
    res3 = runner.invoke(app, ["init", str(gem_dir), "--preset", "gemini"])
    assert res3.exit_code == 0, res3.output
    cfg_gem = load_config(gem_dir)
    assert cfg_gem.strong_model.model == "gemini-2.5-flash"
    assert cfg_gem.strong_model.api_key_env == "GEMINI_API_KEY"
    assert "generativelanguage.googleapis.com" in str(cfg_gem.strong_model.base_url)

    qwen_dir = tmp_path / "qwen_proj"
    res4 = runner.invoke(app, ["init", str(qwen_dir), "--preset", "qwen"])
    assert res4.exit_code == 0, res4.output
    cfg_qwen = load_config(qwen_dir)
    assert cfg_qwen.strong_model.model == "qwen-plus"
    assert cfg_qwen.strong_model.api_key_env == "DASHSCOPE_API_KEY"

    cl_dir = tmp_path / "claude_proj"
    res3 = runner.invoke(app, ["init", str(cl_dir), "--preset", "claude"])
    assert res3.exit_code == 0, res3.output
    cfg_cl = load_config(cl_dir)
    assert cfg_cl.strong_model.provider == "anthropic"
    assert cfg_cl.strong_model.api_key_env == "ANTHROPIC_API_KEY"

    bad = runner.invoke(app, ["init", str(tmp_path / "bad"), "--preset", "invalid_xyz"])
    assert bad.exit_code == 1


def test_workspace_not_found_raises(tmp_path: Path) -> None:
    empty = tmp_path / "no_workspace_here"
    empty.mkdir()
    with pytest.raises(WorkspaceNotFoundError):
        find_workspace_root(empty)


def test_sqlite_wal_and_idempotent_migrations(workspace: WorkspacePaths) -> None:
    with Database(workspace.db_path) as db1:
        assert db1.pragma_value("journal_mode").lower() == "wal"
        assert db1.pragma_value("foreign_keys") == "1"
        tables = {
            row[0]
            for row in db1.conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table';"
            ).fetchall()
        }
        expected_tables = {
            "schema_migrations",
            "runs",
            "steps",
            "messages",
            "papers",
            "paper_notes",
            "citation_claims",
            "experiments",
            "remote_jobs",
            "artifacts",
            "failures",
            "budget_ledger",
        }
        assert expected_tables.issubset(tables)

    # Re-opening runs migrations idempotently without error
    with Database(workspace.db_path) as db2:
        versions = [
            row[0]
            for row in db2.conn.execute("SELECT version FROM schema_migrations;").fetchall()
        ]
        assert versions == [1]


def test_repository_roundtrip_runs_steps_papers_claims_budget(repo: Repository) -> None:
    run = repo.create_run(
        goal="Test sparse attention",
        target_phases=["literature", "experiment"],
        max_budget_usd=1.5,
        max_steps=10,
    )
    assert run["status"] == "pending"

    step = repo.start_step(
        run_id=run["run_id"],
        phase="literature",
        step_type="llm_call",
        idempotency_key="lit:step:1",
        input_data={"query": "sparse attention"},
    )
    repo.complete_step(
        step["step_id"],
        output_data={"ok": True},
        prompt_tokens=100,
        completion_tokens=50,
        cost_usd=0.012,
    )
    found = repo.find_completed_step_by_key(run["run_id"], "lit:step:1")
    assert found is not None
    assert found["output"] == {"ok": True}

    new_spent = repo.record_budget_entry(
        run_id=run["run_id"],
        step_id=step["step_id"],
        provider="openai_compat",
        model="gpt-4o-mini",
        prompt_tokens=100,
        completion_tokens=50,
        cached_tokens=0,
        cost_usd=0.012,
        pricing_source="builtin",
    )
    assert new_spent == pytest.approx(0.012)

    paper = repo.upsert_paper(
        {
            "paper_id": "vaswani2017",
            "title": "Attention Is All You Need",
            "authors": ["Ashish Vaswani"],
            "year": 2017,
            "doi": "10.48550/arXiv.1706.03762",
            "arxiv_id": "1706.03762",
            "abstract": "We propose the Transformer, based solely on attention mechanisms.",
            "source": "both",
            "verification_status": "verified_doi",
            "verification_source": "crossref",
        }
    )
    assert paper["paper_id"] == "vaswani2017"

    # Multiple claims per single paper (1:N relationship)
    c1 = repo.add_citation_claim(
        paper_id="vaswani2017",
        run_id=run["run_id"],
        claim_text="Transformer relies solely on attention.",
        evidence_snippet="based solely on attention mechanisms",
        source_tier="abstract",
        snippet_verified=True,
    )
    c2 = repo.add_citation_claim(
        paper_id="vaswani2017",
        run_id=run["run_id"],
        claim_text="Achieves 28.4 BLEU on WMT14 En-De.",
        evidence_snippet="28.4 BLEU",
        source_tier="full_html",
        snippet_verified=True,
    )
    assert c1["claim_id"] != c2["claim_id"]
    assert len(repo.list_citation_claims(paper_id="vaswani2017", verified_only=True)) == 2


def test_cli_status_runs_cleanly(workspace: WorkspacePaths, monkeypatch: pytest.MonkeyPatch) -> None:
    with Database(workspace.db_path) as db:
        repo = Repository(db)
        run = repo.create_run(goal="Status test run", target_phases=["literature"])
    monkeypatch.chdir(workspace.root)
    result = runner.invoke(app, ["status"])
    assert result.exit_code == 0, result.output
    assert run["run_id"] in result.output
    assert "Status" in result.output and "test run" in result.output


def test_cli_run_dry_run_previews_cost_without_api_key_and_friendly_errors(
    workspace: WorkspacePaths, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.chdir(workspace.root)

    dry = runner.invoke(app, ["run", "Test KV compression", "--ppt", "--dry-run"])
    assert dry.exit_code == 0, dry.output
    assert "0 API calls made" in dry.output
    assert "Estimated total" in dry.output

    # Friendly guidance when running inside a directory without .labclaw workspace
    empty_dir = tmp_path / "no_ws"
    empty_dir.mkdir()
    with pytest.raises(WorkspaceNotFoundError) as exc_info:
        find_workspace_root(empty_dir)
    assert "labclaw weekly ." in str(exc_info.value)
