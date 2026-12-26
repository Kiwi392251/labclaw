"""Shared pytest fixtures for labclaw."""

from __future__ import annotations

from pathlib import Path

import pytest

from labclaw.config import WorkspacePaths, render_default_config_toml
from labclaw.db import Database, Repository


@pytest.fixture()
def workspace(tmp_path: Path) -> WorkspacePaths:
    """Create a fresh initialized labclaw workspace in a temporary directory."""
    paths = WorkspacePaths(tmp_path / "demo_project")
    paths.ensure_dirs()
    paths.config_path.write_text(
        render_default_config_toml("Demo Research Project", author="Tester", lab_name="Test Lab"),
        encoding="utf-8",
    )
    return paths


@pytest.fixture()
def db(workspace: WorkspacePaths) -> Database:
    database = Database(workspace.db_path)
    yield database
    database.close()


@pytest.fixture()
def repo(db: Database) -> Repository:
    return Repository(db)
