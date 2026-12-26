"""SQLite schema DDL and lightweight versioned migrations."""

from __future__ import annotations

import sqlite3
from datetime import UTC, datetime

SCHEMA_V1_DDL = """
-- 1. Research runs
CREATE TABLE IF NOT EXISTS runs (
    run_id               TEXT PRIMARY KEY,
    goal                 TEXT NOT NULL,
    target_phases_json   TEXT NOT NULL,
    current_phase        TEXT NOT NULL,
    status               TEXT NOT NULL,
    execution_target     TEXT NOT NULL DEFAULT 'local',
    max_budget_usd       REAL NOT NULL,
    spent_usd            REAL NOT NULL DEFAULT 0.0,
    max_steps            INTEGER NOT NULL DEFAULT 40,
    current_step         INTEGER NOT NULL DEFAULT 0,
    config_snapshot_json TEXT NOT NULL,
    created_at           TEXT NOT NULL,
    updated_at           TEXT NOT NULL
);

-- 2. Step-wise checkpoints (idempotent replay boundary)
CREATE TABLE IF NOT EXISTS steps (
    step_id              TEXT PRIMARY KEY,
    run_id               TEXT NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
    phase                TEXT NOT NULL,
    seq                  INTEGER NOT NULL,
    step_type            TEXT NOT NULL,
    idempotency_key      TEXT NOT NULL,
    status               TEXT NOT NULL,
    input_json           TEXT,
    output_json          TEXT,
    error_text           TEXT,
    prompt_tokens        INTEGER NOT NULL DEFAULT 0,
    completion_tokens    INTEGER NOT NULL DEFAULT 0,
    cost_usd             REAL NOT NULL DEFAULT 0.0,
    duration_ms          INTEGER NOT NULL DEFAULT 0,
    started_at           TEXT NOT NULL,
    finished_at          TEXT,
    UNIQUE(run_id, phase, seq)
);
CREATE INDEX IF NOT EXISTS idx_steps_run_phase ON steps(run_id, phase, seq);
CREATE INDEX IF NOT EXISTS idx_steps_idempotency ON steps(run_id, idempotency_key);

-- 3. Per-phase message history for zero-waste agent sub-loop resume
CREATE TABLE IF NOT EXISTS messages (
    msg_id               INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id               TEXT NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
    phase                TEXT NOT NULL,
    role                 TEXT NOT NULL,
    content_json         TEXT NOT NULL,
    step_id              TEXT REFERENCES steps(step_id),
    created_at           TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_messages_run_phase ON messages(run_id, phase, msg_id);

-- 4. Verified Citation Ledger (papers)
CREATE TABLE IF NOT EXISTS papers (
    paper_id             TEXT PRIMARY KEY,
    title                TEXT NOT NULL,
    authors_json         TEXT NOT NULL,
    year                 INTEGER,
    venue                TEXT,
    abstract             TEXT,
    doi                  TEXT,
    arxiv_id             TEXT,
    openalex_id          TEXT,
    pdf_url              TEXT,
    html_url             TEXT,
    local_pdf_path       TEXT,
    extracted_text_path  TEXT,
    full_text_source     TEXT,
    citation_count       INTEGER,
    source               TEXT NOT NULL,
    verification_status  TEXT NOT NULL,
    verification_source  TEXT,
    verification_detail  TEXT,
    bibtex               TEXT,
    created_at           TEXT NOT NULL,
    updated_at           TEXT NOT NULL
);
CREATE UNIQUE INDEX IF NOT EXISTS idx_papers_doi ON papers(doi) WHERE doi IS NOT NULL;
CREATE UNIQUE INDEX IF NOT EXISTS idx_papers_arxiv ON papers(arxiv_id) WHERE arxiv_id IS NOT NULL;
CREATE INDEX IF NOT EXISTS idx_papers_created ON papers(created_at);

-- 5. Paper reading notes (strictly linked to verified papers)
CREATE TABLE IF NOT EXISTS paper_notes (
    note_id              TEXT PRIMARY KEY,
    paper_id             TEXT NOT NULL REFERENCES papers(paper_id) ON DELETE CASCADE,
    run_id               TEXT REFERENCES runs(run_id),
    relevance_score      REAL,
    summary              TEXT NOT NULL,
    key_findings_json    TEXT NOT NULL,
    limitations          TEXT,
    read_tier            TEXT NOT NULL,
    created_at           TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_paper_notes_paper ON paper_notes(paper_id);
CREATE INDEX IF NOT EXISTS idx_paper_notes_created ON paper_notes(created_at);

-- 5b. Claim-level evidence grounding ledger (1:N with papers, prevents real-paper/fake-claim)
CREATE TABLE IF NOT EXISTS citation_claims (
    claim_id             TEXT PRIMARY KEY,
    paper_id             TEXT NOT NULL REFERENCES papers(paper_id) ON DELETE CASCADE,
    run_id               TEXT REFERENCES runs(run_id),
    claim_text           TEXT NOT NULL,
    evidence_snippet     TEXT NOT NULL,
    section              TEXT,
    source_tier          TEXT NOT NULL,
    snippet_verified     INTEGER NOT NULL DEFAULT 0,
    created_at           TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_citation_claims_paper ON citation_claims(paper_id);
CREATE INDEX IF NOT EXISTS idx_citation_claims_created ON citation_claims(created_at);

-- 6. Experiment executions
CREATE TABLE IF NOT EXISTS experiments (
    exp_id               TEXT PRIMARY KEY,
    run_id               TEXT NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
    title                TEXT NOT NULL,
    hypothesis           TEXT,
    execution_target     TEXT NOT NULL,
    command              TEXT NOT NULL,
    workdir              TEXT NOT NULL,
    status               TEXT NOT NULL,
    exit_code            INTEGER,
    metrics_json         TEXT,
    summary              TEXT,
    started_at           TEXT NOT NULL,
    finished_at          TEXT
);
CREATE INDEX IF NOT EXISTS idx_experiments_run ON experiments(run_id);
CREATE INDEX IF NOT EXISTS idx_experiments_started ON experiments(started_at);

-- 7. Detached SSH remote jobs (lid-close & disconnect resilience)
CREATE TABLE IF NOT EXISTS remote_jobs (
    job_id               TEXT PRIMARY KEY,
    exp_id               TEXT NOT NULL REFERENCES experiments(exp_id) ON DELETE CASCADE,
    ssh_host             TEXT NOT NULL,
    remote_dir           TEXT NOT NULL,
    remote_pid           INTEGER,
    status               TEXT NOT NULL,
    exit_code            INTEGER,
    submitted_at         TEXT NOT NULL,
    last_polled_at       TEXT,
    synced_at            TEXT
);
CREATE INDEX IF NOT EXISTS idx_remote_jobs_exp ON remote_jobs(exp_id);
CREATE INDEX IF NOT EXISTS idx_remote_jobs_status ON remote_jobs(status);

-- 8. Artifacts (figures, tables, scripts, logs, pdfs, pptx, bibtex)
CREATE TABLE IF NOT EXISTS artifacts (
    artifact_id          TEXT PRIMARY KEY,
    run_id               TEXT REFERENCES runs(run_id),
    exp_id               TEXT REFERENCES experiments(exp_id),
    kind                 TEXT NOT NULL,
    path                 TEXT NOT NULL,
    sha256               TEXT,
    caption              TEXT,
    mime_type            TEXT,
    created_at           TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_artifacts_exp ON artifacts(exp_id);
CREATE INDEX IF NOT EXISTS idx_artifacts_created ON artifacts(created_at);

-- 9. Structured failure & post-mortem records
CREATE TABLE IF NOT EXISTS failures (
    failure_id           TEXT PRIMARY KEY,
    run_id               TEXT REFERENCES runs(run_id),
    exp_id               TEXT REFERENCES experiments(exp_id),
    category             TEXT NOT NULL,
    summary              TEXT NOT NULL,
    raw_traceback        TEXT,
    root_cause           TEXT,
    lesson_learned       TEXT,
    created_at           TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_failures_run ON failures(run_id);
CREATE INDEX IF NOT EXISTS idx_failures_created ON failures(created_at);

-- 10. Budget & token accounting ledger
CREATE TABLE IF NOT EXISTS budget_ledger (
    entry_id             INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id               TEXT NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
    step_id              TEXT REFERENCES steps(step_id),
    provider             TEXT NOT NULL,
    model                TEXT NOT NULL,
    prompt_tokens        INTEGER NOT NULL,
    completion_tokens    INTEGER NOT NULL,
    cached_tokens        INTEGER NOT NULL DEFAULT 0,
    cost_usd             REAL NOT NULL,
    pricing_source       TEXT NOT NULL,
    created_at           TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_budget_run ON budget_ledger(run_id);
"""

MIGRATIONS: list[tuple[int, str]] = [
    (1, SCHEMA_V1_DDL),
]


def utc_now_iso() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def apply_migrations(conn: sqlite3.Connection) -> None:
    """Create schema_migrations table and apply any pending migrations atomically."""
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS schema_migrations (
            version    INTEGER PRIMARY KEY,
            applied_at TEXT NOT NULL
        );
        """
    )
    applied = {
        int(row[0]) for row in conn.execute("SELECT version FROM schema_migrations;").fetchall()
    }
    for version, ddl in MIGRATIONS:
        if version in applied:
            continue
        conn.execute("BEGIN IMMEDIATE;")
        try:
            # Execute individual statements to respect explicit transaction boundaries
            for stmt in _split_sql_statements(ddl):
                conn.execute(stmt)
            conn.execute(
                "INSERT INTO schema_migrations(version, applied_at) VALUES (?, ?);",
                (version, utc_now_iso()),
            )
            conn.execute("COMMIT;")
        except BaseException:
            conn.execute("ROLLBACK;")
            raise


def _split_sql_statements(script: str) -> list[str]:
    statements: list[str] = []
    buffer: list[str] = []
    for line in script.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("--"):
            continue
        buffer.append(line)
        if sqlite3.complete_statement("\n".join(buffer)):
            statements.append("\n".join(buffer))
            buffer = []
    if buffer:
        tail = "\n".join(buffer).strip()
        if tail:
            statements.append(tail)
    return statements
