"""Typed SQLite repository for runs, steps, messages, papers, experiments, failures, and budget."""

from __future__ import annotations

import json
import sqlite3
import uuid
from typing import Any

from labclaw.db.connection import Database
from labclaw.db.schema import utc_now_iso


def new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:10]}"


def _row_to_dict(row: sqlite3.Row | None) -> dict[str, Any] | None:
    if row is None:
        return None
    return dict(row)


class Repository:
    """Data-access layer encapsulating all SQLite reads and transactional writes."""

    def __init__(self, db: Database) -> None:
        self.db = db

    # ------------------------------------------------------------------
    # Runs
    # ------------------------------------------------------------------
    def create_run(
        self,
        *,
        goal: str,
        target_phases: list[str],
        execution_target: str = "local",
        max_budget_usd: float = 2.0,
        max_steps: int = 40,
        config_snapshot: dict[str, Any] | None = None,
        run_id: str | None = None,
    ) -> dict[str, Any]:
        rid = run_id or new_id("run")
        now = utc_now_iso()
        initial_phase = target_phases[0] if target_phases else "literature"
        with self.db.transaction() as conn:
            conn.execute(
                """
                INSERT INTO runs (
                    run_id, goal, target_phases_json, current_phase, status,
                    execution_target, max_budget_usd, spent_usd, max_steps,
                    current_step, config_snapshot_json, created_at, updated_at
                ) VALUES (?, ?, ?, ?, 'pending', ?, ?, 0.0, ?, 0, ?, ?, ?);
                """,
                (
                    rid,
                    goal,
                    json.dumps(target_phases),
                    initial_phase,
                    execution_target,
                    max_budget_usd,
                    max_steps,
                    json.dumps(config_snapshot or {}),
                    now,
                    now,
                ),
            )
        run = self.get_run(rid)
        assert run is not None
        return run

    def get_run(self, run_id: str) -> dict[str, Any] | None:
        row = self.db.conn.execute("SELECT * FROM runs WHERE run_id = ?;", (run_id,)).fetchone()
        data = _row_to_dict(row)
        if data is not None:
            data["target_phases"] = json.loads(data["target_phases_json"])
            data["config_snapshot"] = json.loads(data["config_snapshot_json"])
        return data

    def get_latest_run(self, *, only_resumable: bool = False) -> dict[str, Any] | None:
        if only_resumable:
            row = self.db.conn.execute(
                """
                SELECT * FROM runs
                WHERE status IN (
                    'pending', 'running', 'waiting_remote',
                    'paused_budget', 'paused_steps', 'paused_network', 'paused_user', 'failed'
                )
                ORDER BY updated_at DESC, rowid DESC LIMIT 1;
                """
            ).fetchone()
        else:
            row = self.db.conn.execute(
                "SELECT * FROM runs ORDER BY updated_at DESC, rowid DESC LIMIT 1;"
            ).fetchone()
        data = _row_to_dict(row)
        if data is not None:
            data["target_phases"] = json.loads(data["target_phases_json"])
            data["config_snapshot"] = json.loads(data["config_snapshot_json"])
        return data

    def list_runs(self, limit: int = 20) -> list[dict[str, Any]]:
        rows = self.db.conn.execute(
            "SELECT * FROM runs ORDER BY updated_at DESC, rowid DESC LIMIT ?;",
            (limit,),
        ).fetchall()
        results = []
        for row in rows:
            d = dict(row)
            d["target_phases"] = json.loads(d["target_phases_json"])
            results.append(d)
        return results

    def update_run_status(
        self,
        run_id: str,
        *,
        status: str,
        current_phase: str | None = None,
    ) -> None:
        now = utc_now_iso()
        with self.db.transaction() as conn:
            if current_phase is not None:
                conn.execute(
                    """
                    UPDATE runs SET status = ?, current_phase = ?, updated_at = ?
                    WHERE run_id = ?;
                    """,
                    (status, current_phase, now, run_id),
                )
            else:
                conn.execute(
                    "UPDATE runs SET status = ?, updated_at = ? WHERE run_id = ?;",
                    (status, now, run_id),
                )

    def raise_run_budget(
        self,
        run_id: str,
        *,
        max_budget_usd: float | None = None,
        max_steps: int | None = None,
    ) -> None:
        now = utc_now_iso()
        with self.db.transaction() as conn:
            if max_budget_usd is not None:
                conn.execute(
                    "UPDATE runs SET max_budget_usd = ?, updated_at = ? WHERE run_id = ?;",
                    (max_budget_usd, now, run_id),
                )
            if max_steps is not None:
                conn.execute(
                    "UPDATE runs SET max_steps = ?, updated_at = ? WHERE run_id = ?;",
                    (max_steps, now, run_id),
                )

    def increment_run_step(self, run_id: str) -> int:
        now = utc_now_iso()
        with self.db.transaction() as conn:
            conn.execute(
                "UPDATE runs SET current_step = current_step + 1, updated_at = ? WHERE run_id = ?;",
                (now, run_id),
            )
            row = conn.execute(
                "SELECT current_step FROM runs WHERE run_id = ?;",
                (run_id,),
            ).fetchone()
            return int(row[0]) if row else 0

    # ------------------------------------------------------------------
    # Steps (Checkpoints)
    # ------------------------------------------------------------------
    def next_step_seq(self, run_id: str, phase: str) -> int:
        row = self.db.conn.execute(
            "SELECT COALESCE(MAX(seq), 0) + 1 FROM steps WHERE run_id = ? AND phase = ?;",
            (run_id, phase),
        ).fetchone()
        return int(row[0]) if row else 1

    def find_completed_step_by_key(
        self,
        run_id: str,
        idempotency_key: str,
    ) -> dict[str, Any] | None:
        row = self.db.conn.execute(
            """
            SELECT * FROM steps
            WHERE run_id = ? AND idempotency_key = ? AND status = 'completed'
            ORDER BY seq DESC LIMIT 1;
            """,
            (run_id, idempotency_key),
        ).fetchone()
        d = _row_to_dict(row)
        if d is not None:
            d["input"] = json.loads(d["input_json"]) if d["input_json"] else None
            d["output"] = json.loads(d["output_json"]) if d["output_json"] else None
        return d

    def start_step(
        self,
        *,
        run_id: str,
        phase: str,
        step_type: str,
        idempotency_key: str,
        input_data: Any = None,
    ) -> dict[str, Any]:
        sid = new_id("step")
        seq = self.next_step_seq(run_id, phase)
        now = utc_now_iso()
        with self.db.transaction() as conn:
            conn.execute(
                """
                INSERT INTO steps (
                    step_id, run_id, phase, seq, step_type, idempotency_key,
                    status, input_json, started_at
                ) VALUES (?, ?, ?, ?, ?, ?, 'started', ?, ?);
                """,
                (
                    sid,
                    run_id,
                    phase,
                    seq,
                    step_type,
                    idempotency_key,
                    json.dumps(input_data, ensure_ascii=False) if input_data is not None else None,
                    now,
                ),
            )
        return {"step_id": sid, "run_id": run_id, "phase": phase, "seq": seq}

    def complete_step(
        self,
        step_id: str,
        *,
        output_data: Any = None,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        cost_usd: float = 0.0,
        duration_ms: int = 0,
    ) -> None:
        now = utc_now_iso()
        with self.db.transaction() as conn:
            conn.execute(
                """
                UPDATE steps
                SET status = 'completed',
                    output_json = ?,
                    prompt_tokens = ?,
                    completion_tokens = ?,
                    cost_usd = ?,
                    duration_ms = ?,
                    finished_at = ?
                WHERE step_id = ?;
                """,
                (
                    json.dumps(output_data, ensure_ascii=False) if output_data is not None else None,
                    prompt_tokens,
                    completion_tokens,
                    cost_usd,
                    duration_ms,
                    now,
                    step_id,
                ),
            )

    def fail_step(self, step_id: str, error_text: str, *, interrupted: bool = False) -> None:
        now = utc_now_iso()
        status = "interrupted" if interrupted else "failed"
        with self.db.transaction() as conn:
            conn.execute(
                """
                UPDATE steps SET status = ?, error_text = ?, finished_at = ?
                WHERE step_id = ?;
                """,
                (status, error_text, now, step_id),
            )

    def list_steps(self, run_id: str, *, phase: str | None = None) -> list[dict[str, Any]]:
        if phase is not None:
            rows = self.db.conn.execute(
                "SELECT * FROM steps WHERE run_id = ? AND phase = ? ORDER BY seq ASC;",
                (run_id, phase),
            ).fetchall()
        else:
            rows = self.db.conn.execute(
                "SELECT * FROM steps WHERE run_id = ? ORDER BY started_at ASC, seq ASC;",
                (run_id,),
            ).fetchall()
        out = []
        for row in rows:
            d = dict(row)
            d["input"] = json.loads(d["input_json"]) if d["input_json"] else None
            d["output"] = json.loads(d["output_json"]) if d["output_json"] else None
            out.append(d)
        return out

    # ------------------------------------------------------------------
    # Phase Messages (for resumable sub-loops)
    # ------------------------------------------------------------------
    def append_message(
        self,
        *,
        run_id: str,
        phase: str,
        role: str,
        content: dict[str, Any],
        step_id: str | None = None,
    ) -> int:
        now = utc_now_iso()
        with self.db.transaction() as conn:
            cur = conn.execute(
                """
                INSERT INTO messages (run_id, phase, role, content_json, step_id, created_at)
                VALUES (?, ?, ?, ?, ?, ?);
                """,
                (run_id, phase, role, json.dumps(content, ensure_ascii=False), step_id, now),
            )
            return int(cur.lastrowid or 0)

    def list_messages(self, run_id: str, phase: str) -> list[dict[str, Any]]:
        rows = self.db.conn.execute(
            "SELECT * FROM messages WHERE run_id = ? AND phase = ? ORDER BY msg_id ASC;",
            (run_id, phase),
        ).fetchall()
        out = []
        for row in rows:
            d = dict(row)
            d["content"] = json.loads(d["content_json"])
            out.append(d)
        return out

    # ------------------------------------------------------------------
    # Papers, Notes & Citation Claims
    # ------------------------------------------------------------------
    def upsert_paper(self, paper: dict[str, Any]) -> dict[str, Any]:
        now = utc_now_iso()
        existing = self.get_paper(paper["paper_id"])
        if existing is None and paper.get("doi"):
            existing = self.find_paper_by_doi(paper["doi"])
        if existing is None and paper.get("arxiv_id"):
            existing = self.find_paper_by_arxiv(paper["arxiv_id"])

        paper_id = existing["paper_id"] if existing else paper["paper_id"]
        authors_json = json.dumps(paper.get("authors", []), ensure_ascii=False)
        created_at = existing["created_at"] if existing else paper.get("created_at", now)

        with self.db.transaction() as conn:
            conn.execute(
                """
                INSERT INTO papers (
                    paper_id, title, authors_json, year, venue, abstract,
                    doi, arxiv_id, openalex_id, pdf_url, html_url,
                    local_pdf_path, extracted_text_path, full_text_source,
                    citation_count, source, verification_status,
                    verification_source, verification_detail, bibtex,
                    created_at, updated_at
                ) VALUES (
                    ?, ?, ?, ?, ?, ?,
                    ?, ?, ?, ?, ?,
                    ?, ?, ?,
                    ?, ?, ?,
                    ?, ?, ?,
                    ?, ?
                )
                ON CONFLICT(paper_id) DO UPDATE SET
                    title = excluded.title,
                    authors_json = excluded.authors_json,
                    year = COALESCE(excluded.year, papers.year),
                    venue = COALESCE(excluded.venue, papers.venue),
                    abstract = COALESCE(excluded.abstract, papers.abstract),
                    doi = COALESCE(excluded.doi, papers.doi),
                    arxiv_id = COALESCE(excluded.arxiv_id, papers.arxiv_id),
                    openalex_id = COALESCE(excluded.openalex_id, papers.openalex_id),
                    pdf_url = COALESCE(excluded.pdf_url, papers.pdf_url),
                    html_url = COALESCE(excluded.html_url, papers.html_url),
                    local_pdf_path = COALESCE(excluded.local_pdf_path, papers.local_pdf_path),
                    extracted_text_path = COALESCE(excluded.extracted_text_path, papers.extracted_text_path),
                    full_text_source = COALESCE(excluded.full_text_source, papers.full_text_source),
                    citation_count = COALESCE(excluded.citation_count, papers.citation_count),
                    source = excluded.source,
                    verification_status = excluded.verification_status,
                    verification_source = COALESCE(excluded.verification_source, papers.verification_source),
                    verification_detail = COALESCE(excluded.verification_detail, papers.verification_detail),
                    bibtex = COALESCE(excluded.bibtex, papers.bibtex),
                    updated_at = excluded.updated_at;
                """,
                (
                    paper_id,
                    paper["title"],
                    authors_json,
                    paper.get("year"),
                    paper.get("venue"),
                    paper.get("abstract"),
                    paper.get("doi"),
                    paper.get("arxiv_id"),
                    paper.get("openalex_id"),
                    paper.get("pdf_url"),
                    paper.get("html_url"),
                    paper.get("local_pdf_path"),
                    paper.get("extracted_text_path"),
                    paper.get("full_text_source"),
                    paper.get("citation_count"),
                    paper.get("source", "openalex"),
                    paper.get("verification_status", "unverified"),
                    paper.get("verification_source"),
                    paper.get("verification_detail"),
                    paper.get("bibtex"),
                    created_at,
                    now,
                ),
            )
        saved = self.get_paper(paper_id)
        assert saved is not None
        return saved

    def _hydrate_paper(self, row: sqlite3.Row | None) -> dict[str, Any] | None:
        if row is None:
            return None
        d = dict(row)
        d["authors"] = json.loads(d["authors_json"])
        return d

    def get_paper(self, paper_id: str) -> dict[str, Any] | None:
        row = self.db.conn.execute(
            "SELECT * FROM papers WHERE paper_id = ?;", (paper_id,)
        ).fetchone()
        return self._hydrate_paper(row)

    def find_paper_by_doi(self, doi: str) -> dict[str, Any] | None:
        row = self.db.conn.execute(
            "SELECT * FROM papers WHERE LOWER(doi) = LOWER(?);", (doi,)
        ).fetchone()
        return self._hydrate_paper(row)

    def find_paper_by_arxiv(self, arxiv_id: str) -> dict[str, Any] | None:
        row = self.db.conn.execute(
            "SELECT * FROM papers WHERE LOWER(arxiv_id) = LOWER(?);", (arxiv_id,)
        ).fetchone()
        return self._hydrate_paper(row)

    def update_paper_fulltext(
        self,
        paper_id: str,
        *,
        extracted_text_path: str,
        full_text_source: str,
        local_pdf_path: str | None = None,
        html_url: str | None = None,
    ) -> None:
        now = utc_now_iso()
        with self.db.transaction() as conn:
            conn.execute(
                """
                UPDATE papers
                SET extracted_text_path = ?,
                    full_text_source = ?,
                    local_pdf_path = COALESCE(?, local_pdf_path),
                    html_url = COALESCE(?, html_url),
                    updated_at = ?
                WHERE paper_id = ?;
                """,
                (extracted_text_path, full_text_source, local_pdf_path, html_url, now, paper_id),
            )

    def list_papers(
        self,
        *,
        verified_only: bool = False,
        since_iso: str | None = None,
        limit: int = 200,
    ) -> list[dict[str, Any]]:
        clauses: list[str] = []
        params: list[Any] = []
        if verified_only:
            clauses.append("verification_status IN ('verified_doi', 'verified_arxiv')")
        if since_iso is not None:
            clauses.append("updated_at >= ?")
            params.append(since_iso)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(limit)
        rows = self.db.conn.execute(
            f"SELECT * FROM papers {where} ORDER BY updated_at DESC LIMIT ?;",
            tuple(params),
        ).fetchall()
        return [p for r in rows if (p := self._hydrate_paper(r)) is not None]

    def add_paper_note(
        self,
        *,
        paper_id: str,
        summary: str,
        key_findings: list[str],
        read_tier: str,
        run_id: str | None = None,
        relevance_score: float | None = None,
        limitations: str | None = None,
    ) -> dict[str, Any]:
        nid = new_id("note")
        now = utc_now_iso()
        with self.db.transaction() as conn:
            conn.execute(
                """
                INSERT INTO paper_notes (
                    note_id, paper_id, run_id, relevance_score,
                    summary, key_findings_json, limitations, read_tier, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    nid,
                    paper_id,
                    run_id,
                    relevance_score,
                    summary,
                    json.dumps(key_findings, ensure_ascii=False),
                    limitations,
                    read_tier,
                    now,
                ),
            )
        return {
            "note_id": nid,
            "paper_id": paper_id,
            "run_id": run_id,
            "relevance_score": relevance_score,
            "summary": summary,
            "key_findings": key_findings,
            "limitations": limitations,
            "read_tier": read_tier,
            "created_at": now,
        }

    def list_paper_notes(
        self,
        *,
        paper_id: str | None = None,
        since_iso: str | None = None,
    ) -> list[dict[str, Any]]:
        clauses: list[str] = []
        params: list[Any] = []
        if paper_id is not None:
            clauses.append("paper_id = ?")
            params.append(paper_id)
        if since_iso is not None:
            clauses.append("created_at >= ?")
            params.append(since_iso)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        rows = self.db.conn.execute(
            f"SELECT * FROM paper_notes {where} ORDER BY created_at DESC;",
            tuple(params),
        ).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["key_findings"] = json.loads(d["key_findings_json"])
            out.append(d)
        return out

    def add_citation_claim(
        self,
        *,
        paper_id: str,
        claim_text: str,
        evidence_snippet: str,
        source_tier: str,
        snippet_verified: bool,
        section: str | None = None,
        run_id: str | None = None,
    ) -> dict[str, Any]:
        cid = new_id("claim")
        now = utc_now_iso()
        with self.db.transaction() as conn:
            conn.execute(
                """
                INSERT INTO citation_claims (
                    claim_id, paper_id, run_id, claim_text, evidence_snippet,
                    section, source_tier, snippet_verified, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    cid,
                    paper_id,
                    run_id,
                    claim_text,
                    evidence_snippet,
                    section,
                    source_tier,
                    1 if snippet_verified else 0,
                    now,
                ),
            )
        return {
            "claim_id": cid,
            "paper_id": paper_id,
            "run_id": run_id,
            "claim_text": claim_text,
            "evidence_snippet": evidence_snippet,
            "section": section,
            "source_tier": source_tier,
            "snippet_verified": snippet_verified,
            "created_at": now,
        }

    def list_citation_claims(
        self,
        *,
        paper_id: str | None = None,
        verified_only: bool = False,
        since_iso: str | None = None,
    ) -> list[dict[str, Any]]:
        clauses: list[str] = []
        params: list[Any] = []
        if paper_id is not None:
            clauses.append("paper_id = ?")
            params.append(paper_id)
        if verified_only:
            clauses.append("snippet_verified = 1")
        if since_iso is not None:
            clauses.append("created_at >= ?")
            params.append(since_iso)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        rows = self.db.conn.execute(
            f"SELECT * FROM citation_claims {where} ORDER BY created_at DESC;",
            tuple(params),
        ).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["snippet_verified"] = bool(d["snippet_verified"])
            out.append(d)
        return out

    # ------------------------------------------------------------------
    # Experiments & Remote SSH Jobs
    # ------------------------------------------------------------------
    def create_experiment(
        self,
        *,
        run_id: str,
        title: str,
        execution_target: str,
        command: str,
        workdir: str,
        hypothesis: str | None = None,
        exp_id: str | None = None,
    ) -> dict[str, Any]:
        eid = exp_id or new_id("exp")
        now = utc_now_iso()
        with self.db.transaction() as conn:
            conn.execute(
                """
                INSERT INTO experiments (
                    exp_id, run_id, title, hypothesis, execution_target,
                    command, workdir, status, started_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, 'running', ?);
                """,
                (eid, run_id, title, hypothesis, execution_target, command, workdir, now),
            )
        exp = self.get_experiment(eid)
        assert exp is not None
        return exp

    def update_experiment(
        self,
        exp_id: str,
        *,
        status: str,
        exit_code: int | None = None,
        metrics: dict[str, Any] | None = None,
        summary: str | None = None,
        finished: bool = False,
    ) -> None:
        finished_at = utc_now_iso() if finished else None
        with self.db.transaction() as conn:
            conn.execute(
                """
                UPDATE experiments
                SET status = ?,
                    exit_code = COALESCE(?, exit_code),
                    metrics_json = COALESCE(?, metrics_json),
                    summary = COALESCE(?, summary),
                    finished_at = COALESCE(?, finished_at)
                WHERE exp_id = ?;
                """,
                (
                    status,
                    exit_code,
                    json.dumps(metrics, ensure_ascii=False) if metrics is not None else None,
                    summary,
                    finished_at,
                    exp_id,
                ),
            )

    def get_experiment(self, exp_id: str) -> dict[str, Any] | None:
        row = self.db.conn.execute(
            "SELECT * FROM experiments WHERE exp_id = ?;", (exp_id,)
        ).fetchone()
        if row is None:
            return None
        d = dict(row)
        d["metrics"] = json.loads(d["metrics_json"]) if d["metrics_json"] else {}
        return d

    def list_experiments(
        self,
        *,
        run_id: str | None = None,
        since_iso: str | None = None,
    ) -> list[dict[str, Any]]:
        clauses: list[str] = []
        params: list[Any] = []
        if run_id is not None:
            clauses.append("run_id = ?")
            params.append(run_id)
        if since_iso is not None:
            clauses.append("started_at >= ?")
            params.append(since_iso)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        rows = self.db.conn.execute(
            f"SELECT * FROM experiments {where} ORDER BY started_at DESC;",
            tuple(params),
        ).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["metrics"] = json.loads(d["metrics_json"]) if d["metrics_json"] else {}
            out.append(d)
        return out

    def create_remote_job(
        self,
        *,
        exp_id: str,
        ssh_host: str,
        remote_dir: str,
        remote_pid: int | None = None,
        job_id: str | None = None,
    ) -> dict[str, Any]:
        jid = job_id or new_id("rjob")
        now = utc_now_iso()
        with self.db.transaction() as conn:
            conn.execute(
                """
                INSERT INTO remote_jobs (
                    job_id, exp_id, ssh_host, remote_dir, remote_pid,
                    status, submitted_at
                ) VALUES (?, ?, ?, ?, ?, 'running', ?);
                """,
                (jid, exp_id, ssh_host, remote_dir, remote_pid, now),
            )
        job = self.get_remote_job(jid)
        assert job is not None
        return job

    def update_remote_job(
        self,
        job_id: str,
        *,
        status: str,
        remote_pid: int | None = None,
        exit_code: int | None = None,
        synced: bool = False,
    ) -> None:
        now = utc_now_iso()
        synced_at = now if synced else None
        with self.db.transaction() as conn:
            conn.execute(
                """
                UPDATE remote_jobs
                SET status = ?,
                    remote_pid = COALESCE(?, remote_pid),
                    exit_code = COALESCE(?, exit_code),
                    last_polled_at = ?,
                    synced_at = COALESCE(?, synced_at)
                WHERE job_id = ?;
                """,
                (status, remote_pid, exit_code, now, synced_at, job_id),
            )

    def get_remote_job(self, job_id: str) -> dict[str, Any] | None:
        row = self.db.conn.execute(
            "SELECT * FROM remote_jobs WHERE job_id = ?;", (job_id,)
        ).fetchone()
        return _row_to_dict(row)

    def list_active_remote_jobs(self, *, run_id: str | None = None) -> list[dict[str, Any]]:
        if run_id is not None:
            rows = self.db.conn.execute(
                """
                SELECT rj.*, e.run_id, e.workdir
                FROM remote_jobs rj
                JOIN experiments e ON e.exp_id = rj.exp_id
                WHERE e.run_id = ? AND rj.synced_at IS NULL
                ORDER BY rj.submitted_at ASC;
                """,
                (run_id,),
            ).fetchall()
        else:
            rows = self.db.conn.execute(
                """
                SELECT rj.*, e.run_id, e.workdir
                FROM remote_jobs rj
                JOIN experiments e ON e.exp_id = rj.exp_id
                WHERE rj.synced_at IS NULL
                ORDER BY rj.submitted_at ASC;
                """
            ).fetchall()
        return [dict(r) for r in rows]

    # ------------------------------------------------------------------
    # Artifacts & Failures
    # ------------------------------------------------------------------
    def add_artifact(
        self,
        *,
        kind: str,
        path: str,
        run_id: str | None = None,
        exp_id: str | None = None,
        sha256: str | None = None,
        caption: str | None = None,
        mime_type: str | None = None,
    ) -> dict[str, Any]:
        aid = new_id("art")
        now = utc_now_iso()
        with self.db.transaction() as conn:
            conn.execute(
                """
                INSERT INTO artifacts (
                    artifact_id, run_id, exp_id, kind, path, sha256, caption, mime_type, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?);
                """,
                (aid, run_id, exp_id, kind, path, sha256, caption, mime_type, now),
            )
        return {
            "artifact_id": aid,
            "run_id": run_id,
            "exp_id": exp_id,
            "kind": kind,
            "path": path,
            "sha256": sha256,
            "caption": caption,
            "mime_type": mime_type,
            "created_at": now,
        }

    def get_artifact(self, artifact_id: str) -> dict[str, Any] | None:
        row = self.db.conn.execute(
            "SELECT * FROM artifacts WHERE artifact_id = ?;", (artifact_id,)
        ).fetchone()
        return _row_to_dict(row)

    def list_artifacts(
        self,
        *,
        kind: str | None = None,
        run_id: str | None = None,
        exp_id: str | None = None,
        since_iso: str | None = None,
    ) -> list[dict[str, Any]]:
        clauses: list[str] = []
        params: list[Any] = []
        if kind is not None:
            clauses.append("kind = ?")
            params.append(kind)
        if run_id is not None:
            clauses.append("run_id = ?")
            params.append(run_id)
        if exp_id is not None:
            clauses.append("exp_id = ?")
            params.append(exp_id)
        if since_iso is not None:
            clauses.append("created_at >= ?")
            params.append(since_iso)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        rows = self.db.conn.execute(
            f"SELECT * FROM artifacts {where} ORDER BY created_at DESC;",
            tuple(params),
        ).fetchall()
        return [dict(r) for r in rows]

    def add_failure(
        self,
        *,
        category: str,
        summary: str,
        run_id: str | None = None,
        exp_id: str | None = None,
        raw_traceback: str | None = None,
        root_cause: str | None = None,
        lesson_learned: str | None = None,
    ) -> dict[str, Any]:
        fid = new_id("fail")
        now = utc_now_iso()
        with self.db.transaction() as conn:
            conn.execute(
                """
                INSERT INTO failures (
                    failure_id, run_id, exp_id, category, summary,
                    raw_traceback, root_cause, lesson_learned, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    fid,
                    run_id,
                    exp_id,
                    category,
                    summary,
                    raw_traceback,
                    root_cause,
                    lesson_learned,
                    now,
                ),
            )
        return {
            "failure_id": fid,
            "run_id": run_id,
            "exp_id": exp_id,
            "category": category,
            "summary": summary,
            "raw_traceback": raw_traceback,
            "root_cause": root_cause,
            "lesson_learned": lesson_learned,
            "created_at": now,
        }

    def list_failures(
        self,
        *,
        run_id: str | None = None,
        since_iso: str | None = None,
    ) -> list[dict[str, Any]]:
        clauses: list[str] = []
        params: list[Any] = []
        if run_id is not None:
            clauses.append("run_id = ?")
            params.append(run_id)
        if since_iso is not None:
            clauses.append("created_at >= ?")
            params.append(since_iso)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        rows = self.db.conn.execute(
            f"SELECT * FROM failures {where} ORDER BY created_at DESC;",
            tuple(params),
        ).fetchall()
        return [dict(r) for r in rows]

    # ------------------------------------------------------------------
    # Budget Ledger
    # ------------------------------------------------------------------
    def record_budget_entry(
        self,
        *,
        run_id: str,
        provider: str,
        model: str,
        prompt_tokens: int,
        completion_tokens: int,
        cached_tokens: int,
        cost_usd: float,
        pricing_source: str,
        step_id: str | None = None,
    ) -> float:
        """Atomically record a token usage entry and increment runs.spent_usd."""
        now = utc_now_iso()
        with self.db.transaction() as conn:
            conn.execute(
                """
                INSERT INTO budget_ledger (
                    run_id, step_id, provider, model,
                    prompt_tokens, completion_tokens, cached_tokens,
                    cost_usd, pricing_source, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    run_id,
                    step_id,
                    provider,
                    model,
                    prompt_tokens,
                    completion_tokens,
                    cached_tokens,
                    cost_usd,
                    pricing_source,
                    now,
                ),
            )
            conn.execute(
                "UPDATE runs SET spent_usd = spent_usd + ?, updated_at = ? WHERE run_id = ?;",
                (cost_usd, now, run_id),
            )
            row = conn.execute(
                "SELECT spent_usd FROM runs WHERE run_id = ?;", (run_id,)
            ).fetchone()
            return float(row[0]) if row else cost_usd

    def list_budget_entries(self, run_id: str) -> list[dict[str, Any]]:
        rows = self.db.conn.execute(
            "SELECT * FROM budget_ledger WHERE run_id = ? ORDER BY entry_id ASC;",
            (run_id,),
        ).fetchall()
        return [dict(r) for r in rows]

    def summarize_workspace_counts(self, *, since_iso: str | None = None) -> dict[str, int]:
        return {
            "runs": len(self.list_runs(limit=1000)),
            "verified_papers": len(self.list_papers(verified_only=True, since_iso=since_iso)),
            "claims": len(self.list_citation_claims(verified_only=True, since_iso=since_iso)),
            "experiments": len(self.list_experiments(since_iso=since_iso)),
            "figures": len(self.list_artifacts(kind="figure", since_iso=since_iso)),
            "failures": len(self.list_failures(since_iso=since_iso)),
        }
