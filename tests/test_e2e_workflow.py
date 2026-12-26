"""Phase 5 end-to-end tests: full 5-phase workflow with lid-close drop, budget pause, self-fix & PPTX."""

from __future__ import annotations

from pathlib import Path

import httpx
import pytest
from pptx import Presentation
from pptx.enum.shapes import MSO_SHAPE_TYPE
from typer.testing import CliRunner

from labclaw.cli import app
from labclaw.config import PricingOverride, WorkspacePaths, load_config
from labclaw.db import Database, Repository
from labclaw.engine.orchestrator import build_state_machine
from labclaw.errors import NetworkInterruptedError
from labclaw.literature import LiteratureService
from labclaw.llm import LLMResponse, TokenUsage, ToolCall

runner = CliRunner()

E2E_ARXIV_XML = """<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom">
  <entry>
    <id>http://arxiv.org/abs/2402.54321v1</id>
    <published>2024-02-15T00:00:00Z</published>
    <title>Adaptive Token Pruning for Efficient Attention</title>
    <summary>Adaptive pruning achieves 3.1x speedup with 90.2% accuracy on synthetic recall.</summary>
    <author><name>Alice Chen</name></author>
  </entry>
</feed>
"""

E2E_ARXIV_HTML = """<!DOCTYPE html><html><body><article>
<h1>1 Method</h1>
<p>Our pruning score uses <math><semantics><annotation encoding="application/x-tex">s_i = \\|q_i\\|_2</annotation></semantics></math>.</p>
<table><tr><th>Ratio</th><th>Accuracy</th></tr><tr><td>0.5</td><td>90.2%</td></tr></table>
</article></body></html>"""

GOOD_EXPERIMENT_SCRIPT = """
import json, os
from pathlib import Path
from PIL import Image

exp_dir = Path(os.environ["LABCLAW_EXP_DIR"])
art = exp_dir / "artifacts"
art.mkdir(exist_ok=True)
Image.new("RGB", (640, 400), (27, 54, 93)).save(art / "recall_curve.png")
Path(os.environ["LABCLAW_METRICS_PATH"]).write_text(
    json.dumps({"recall_acc": 0.908, "speedup": 2.95}), encoding="utf-8"
)
print("Experiment succeeded!")
"""

FAILING_EXPERIMENT_SCRIPT = """
import sys
sys.stderr.write("ValueError: batch_size must be positive\\n")
sys.exit(1)
"""


class ScriptedE2ELLM:
    provider = "openai_compat"
    model = "e2e-test-model"

    def __init__(self, responses: list[LLMResponse | Exception]) -> None:
        self._responses = list(responses)
        self.calls = 0

    def complete(self, messages, *, tools=None, json_mode=False) -> LLMResponse:
        self.calls += 1
        item = self._responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def test_full_five_phase_e2e_with_network_drop_budget_pause_self_fix_and_pptx(
    repo: Repository, workspace: WorkspacePaths
) -> None:
    cfg = load_config(workspace.root)
    cfg.pricing_overrides["e2e-test-model"] = PricingOverride(
        input_per_1m=100.0, output_per_1m=100.0
    )

    lit_service = LiteratureService(
        repo=repo,
        paths=workspace,
        config=cfg.literature,
        openalex_transport=httpx.MockTransport(lambda req: httpx.Response(200, json={"results": []})),
        arxiv_transport=httpx.MockTransport(lambda req: httpx.Response(200, text=E2E_ARXIV_XML)),
        crossref_transport=httpx.MockTransport(lambda req: httpx.Response(404)),
        fulltext_transport=httpx.MockTransport(
            lambda req: httpx.Response(
                200, text=E2E_ARXIV_HTML, headers={"content-type": "text/html"}
            )
        ),
    )

    # Scripted conversation spanning literature -> plan -> experiment (fail + self-fix) -> analyze -> ppt
    def _resp(content="", tool_calls=None, pt=200, ct=100):
        return LLMResponse(
            content=content,
            tool_calls=tool_calls or [],
            usage=TokenUsage(prompt_tokens=pt, completion_tokens=ct),
            model="e2e-test-model",
            provider="openai_compat",
        )

    llm = ScriptedE2ELLM(
        [
            # Phase 1: literature (search -> read HTML -> record grounded claim -> synthesis)
            _resp(tool_calls=[ToolCall(id="lit_1", name="search_papers", arguments={"query": "adaptive pruning"})]),
            _resp(tool_calls=[ToolCall(id="lit_2", name="read_fulltext", arguments={"paper_id": "chen2024_adaptive"})]),
            # Inject simulated laptop lid-close / Wi-Fi drop right mid-literature!
            NetworkInterruptedError("Wi-Fi dropped while laptop slept"),
            _resp(
                tool_calls=[
                    ToolCall(
                        id="lit_3",
                        name="record_claim",
                        arguments={
                            "paper_id": "chen2024_adaptive",
                            "claim_text": "Adaptive pruning attains 90.2% accuracy with 3.1x speedup.",
                            "evidence_snippet": "achieves 3.1x speedup with 90.2% accuracy on synthetic recall",
                            "section": "Abstract",
                        },
                    )
                ]
            ),
            _resp(content="Literature synthesis grounded in [@chen2024_adaptive]."),
            # Phase 2: plan (costs push spent >= $0.16 budget cap -> triggers PAUSED_BUDGET!)
            _resp(tool_calls=[ToolCall(id="plan_1", name="list_verified_literature", arguments={})]),
            _resp(content="Plan: verify adaptive pruning recall on synthetic benchmark [@chen2024_adaptive]."),
            # Phase 3: experiment (attempt 1 fails -> records failure -> self-fixes on attempt 2 -> produces PNG + metrics)
            _resp(
                tool_calls=[
                    ToolCall(
                        id="exp_1",
                        name="run_experiment",
                        arguments={
                            "title": "Pruning Trial 1 (Buggy)",
                            "script_content": FAILING_EXPERIMENT_SCRIPT,
                        },
                    )
                ]
            ),
            _resp(
                tool_calls=[
                    ToolCall(
                        id="exp_2",
                        name="run_experiment",
                        arguments={
                            "title": "Pruning Trial 2 (Fixed)",
                            "hypothesis": "Matches 90%+ recall at 0.5 retention",
                            "script_content": GOOD_EXPERIMENT_SCRIPT,
                        },
                    )
                ]
            ),
            _resp(content="Trial 2 succeeded with recall_acc=0.908 and speedup=2.95x."),
            # Phase 4: analyze
            _resp(tool_calls=[ToolCall(id="an_1", name="get_run_evidence", arguments={})]),
            _resp(content="# Weekly Run Report\n\nConfirmed [@chen2024_adaptive] baseline; recall_acc=0.908."),
        ]
    )

    sm = build_state_machine(
        repo=repo,
        paths=workspace,
        config=cfg,
        strong_llm=llm,
        fast_llm=llm,
        lit_service=lit_service,
        auto_approve=True,
        ppt_use_llm=False,  # Deterministic academic PPTX phase
    )

    # 1) Start full 5-phase run with tight $0.16 budget -> hits lid-close NetworkInterruptedError first!
    out1 = sm.start_run(
        goal="Validate adaptive token pruning",
        target_phases=["literature", "plan", "experiment", "analyze", "ppt"],
        max_budget_usd=0.16,
    )
    assert out1.status == "paused_network"
    assert out1.current_phase == "literature"

    # 2) Resume after wake-up -> finishes literature & enters plan, then pre-flight circuit-breaker
    #    catches the next call BEFORE overshooting the $0.16 budget cap!
    out2 = sm.resume_run(out1.run_id)
    assert out2.status == "paused_budget"
    assert out2.spent_usd <= 0.16
    assert out2.spent_usd >= 0.12

    # 3) Raise budget and resume -> completes plan, runs failing + fixed experiment, analyzes & builds .pptx!
    out3 = sm.resume_run(out1.run_id, new_max_budget_usd=2.0)
    assert out3.status == "completed", out3.message

    # Verify all tangible research deliverables
    assert workspace.bibtex_path.is_file()
    assert "chen2024_adaptive" in workspace.bibtex_path.read_text(encoding="utf-8")
    assert len(repo.list_citation_claims(verified_only=True)) == 1
    assert len(repo.list_experiments(run_id=out1.run_id)) == 2
    assert len(repo.list_failures(run_id=out1.run_id)) >= 1
    assert (workspace.reports_dir / f"run_{out1.run_id}.md").is_file()

    pptx_path = Path(out3.phase_outputs["ppt"]["pptx_path"])
    assert pptx_path.is_file()
    prs = Presentation(str(pptx_path))
    assert len(prs.slides) >= 6

    all_text = []
    pics = 0
    for slide in prs.slides:
        for shape in slide.shapes:
            if shape.shape_type == MSO_SHAPE_TYPE.PICTURE:
                pics += 1
            if shape.has_text_frame:
                all_text.append(shape.text_frame.text)
            if shape.has_table:
                for row in shape.table.rows:
                    for cell in row.cells:
                        all_text.append(cell.text)
    joined = "\n".join(all_text)
    assert pics == 1
    assert "2402.54321" in joined  # Verified arXiv footnote rendered
    assert "Pruning Trial 1" in joined  # Honest failure retrospective included
    lit_service.close()


def test_cli_direct_exp_and_ppt_smoke(
    workspace: WorkspacePaths, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Test real CLI `labclaw exp --script` + `labclaw ppt --no-llm` + `labclaw status --failures`."""
    sample_script = Path(__file__).resolve().parents[1] / "examples" / "sample_experiment.py"
    monkeypatch.chdir(workspace.root)

    res_exp = runner.invoke(
        app, ["exp", "CLI Ablation Smoke", "--script", str(sample_script)]
    )
    assert res_exp.exit_code == 0, res_exp.output

    out_pptx = workspace.reports_dir / "cli_smoke.pptx"
    res_ppt = runner.invoke(
        app, ["ppt", "--days", "7", "--lang", "en", "--no-llm", "--output", str(out_pptx)]
    )
    assert res_ppt.exit_code == 0, res_ppt.output
    assert out_pptx.is_file()

    res_status = runner.invoke(app, ["status", "--failures"])
    assert res_status.exit_code == 0, res_status.output
    with Database(workspace.db_path) as db:
        repo = Repository(db)
        assert len(repo.list_artifacts(kind="figure")) == 1
        assert len(repo.list_artifacts(kind="pptx")) == 1
