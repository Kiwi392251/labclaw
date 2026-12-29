"""Tests for zero-key offline `labclaw demo` and zero-dependency JSON-RPC 2.0 MCP Server."""

from __future__ import annotations

import io
import json
from pathlib import Path

from pptx import Presentation
from pptx.enum.shapes import MSO_SHAPE_TYPE
from typer.testing import CliRunner

from labclaw.cli import app
from labclaw.mcp_server import LabClawMCPServer

runner = CliRunner()


def test_cli_demo_runs_offline_and_produces_complete_pptx(tmp_path: Path) -> None:
    demo_dir = tmp_path / "demo_run"
    res = runner.invoke(app, ["demo", "--dir", str(demo_dir), "--lang", "zh", "--cite-style", "apa7"])
    assert res.exit_code == 0, res.output

    pptx_path = demo_dir / "group_meeting_demo.pptx"
    spec_path = demo_dir / "group_meeting_demo.spec.json"
    assert pptx_path.is_file()
    assert spec_path.is_file()

    # Verify CLI `labclaw render <spec.json>` re-renders with new theme cleanly
    rerender_out = tmp_path / "rerendered.pptx"
    r_res = runner.invoke(
        app,
        ["render", str(spec_path), "--theme", "academic_green", "--output", str(rerender_out)],
    )
    assert r_res.exit_code == 0, r_res.output
    assert rerender_out.is_file()

    prs = Presentation(str(pptx_path))
    assert len(prs.slides) >= 7
    pics = sum(
        1
        for slide in prs.slides
        for shape in slide.shapes
        if shape.shape_type == MSO_SHAPE_TYPE.PICTURE
    )
    assert pics == 1


def test_mcp_server_stdio_initialize_list_and_tool_calls(tmp_path: Path) -> None:
    # Prepare a quick demo directory first so MCP tools operate on real files offline
    demo_dir = tmp_path / "mcp_project"
    res = runner.invoke(app, ["demo", "--dir", str(demo_dir), "--lang", "en"])
    assert res.exit_code == 0, res.output

    out_pptx = tmp_path / "mcp_weekly.pptx"
    requests = [
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2024-11-05"}},
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        {"jsonrpc": "2.0", "id": 2, "method": "ping"},
        {"jsonrpc": "2.0", "id": 3, "method": "tools/list"},
        {
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": {
                "name": "labclaw_scan_project_evidence",
                "arguments": {"project_dir": str(demo_dir), "days": 7, "offline": True},
            },
        },
        {
            "jsonrpc": "2.0",
            "id": 5,
            "method": "tools/call",
            "params": {
                "name": "labclaw_weekly_ppt",
                "arguments": {
                    "project_dir": str(demo_dir),
                    "days": 7,
                    "lang": "en",
                    "cite_style": "gbt7714",
                    "offline": True,
                    "output_path": str(out_pptx),
                },
            },
        },
        {
            "jsonrpc": "2.0",
            "id": 6,
            "method": "tools/call",
            "params": {
                "name": "labclaw_verify_file_citations",
                "arguments": {"file_path": str(demo_dir / "papers" / "references.bib"), "offline": True},
            },
        },
        {
            "jsonrpc": "2.0",
            "id": 7,
            "method": "tools/call",
            "params": {"name": "nonexistent_tool", "arguments": {}},
        },
        {
            "jsonrpc": "2.0",
            "id": 8,
            "method": "tools/call",
            "params": {
                "name": "labclaw_edit_slide",
                "arguments": {
                    "spec_path": str(out_pptx.with_suffix(".spec.json")),
                    "action": "update",
                    "slide_index": 5,
                    "updates": {"takeaway": "INT4 + 4 sinks saves 72% KV memory at 2.22x speedup."},
                    "theme": "academic_green",
                },
            },
        },
        {
            "jsonrpc": "2.0",
            "id": 9,
            "method": "tools/call",
            "params": {
                "name": "labclaw_edit_slide",
                "arguments": {
                    "spec_path": str(out_pptx.with_suffix(".spec.json")),
                    "action": "delete",
                    "slide_index": 3,
                },
            },
        },
        {
            "jsonrpc": "2.0",
            "id": 10,
            "method": "tools/call",
            "params": {
                "name": "labclaw_render_deck_spec",
                "arguments": {
                    "spec_path": str(out_pptx.with_suffix(".spec.json")),
                    "theme": "academic_purple",
                },
            },
        },
    ]

    in_stream = io.StringIO("\n".join(json.dumps(r) for r in requests) + "\n")
    out_stream = io.StringIO()

    server = LabClawMCPServer(default_cwd=tmp_path)
    server.serve_stdio(in_stream=in_stream, out_stream=out_stream)

    responses = [json.loads(line) for line in out_stream.getvalue().splitlines() if line.strip()]
    # Notification produces no response -> 10 responses for ids 1..10
    assert [r["id"] for r in responses] == [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]

    # 1) initialize
    assert responses[0]["result"]["serverInfo"]["name"] == "labclaw"

    # 3) tools/list
    tool_names = {t["name"] for t in responses[2]["result"]["tools"]}
    assert {
        "labclaw_scan_project_evidence",
        "labclaw_weekly_ppt",
        "labclaw_edit_slide",
        "labclaw_render_deck_spec",
        "labclaw_verify_file_citations",
        "labclaw_search_verify_papers",
        "labclaw_read_paper_fulltext",
        "labclaw_run_experiment",
    }.issubset(tool_names)

    # 4) scan project evidence
    scan_payload = json.loads(responses[3]["result"]["content"][0]["text"])
    assert responses[3]["result"]["isError"] is False
    assert scan_payload["kpis"]["experiments_total"] >= 2
    assert scan_payload["kpis"]["failures"] >= 2

    # 5) weekly ppt (saves editable .spec.json sidecar!)
    ppt_payload = json.loads(responses[4]["result"]["content"][0]["text"])
    assert ppt_payload["ok"] is True
    assert Path(ppt_payload["pptx_path"]).is_file()
    assert Path(ppt_payload["spec_path"]).is_file()
    initial_slides = ppt_payload["slide_count"]
    assert initial_slides >= 7

    # 6) verify file citations (offline)
    ver_payload = json.loads(responses[5]["result"]["content"][0]["text"])
    assert ver_payload["total"] == 3

    # 7) unknown tool returns structured MCP isError=True without crashing loop
    assert responses[6]["result"]["isError"] is True

    # 8) conversational edit: update slide 5 takeaway + retheme
    edit1 = json.loads(responses[7]["result"]["content"][0]["text"])
    assert responses[7]["result"]["isError"] is False
    assert edit1["ok"] is True
    assert edit1["theme"] == "academic_green"

    # 9) conversational edit: delete slide 3
    edit2 = json.loads(responses[8]["result"]["content"][0]["text"])
    assert responses[8]["result"]["isError"] is False
    assert edit2["slide_count"] == initial_slides - 1

    # 10) direct spec re-render with theme override
    rerender = json.loads(responses[9]["result"]["content"][0]["text"])
    assert responses[9]["result"]["isError"] is False
    assert rerender["theme"] == "academic_purple"
    prs_final = Presentation(str(out_pptx))
    assert len(prs_final.slides) == initial_slides - 1
    all_final_text = "\n".join(
        sh.text_frame.text for sl in prs_final.slides for sh in sl.shapes if sh.has_text_frame
    )
    assert "saves 72% KV memory" in all_final_text
