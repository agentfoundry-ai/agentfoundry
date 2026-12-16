import json

from click.testing import CliRunner

from agentfoundry.cli import main


def test_audit_output_writes_json_report(tmp_path):
    agent = tmp_path / "agent.py"
    agent.write_text("print('hello')\n", encoding="utf-8")
    report = tmp_path / "report.json"

    result = CliRunner().invoke(
        main,
        ["audit", str(agent), "--format", "json", "--output", str(report)],
    )

    assert result.exit_code == 0, result.output
    assert f"Report saved to {report}" in result.output
    data = json.loads(report.read_text(encoding="utf-8"))
    assert data["framework"] == "unknown"
    assert "findings" in data
