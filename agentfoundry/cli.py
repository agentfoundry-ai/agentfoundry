"""
AgentFoundry CLI

Usage:
  agentfoundry audit <path>              # audit a file or directory
  agentfoundry audit agent.py            # audit a specific Python file
  agentfoundry audit . --trace run.jsonl # audit a runtime trace
  agentfoundry optimize <path> --dry-run # show proposed changes (no writes)
  agentfoundry optimize <path>           # apply changes (requires confirmation)
"""

from __future__ import annotations
import sys
from pathlib import Path

import click
from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from rich import box
from rich.text import Text

from agentfoundry.audit import audit_path
from agentfoundry.optimize import optimize_path

console = Console()

SEVERITY_COLOR = {"high": "red", "medium": "yellow", "low": "blue"}
SEVERITY_ICON  = {"high": "✗", "medium": "⚠", "low": "ℹ"}


def _print_header():
    console.print()
    console.print("[bold green]AgentFoundry[/bold green] [dim]CME · context, memory & cost-control[/dim]")
    console.print("[dim]agentfoundry.me · github.com/agentfoundry-ai/agentfoundry[/dim]")
    console.print()


@click.group()
@click.version_option("0.1.0", prog_name="agentfoundry")
def main():
    """AgentFoundry CME — inspect, optimize and govern your AI agents."""
    pass


@main.command()
@click.argument("path", default=".", type=click.Path(exists=True))
@click.option("--trace", type=click.Path(exists=True), default=None,
              help="Path to a JSONL runtime trace file instead of source code.")
@click.option("--format", "fmt", type=click.Choice(["text", "json"]), default="text")
def audit(path: str, trace: str | None, fmt: str):
    """
    Audit an agent's context usage.

    PATH can be:
      - A Python file:   agentfoundry audit agent.py
      - A directory:     agentfoundry audit ./my-project/
      - Current dir:     agentfoundry audit .

    With --trace, analyze a JSONL runtime trace instead of source:
      agentfoundry audit . --trace ./run.jsonl
    """
    _print_header()
    target = Path(trace) if trace else Path(path)

    with console.status(f"[dim]Analyzing {target}...[/dim]"):
        result = audit_path(target, trace=bool(trace))

    if fmt == "json":
        import json
        import dataclasses
        click.echo(json.dumps({
            "framework": result.framework,
            "agent_file": result.agent_file,
            "total_estimated_tokens": result.total_estimated_tokens,
            "stats": result.stats,
            "findings": [dataclasses.asdict(f) for f in result.findings],
        }, indent=2))
        return

    # ── Text output ──
    console.print(f"[bold]Framework:[/bold] [cyan]{result.framework}[/cyan]  "
                  f"[bold]File:[/bold] [dim]{result.agent_file}[/dim]  "
                  f"[bold]~Tokens:[/bold] [yellow]{result.total_estimated_tokens:,}[/yellow]")

    # Context Bloat Score — the headline metric
    score = result.context_bloat_score
    score_color = "green" if score < 20 else "yellow" if score < 50 else "red"
    score_label = "Clean" if score < 20 else "Moderate bloat" if score < 50 else "Severe bloat"
    waste = result.stats.get("total_waste_tokens", 0)
    console.print()
    console.print(Panel(
        f"[bold {score_color}]Context Bloat Score: {score}/100[/bold {score_color}]  [{score_color}]{score_label}[/{score_color}]\n\n"
        + (f"[dim]Estimated excess context: ~[bold]{waste:,}[/bold] tokens/call[/dim]\n"
           if waste else "")
        + (f"[dim]Bloat breakdown: "
           + ", ".join(f"{bt}: {tok:,} tok" for bt, tok in result.stats.get("bloat_breakdown", {}).items())
           + "[/dim]" if result.stats.get("bloat_breakdown") else ""),
        title="[bold]Context Bloat Diagnosis[/bold]",
        border_style=score_color,
    ))
    console.print()

    if not result.findings:
        console.print(Panel(
            "[green]✓ No issues found in source code.[/green]\n\n"
            "[dim]Static analysis only reads Python string literals and known variable patterns.\n"
            "If your system prompt lives in a config file, database, or env var, it won't appear here.\n\n"
            "[bold]For a real analysis, capture a runtime trace:[/bold]\n"
            "  1. Add a one-line trace wrapper around your LLM call (see agentfoundry.me/quickstart)\n"
            "  2. Run: [bold cyan]agentfoundry audit . --trace your-trace.jsonl[/bold cyan]\n\n"
            "Runtime traces show actual token counts, real system prompt size, and conversation history.[/dim]",
            border_style="dim"
        ))
        return

    # Group by severity
    for severity in ("high", "medium", "low"):
        fs = [f for f in result.findings if f.severity == severity]
        if not fs:
            continue
        color = SEVERITY_COLOR[severity]
        icon  = SEVERITY_ICON[severity]
        for f in fs:
            loc = f" [dim]{f.file}:{f.line}[/dim]" if f.file and f.line else ""
            waste = f" [dim](~{f.estimated_waste_tokens:,} tok waste)[/dim]" if f.estimated_waste_tokens else ""
            console.print(f"  [{color}]{icon}[/{color}] [bold]{f.title}[/bold]{loc}{waste}")
            console.print(f"     [dim]{f.detail}[/dim]")
            if f.prune_action:
                console.print(f"     [cyan]✂ Prune:[/cyan] [dim]{f.prune_action}[/dim]")
            elif f.suggestion:
                console.print(f"     [green]→[/green] [dim]{f.suggestion}[/dim]")
            console.print()

    total_waste = sum(f.estimated_waste_tokens for f in result.findings)
    if total_waste > 0:
        console.print(f"[bold yellow]Estimated excess context:[/bold yellow] ~{total_waste:,} tokens/call")
    console.print()
    console.print("Run [bold]agentfoundry optimize[/bold] [dim]<path> --dry-run[/dim] to see proposed changes.")
    console.print()


@main.command(name="trace-helper")
@click.option("--framework", default="generic", type=click.Choice(["generic","langchain","anthropic","openai","custom"]),
              help="Framework your agent uses.")
def trace_helper(framework: str):
    """
    Print a copy-paste trace wrapper for capturing runtime LLM calls.

    Run this, copy the output into your agent code, then:
      agentfoundry audit . --trace sam-ai-trace.jsonl

    This gives real token counts, real system prompt size, and real history —
    not estimates from static analysis.
    """
    _print_header()
    console.print("[bold]Copy this into your agent code:[/bold]\n")

    generic = '''\
import json, time

def _af_trace(messages, system="", tools=None, **kwargs):
    """AgentFoundry trace wrapper — captures one LLM call."""
    with open("agentfoundry-trace.jsonl", "a") as _f:
        _f.write(json.dumps({
            "ts": time.time(),
            "system": system,
            "messages": messages,
            "tools": tools or [],
        }) + "\\n")

# ── Wrap your existing LLM call ──────────────────────────────────────────────
# BEFORE (example):
#   response = client.messages.create(system=SYSTEM, messages=history, ...)
#
# AFTER:
#   _af_trace(history, system=SYSTEM)
#   response = client.messages.create(system=SYSTEM, messages=history, ...)
# ─────────────────────────────────────────────────────────────────────────────
# Then run:  agentfoundry audit . --trace agentfoundry-trace.jsonl
'''

    langchain = '''\
# Add this callback to your LangChain LLM or chain:
from langchain.callbacks.base import BaseCallbackHandler
import json, time

class AFTraceCallback(BaseCallbackHandler):
    def on_llm_start(self, serialized, prompts, **kwargs):
        with open("agentfoundry-trace.jsonl", "a") as f:
            f.write(json.dumps({"ts": time.time(), "system": prompts[0] if prompts else "", "messages": []}) + "\\n")

# Then:  llm = ChatOpenAI(callbacks=[AFTraceCallback()])
# Then:  agentfoundry audit . --trace agentfoundry-trace.jsonl
'''

    snippets = {"generic": generic, "langchain": langchain, "anthropic": generic, "openai": generic, "custom": generic}
    console.print(snippets.get(framework, generic))
    console.print("[dim]After capturing a trace run:[/dim]")
    console.print("  [bold cyan]agentfoundry audit . --trace agentfoundry-trace.jsonl[/bold cyan]\n")


@main.command()
@click.argument("path", default=".", type=click.Path(exists=True))
@click.option("--dry-run", is_flag=True, default=True, help="Preview changes without applying them (default: on).")
@click.option("--apply", is_flag=True, default=False, help="Apply changes after confirmation.")
def optimize(path: str, dry_run: bool, apply: bool):
    """
    Propose or apply context optimizations.

    PATH can be:
      - A Python file:   agentfoundry optimize agent.py --dry-run
      - A directory:     agentfoundry optimize ./my-project/ --dry-run
      - Current dir:     agentfoundry optimize . --dry-run

    By default, --dry-run is on. Use --apply to write changes (with confirmation).
    """
    _print_header()
    target = Path(path)

    with console.status(f"[dim]Analyzing {target}...[/dim]"):
        result, proposals = optimize_path(target)

    if not proposals:
        console.print(Panel("[green]✓ No optimization proposals.[/green] Context looks efficient.",
                            border_style="green"))
        return

    console.print(f"[bold]Proposed changes[/bold] [dim](dry-run — no files modified)[/dim]" if dry_run
                  else f"[bold]Proposed changes[/bold]")
    console.print()

    table = Table(box=box.SIMPLE_HEAD, show_header=True, header_style="bold dim")
    table.add_column("Change", style="white", min_width=28)
    table.add_column("Category", style="dim")
    table.add_column("Saves", style="green", justify="right")
    table.add_column("Action", style="dim", min_width=36)

    total_savings = 0
    for p in proposals:
        table.add_row(
            p.action,
            p.category,
            f"~{p.savings_tokens:,} tok",
            p.apply_instruction[:60] + ("..." if len(p.apply_instruction) > 60 else ""),
        )
        total_savings += p.savings_tokens

    console.print(table)
    console.print(f"\n[bold green]Total estimated savings:[/bold green] ~{total_savings:,} tokens/call")
    console.print()

    if dry_run and not apply:
        console.print("[dim]Run with [bold]--apply[/bold] to apply changes (with confirmation).[/dim]")
    elif apply:
        if click.confirm("Apply these changes to your agent files?"):
            console.print("[yellow]  Auto-apply not yet implemented in v0.1.[/yellow]")
            console.print("   Copy the action instructions above and apply manually,")
            console.print("   or open the file in AgentFoundry Studio: https://agentfoundry.me/awe")
    console.print()


@main.command()
@click.option("--suite", default="quickstart", help="Benchmark suite to run.")
@click.option("--baseline/--no-baseline", default=True)
def benchmark(suite: str, baseline: bool):
    """Run ContextBench benchmarks. See agentfoundry.me/benchmarks for methodology."""
    _print_header()
    console.print(f"[bold]ContextBench[/bold] suite=[cyan]{suite}[/cyan]")
    console.print()
    console.print("[yellow]  Benchmark runner requires provider API keys and will incur token costs.[/yellow]")
    console.print("   Review methodology and expected costs: https://agentfoundry.me/benchmarks")
    console.print()
    console.print("Full benchmark coming in v0.2. Subscribe for updates:")
    console.print("   [dim]github.com/agentfoundry-ai/agentfoundry/discussions[/dim]")
    console.print()
