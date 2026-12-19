"""
Static context audit engine.

Accepts a path to:
  - A Python file (agent.py, main.py, etc.)
  - A directory (scanned for agent files)
  - A JSONL trace file (--trace flag)

Returns a list of Finding dicts.
"""

from __future__ import annotations
import ast
import json
import re
import os
from pathlib import Path
from dataclasses import dataclass, field
from typing import Any

from agentfoundry._tokenizer import estimate_tokens


BLOAT_TYPES = {
    'prompt':  'Prompt Bloat',
    'history': 'History Bloat',
    'tools':   'Tool Schema Bloat',
    'rag':     'RAG / Retrieval Bloat',
    'cache':   'Cache Prefix Drift',
    'dead':    'Dead Context',
}

@dataclass
class Finding:
    severity: str          # "high" | "medium" | "low"
    category: str          # "system_prompt" | "tools" | "history" | "cache" | "structure"
    title: str
    detail: str
    file: str = ""
    line: int = 0
    estimated_waste_tokens: int = 0
    suggestion: str = ""
    bloat_type: str = ""   # one of BLOAT_TYPES keys
    prune_action: str = "" # concrete trimming step


def bloat_score(findings: list['Finding'], total_tokens: int, budget: int = 16000) -> int:
    """
    Context Bloat Score: 0 (clean) to 100 (severely bloated).
    Combines token over-budget ratio and finding severity.
    Like a credit score — lower is better.
    """
    waste = sum(f.estimated_waste_tokens for f in findings)
    high_count = sum(1 for f in findings if f.severity == 'high')
    med_count  = sum(1 for f in findings if f.severity == 'medium')
    # Score components
    token_ratio = min(1.0, waste / max(budget, 1))
    severity_score = min(1.0, (high_count * 0.25 + med_count * 0.1))
    raw = (token_ratio * 70 + severity_score * 30)
    return min(100, round(raw))


@dataclass
class AuditResult:
    framework: str
    agent_file: str
    findings: list[Finding]
    stats: dict[str, Any]
    total_estimated_tokens: int
    context_bloat_score: int = 0   # 0=clean, 100=severely bloated


# ── Framework detection ────────────────────────────────────────────────────────

FRAMEWORK_SIGNATURES = {
    "langchain":    ["from langchain", "import langchain", "ChatOpenAI", "LLMChain", "AgentExecutor"],
    "openai-agents":["from openai", "agents.Agent", "Runner.run", "openai.agents"],
    "google-adk":   ["from google.adk", "import google.adk", "genkit", "google-adk"],
    "anthropic":    ["from anthropic", "import anthropic", "anthropic.Anthropic"],
    "crewai":       ["from crewai", "import crewai", "CrewAI", "Crew("],
    "llamaindex":   ["from llama_index", "import llama_index", "VectorStoreIndex"],
}

def detect_framework(source: str) -> str:
    for fw, sigs in FRAMEWORK_SIGNATURES.items():
        if any(sig in source for sig in sigs):
            return fw
    return "unknown"


# ── File discovery ─────────────────────────────────────────────────────────────

AGENT_FILENAMES = [
    "agent.py", "main.py", "app.py", "run.py", "bot.py",
    "assistant.py", "chatbot.py", "pipeline.py", "workflow.py",
]

def find_agent_files(path: Path) -> list[Path]:
    """Find agent Python files in a directory."""
    if path.is_file():
        return [path]

    found = []
    # Priority: known agent filenames first
    for name in AGENT_FILENAMES:
        p = path / name
        if p.exists():
            found.append(p)

    # Then any .py files not in venv/node_modules
    if not found:
        skip = {".venv", "venv", "env", ".env", "node_modules", "__pycache__", ".git", "dist", "build"}
        for py in path.rglob("*.py"):
            if not any(part in skip for part in py.parts):
                found.append(py)
                if len(found) >= 5:
                    break

    return found


# ── AST analysis ───────────────────────────────────────────────────────────────

def extract_strings_from_ast(source: str) -> list[tuple[int, str]]:
    """Extract string literals (potential system prompts) with line numbers."""
    results = []
    try:
        tree = ast.parse(source)
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                if len(node.value) > 100:  # only substantial strings
                    results.append((node.lineno, node.value))
    except SyntaxError:
        pass
    return results


def extract_tool_definitions(source: str) -> list[str]:
    """Find tool/function definitions passed to LLM."""
    tools = []
    # @tool decorator pattern
    tools += re.findall(r'@(?:tool|function_tool|BaseTool)\s*\ndef\s+(\w+)', source)
    # tools=[...] assignment
    matches = re.findall(r'tools\s*=\s*\[([^\]]+)\]', source)
    for m in matches:
        tools += re.findall(r'\b(\w+)\b', m)
    return list(set(tools))


# ── Findings generators ────────────────────────────────────────────────────────

def check_system_prompt(strings: list[tuple[int, str]], fname: str) -> list[Finding]:
    findings = []
    system_prompt_patterns = [
        r'system\s*prompt', r'system_prompt', r'system_message',
        r'You are', r'your role', r'assistant.*instructions',
    ]
    for lineno, s in strings:
        is_system = any(re.search(p, s, re.I) for p in system_prompt_patterns) or len(s) > 500
        if not is_system:
            continue
        tokens = estimate_tokens(s)
        if tokens > 4000:
            findings.append(Finding(
                severity="high", category="system_prompt",
                title="[PROMPT BLOAT] Oversized system prompt",
                detail=f"System prompt is ~{tokens:,} tokens — {tokens//2000}x over recommended. This is Prompt Bloat: static instructions loaded on every single call, multiplying your LLM bill.",
                file=fname, line=lineno,
                estimated_waste_tokens=max(0, tokens - 2000),
                suggestion="Compress to under 2,000 tokens. Move stable domain knowledge to L1. Use Skillify for RAG-based retrieval of less-frequent rules.",
                bloat_type="prompt",
                prune_action=f"Trim system prompt from {tokens:,} → 2,000 tokens. Saves ~{max(0,tokens-2000):,} tokens per call.",
            ))
        elif tokens > 2000:
            findings.append(Finding(
                severity="medium", category="system_prompt",
                title="[PROMPT BLOAT] Large system prompt",
                detail=f"System prompt is ~{tokens:,} tokens. Some instructions may not be needed on every turn.",
                file=fname, line=lineno,
                estimated_waste_tokens=max(0, tokens - 1500),
                suggestion="Move static domain knowledge to L1 cached knowledge and retrieve selectively.",
                bloat_type="prompt",
                prune_action=f"Move seldom-used rules to Skillify (L4 retrieval). Target: <1,500 tokens in system prompt.",
            ))
        # Check for timestamps (cache-busting)
        if re.search(r'\{.*(?:date|time|now|today).*\}|datetime\.now|time\.time\(\)', s, re.I):
            findings.append(Finding(
                severity="medium", category="cache",
                title="[CACHE PREFIX DRIFT] Dynamic timestamp in system prompt",
                detail="Timestamps in the system prompt invalidate the KV cache prefix on every call. You pay cache-write rates every turn instead of cheap cache-read rates.",
                file=fname, line=lineno,
                estimated_waste_tokens=0,
                suggestion="Move the timestamp to L2 (active task context) so the stable L0/L1 prefix stays cacheable.",
                bloat_type="cache",
                prune_action="Move `{today}` / `datetime.now()` to the user message or L2 task context. Keep L0/L1 fully static.",
            ))
    return findings


def check_history(source: str, fname: str) -> list[Finding]:
    findings = []
    # Pattern: messages/history passed without truncation
    unbounded_patterns = [
        (r'messages\s*=\s*(?:self\.)?(?:messages|history|chat_history)\b(?!\[)',
         "[HISTORY BLOAT] Unbounded message history",
         "Passing the full message list without a cap is History Bloat: context grows unbounded. At 50+ turns this can exceed your entire token budget."),
        (r'chat_history\.messages\b(?!\[)',
         "Unbounded chat history",
         "chat_history.messages without a slice passes all previous turns to the model."),
    ]
    for pattern, title, detail in unbounded_patterns:
        for m in re.finditer(pattern, source):
            lineno = source[:m.start()].count('\n') + 1
            findings.append(Finding(
                severity="high", category="history",
                title=title, detail=detail,
                file=fname, line=lineno,
                estimated_waste_tokens=4000,
                suggestion="Cap history with [-20:] or use CME's compaction (compact_at_percent=70). Set history.recent_token_budget=2000 in your context policy.",
                bloat_type="history",
                prune_action="Apply sliding window: keep last 20 turns. Summarise older turns via CME compaction. Saves 3,000–8,000 tokens per call in long sessions.",
            ))
    return findings


def check_tools(tool_names: list[str], source: str, fname: str) -> list[Finding]:
    findings = []
    if len(tool_names) > 15:
        findings.append(Finding(
            severity="medium", category="tools",
            title=f"[TOOL SCHEMA BLOAT] {len(tool_names)} tools loaded every call",
            detail=f"Loading all {len(tool_names)} tool schemas on every call. Each schema ~80–200 tokens. Most tools are never used in a given turn — this is Tool Schema Bloat.",
            file=fname, line=0,
            estimated_waste_tokens=len(tool_names) * 80,
            suggestion="Use selective tool loading: only include tools relevant to the current task. CME's tool budget (max_schema_tokens=500) enforces this automatically.",
            bloat_type="tools",
            prune_action=f"Load only 3–5 tools per call based on task type. Saves ~{(len(tool_names)-5)*80:,} tokens/call. Use CME tool router or task-type classification.",
        ))
    # Check for preload_all pattern
    if 'preload_all' in source or 'load_tools()' in source:
        findings.append(Finding(
            severity="low", category="tools",
            title="Possible eager tool loading",
            detail="Detected pattern that may load all tools upfront. Consider deferred/selective tool loading.",
            file=fname, line=0,
            estimated_waste_tokens=500,
            suggestion="Load tools lazily based on task type. Use CME's tools.preload_all=false setting.",
        ))
    return findings


def check_missing_cme(source: str, fname: str) -> list[Finding]:
    findings = []
    if 'agentfoundry' not in source and 'cme' not in source.lower():
        findings.append(Finding(
            severity="low", category="structure",
            title="CME not instrumented",
            detail="No AgentFoundry CME instrumentation detected. Context budget, caching and FinOps tracking are unavailable.",
            file=fname, line=0,
            estimated_waste_tokens=0,
            suggestion="Add: from agentfoundry import CME; cme = CME.from_policy('balanced'). Then wrap your LLM call with cme.compile(messages).",
        ))
    return findings


# ── Trace audit ────────────────────────────────────────────────────────────────

def audit_trace(trace_path: Path) -> AuditResult:
    """Audit a JSONL runtime trace file."""
    messages_all, tools_all, system_all = [], [], []

    with open(trace_path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue

            if 'messages' in event:
                messages_all.extend(event['messages'])
            if 'tools' in event:
                tools_all.extend(event['tools'])
            if 'system' in event:
                system_all.append(event['system'])

    # Build a synthetic source for analysis
    combined_system = '\n'.join(system_all)
    findings = []

    sys_tokens = estimate_tokens(combined_system)
    if sys_tokens > 2000:
        findings.append(Finding(
            severity="high" if sys_tokens > 4000 else "medium",
            category="system_prompt",
            title=f"System prompt is {sys_tokens:,} tokens",
            detail="Extracted from runtime trace.",
            estimated_waste_tokens=max(0, sys_tokens - 2000),
            suggestion="Compress system prompt. See agentfoundry.me/context-doctor",
        ))

    if len(messages_all) > 50:
        findings.append(Finding(
            severity="high", category="history",
            title=f"Unbounded history: {len(messages_all)} messages in trace",
            detail="History grows unbounded — no compaction detected.",
            estimated_waste_tokens=estimate_tokens('\n'.join(str(m) for m in messages_all[20:])),
            suggestion="Enable CME compaction at 70% utilization.",
        ))

    total = sys_tokens + estimate_tokens('\n'.join(str(m) for m in messages_all))
    return AuditResult(
        framework="trace",
        agent_file=str(trace_path),
        findings=findings,
        stats={"system_tokens": sys_tokens, "message_count": len(messages_all), "tool_count": len(tools_all)},
        total_estimated_tokens=total,
    )


# ── Main audit entry point ─────────────────────────────────────────────────────

def audit_path(path: Path, trace: bool = False) -> AuditResult:
    """Audit a path (file, directory, or trace)."""
    if trace or path.suffix == '.jsonl':
        return audit_trace(path)

    files = find_agent_files(path)
    if not files:
        return AuditResult(
            framework="unknown", agent_file=str(path),
            findings=[Finding(
                severity="low", category="structure",
                title="No agent files found",
                detail=f"No Python agent files found in {path}. Try pointing to a specific file: agentfoundry audit agent.py",
                suggestion="Pass the path to your agent Python file directly.",
            )],
            stats={}, total_estimated_tokens=0,
        )

    all_findings = []
    total_tokens = 0
    framework = "unknown"

    for fpath in files[:3]:  # analyze up to 3 files
        try:
            source = fpath.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue

        fw = detect_framework(source)
        if fw != "unknown":
            framework = fw

        strings = extract_strings_from_ast(source)
        tools = extract_tool_definitions(source)
        fname = str(fpath.relative_to(path) if path.is_dir() else fpath)

        all_findings += check_system_prompt(strings, fname)
        all_findings += check_history(source, fname)
        all_findings += check_tools(tools, source, fname)
        all_findings += check_missing_cme(source, fname)

        total_tokens += sum(estimate_tokens(s) for _, s in strings)

    stats = {
        "files_analyzed": len(files[:3]),
        "framework": framework,
        "estimated_input_tokens": total_tokens,
    }

    score = bloat_score(all_findings, total_tokens)
    # Add bloat summary to stats
    bloat_breakdown = {}
    for f in all_findings:
        if f.bloat_type:
            bt = BLOAT_TYPES.get(f.bloat_type, f.bloat_type)
            bloat_breakdown[bt] = bloat_breakdown.get(bt, 0) + f.estimated_waste_tokens
    stats["context_bloat_score"] = score
    stats["bloat_breakdown"] = bloat_breakdown
    stats["total_waste_tokens"] = sum(f.estimated_waste_tokens for f in all_findings)

    return AuditResult(
        framework=framework,
        agent_file=str(files[0]),
        findings=all_findings,
        stats=stats,
        total_estimated_tokens=total_tokens,
        context_bloat_score=score,
    )
