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


@dataclass
class AuditResult:
    framework: str
    agent_file: str
    findings: list[Finding]
    stats: dict[str, Any]
    total_estimated_tokens: int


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
                title="Oversized system prompt",
                detail=f"System prompt is ~{tokens:,} tokens. Prompts over 4,000 tokens significantly increase baseline cost on every call.",
                file=fname, line=lineno,
                estimated_waste_tokens=max(0, tokens - 2000),
                suggestion="Compress to under 2,000 tokens. Move stable domain knowledge to L1. Use Skillify for RAG-based retrieval of less-frequent rules.",
            ))
        elif tokens > 2000:
            findings.append(Finding(
                severity="medium", category="system_prompt",
                title="Large system prompt",
                detail=f"System prompt is ~{tokens:,} tokens. Consider whether all instructions are needed on every turn.",
                file=fname, line=lineno,
                estimated_waste_tokens=max(0, tokens - 1500),
                suggestion="Move static domain knowledge (product catalogues, regulations) to L1 cached knowledge and retrieve selectively.",
            ))
        # Check for timestamps (cache-busting)
        if re.search(r'\{.*(?:date|time|now|today).*\}|datetime\.now|time\.time\(\)', s, re.I):
            findings.append(Finding(
                severity="medium", category="cache",
                title="Dynamic timestamp in system prompt",
                detail="Timestamps in the system prompt invalidate the KV cache prefix on every call. You pay cache-write rates every turn instead of cheap cache-read rates.",
                file=fname, line=lineno,
                estimated_waste_tokens=0,
                suggestion="Move the timestamp to L2 (active task context) so the stable L0/L1 prefix stays cacheable.",
            ))
    return findings


def check_history(source: str, fname: str) -> list[Finding]:
    findings = []
    # Pattern: messages/history passed without truncation
    unbounded_patterns = [
        (r'messages\s*=\s*(?:self\.)?(?:messages|history|chat_history)\b(?!\[)',
         "Unbounded message history",
         "Passing the full message list without a cap loads all history every call. At 50+ turns this can consume thousands of tokens of your context budget."),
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
            ))
    return findings


def check_tools(tool_names: list[str], source: str, fname: str) -> list[Finding]:
    findings = []
    if len(tool_names) > 15:
        findings.append(Finding(
            severity="medium", category="tools",
            title=f"High tool count ({len(tool_names)} tools)",
            detail=f"Loading {len(tool_names)} tool schemas every call. Each schema adds tokens. Unused tool schemas are pure waste.",
            file=fname, line=0,
            estimated_waste_tokens=len(tool_names) * 80,
            suggestion="Use selective tool loading: only include tools relevant to the current task. CME's tool budget (max_schema_tokens=500) enforces this automatically.",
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


TOOL_RESULT_CHAR_BUDGET = 2000
_CONTEXT_NAMES = {"context", "ctx", "prompt_context", "tool_context", "context_window"}
_CAP_CALLS = ("truncate", "cap", "limit", "shorten", "clip")


def _is_capped(node: ast.AST) -> bool:
    """True when `node` visibly bounds its size: a slice with an upper
    bound (``result[:2000]``) or a truncation-style helper call."""
    if isinstance(node, ast.Subscript) and isinstance(node.slice, ast.Slice):
        return node.slice.upper is not None
    if isinstance(node, ast.Call):
        func = node.func
        name = func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", "")
        return any(name.lower().startswith(cap) for cap in _CAP_CALLS)
    return False


def _target_names(node: ast.AST) -> list[str]:
    if isinstance(node, ast.Name):
        return [node.id]
    if isinstance(node, ast.Attribute):
        return [node.attr]
    if isinstance(node, (ast.Tuple, ast.List)):
        return [name for elt in node.elts for name in _target_names(elt)]
    return []


def check_tool_results(source: str, fname: str) -> list[Finding]:
    """Flag tool/function results flowing into context with no size cap.

    A result assigned to a context variable (or appended to the message
    list as tool content) without a slice/truncation helper can consume
    the whole context budget; a literal over the 2,000-char budget
    assigned the same way, or returned from a ``@tool`` function, is
    already known to be over budget.
    """
    findings = []
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return findings

    def flag(lineno: int, detail: str, waste: int) -> None:
        findings.append(Finding(
            severity="medium", category="tools",
            title="Unbounded tool result",
            detail=detail,
            file=fname, line=lineno,
            estimated_waste_tokens=waste,
            suggestion="Cap tool results before they enter context, e.g. result[:2000] or a truncate helper, and summarise anything longer.",
        ))

    for node in ast.walk(tree):
        # context = some_tool(...) / context = "x" * 3000-style literal
        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            names = [n for t in targets for n in _target_names(t)]
            if not any(n.lower() in _CONTEXT_NAMES for n in names) or node.value is None:
                continue
            value = node.value
            if isinstance(value, ast.Constant) and isinstance(value.value, str):
                if len(value.value) > TOOL_RESULT_CHAR_BUDGET:
                    flag(node.lineno,
                         f"A {len(value.value):,}-char string is assigned to context, over the {TOOL_RESULT_CHAR_BUDGET:,}-char tool-result budget.",
                         max(0, estimate_tokens(value.value) - TOOL_RESULT_CHAR_BUDGET // 4))
            elif isinstance(value, ast.Call) and not _is_capped(value):
                flag(node.lineno,
                     "A function/tool result is assigned to context with no size cap; a large return value can consume the entire context budget.",
                     TOOL_RESULT_CHAR_BUDGET // 4)
        # messages.append({"role": "tool", "content": result}) uncapped
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) \
                and node.func.attr == "append" and node.args:
            arg = node.args[0]
            if isinstance(arg, ast.Dict):
                for key, val in zip(arg.keys, arg.values):
                    if isinstance(key, ast.Constant) and key.value == "content" \
                            and isinstance(val, (ast.Call, ast.Name)) and not _is_capped(val):
                        flag(node.lineno,
                             "Tool content is appended to the message list with no size cap; a large result can consume the entire context budget.",
                             TOOL_RESULT_CHAR_BUDGET // 4)
        # @tool def f(): return "<over-budget literal>"
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            decorators = {getattr(d, "id", getattr(d, "attr", "")) for d in node.decorator_list}
            if not decorators & {"tool", "function_tool"}:
                continue
            for sub in ast.walk(node):
                if isinstance(sub, ast.Return) and isinstance(sub.value, ast.Constant) \
                        and isinstance(sub.value.value, str) \
                        and len(sub.value.value) > TOOL_RESULT_CHAR_BUDGET:
                    flag(sub.lineno,
                         f"Tool '{node.name}' returns a {len(sub.value.value):,}-char string, over the {TOOL_RESULT_CHAR_BUDGET:,}-char tool-result budget.",
                         max(0, estimate_tokens(sub.value.value) - TOOL_RESULT_CHAR_BUDGET // 4))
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
        all_findings += check_tool_results(source, fname)
        all_findings += check_missing_cme(source, fname)

        total_tokens += sum(estimate_tokens(s) for _, s in strings)

    stats = {
        "files_analyzed": len(files[:3]),
        "framework": framework,
        "estimated_input_tokens": total_tokens,
    }

    return AuditResult(
        framework=framework,
        agent_file=str(files[0]),
        findings=all_findings,
        stats=stats,
        total_estimated_tokens=total_tokens,
    )
