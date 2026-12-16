# AgentFoundry — Context, Memory & FinOps for AI Agents

**Stop wasting tokens. Own your agent's context.**

AgentFoundry inspects what your agent sends to the LLM, finds unnecessary context, and shows you exactly what it costs today vs what it *should* cost after optimization.

Works with your existing agent. No framework migration. No code changes required to audit.

---

## Choose your path

### Path 1 — Free CLI (no account needed)

Get a Tokenomics + FinOps report in your terminal. Apache-2.0. Zero signup.

```bash
pip install agentfoundry-cme
agentfoundry audit agent.py
```

**What you get:**
- Context breakdown: which tokens are going where (L0 system prompt, L3 history, tools, etc.)
- Findings: oversized prompts, unbounded history, cache-busting timestamps, duplicate tool schemas
- Optimization proposals with estimated token and cost savings
- JSON output for CI: `agentfoundry audit agent.py --format json`

**If your system prompt is in a config file or database** (not a Python string), use the runtime trace:

```bash
# Step 1: Get a trace wrapper for your framework
agentfoundry trace-helper --framework anthropic   # or langchain / openai / custom

# Step 2: Add the wrapper to your code (one function, one call)
# Step 3: Run your agent once to generate the trace
# Step 4: Audit the trace — real token counts, real system prompt size
agentfoundry audit . --trace agentfoundry-trace.jsonl
```

---

### Path 2 — Hosted Studio (free tier + team plans)

**[agentfoundry.me/awe](https://agentfoundry.me/awe)**

The hosted ABF Studio gives you everything in Path 1, plus:

| Capability | What it does |
|---|---|
| **Visual Tokenomics report** | As-is vs optimized cost — $0.038/run → $0.009/run with charts and tier breakdown |
| **FinOps dashboard** | Per-run cost tracking: input · cache reads · cache writes · output — provider-reported, not estimated |
| **Skillify** | Train your agent with domain knowledge (PDFs, CSVs, docs) — no code required |
| **TrustCERT** | Governance gate — evaluate and certify before production deploy |
| **Deploy to any cloud** | GCP · AWS · Azure · Vercel · Kubernetes — one click, TrustCERT gated |
| **Dev + business collab** | Developers and business users share the same agent fleet |
| **API keys** | Call all capabilities programmatically via REST API |

**Connect your agent:**
1. Go to [agentfoundry.me/awe](https://agentfoundry.me/awe)
2. Click "Connect Agent" — choose your access level:
   - 🔒 **Zero IP**: endpoint URL only — we observe telemetry, no code accessed
   - 🔗 **Minimal**: framework SDK middleware — one line added, we see context structure
   - 🔍 **Full analysis**: config/source files — deepest findings
3. View your Tokenomics report and Agent Inspector

**Instrument for ongoing FinOps tracking:**
```python
import os, uuid, httpx

AF_KEY = os.environ["AGENTFOUNDRY_API_KEY"]  # get from agentfoundry.me/awe → API Keys

def af_record(provider, model, usage):
    """Call after every LLM response — feeds the FinOps dashboard."""
    httpx.post(
        "https://agentfoundry.me/api/v1/finops/record",
        headers={"Authorization": f"Bearer {AF_KEY}"},
        json={
            "request_id":        str(uuid.uuid4()),
            "provider":          provider,          # "anthropic" / "openai" / "google"
            "model":             model,
            "input_tokens":      getattr(usage, "input_tokens", None),
            "output_tokens":     getattr(usage, "output_tokens", None),
            "cache_read_tokens": getattr(usage, "cache_read_input_tokens", None),
            "cost_status":       "actual",
        },
        timeout=3,
    )

# After your LLM call:
response = client.messages.create(...)
af_record("anthropic", "claude-3-5-sonnet-20241022", response.usage)
```

---

## Integrations

| Framework | Static audit | Runtime trace | Framework SDK |
|---|---|---|---|
| LangChain | ✅ | ✅ | ✅ |
| OpenAI Agents SDK | ✅ | ✅ | ✅ |
| Google ADK | ✅ | ✅ | ✅ |
| Anthropic (direct) | ✅ | ✅ | ✅ |
| CrewAI | ✅ | 🧪 | 🧪 |
| LlamaIndex | ✅ | 🧪 | Planned |
| Custom / any Python | ✅ | ✅ | ✅ |

**Local runtimes:** Ollama · vLLM · llama.cpp · LM Studio

---

## CLI reference

```bash
agentfoundry audit <file|dir>              # static analysis of agent source
agentfoundry audit . --trace run.jsonl    # runtime trace analysis
agentfoundry audit agent.py --format json  # JSON output for CI
agentfoundry optimize agent.py --dry-run  # preview optimization proposals
agentfoundry trace-helper --framework langchain  # get copy-paste trace wrapper
agentfoundry benchmark --suite quickstart  # run ContextBench (v0.2)
agentfoundry --version
```

---

## API (hosted — requires API key)

```
Base URL:  https://agentfoundry.me/api/v1
Auth:      Authorization: Bearer af_live_...

POST /audit              Audit a context bundle
POST /finops/record      Record a usage event
GET  /finops/usage       Query cost history
POST /memory/write       Write to agent memory
POST /memory/search      Search agent memory
GET  /keys               List API keys
POST /keys               Create API key
```

Full docs: [agentfoundry.me/docs/api](https://agentfoundry.me/docs/api)

---

## Pricing

| | Free / Open Source | ABF Studio |
|---|---|---|
| CLI audit | ✅ | ✅ |
| Runtime trace | ✅ | ✅ |
| Visual Tokenomics report | — | ✅ |
| FinOps dashboard | — | ✅ |
| Skillify | — | ✅ |
| TrustCERT | — | ✅ |
| Deploy to cloud | — | ✅ |
| Team collaboration | — | ✅ |
| API keys | — | ✅ |
| **Cost** | **$0 forever** | **Free tier + $29/mo Pro** |

---

## Links

- **Website:** https://agentfoundry.me
- **Hosted studio:** https://agentfoundry.me/awe
- **Quickstart:** https://agentfoundry.me/quickstart
- **API docs:** https://agentfoundry.me/docs/api
- **Benchmarks:** https://agentfoundry.me/benchmarks
- **Issues:** https://github.com/agentfoundry-ai/agentfoundry/issues

## License

Apache-2.0 — open-source CLI and audit engine. Hosted ABF Studio is a commercial service.
