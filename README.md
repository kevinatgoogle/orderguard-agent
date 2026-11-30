# OrderGuard — Synthetic E-Commerce Support & Refund Ops Agent

> **Synthetic Demo Notice:** All orders, customer tiers, return policies, refund ledgers, and escalation tickets in this repository are **100% synthetic**. No real customer data, production credentials, or proprietary assets are included.

**OrderGuard** is a production-structured multi-agent system built with the **Google Agent Development Kit (ADK-Python)** and scaffolded using **`agents-cli`**. It automates synthetic storefront support inquiries, vector-backed return-policy lookups, deterministic refund eligibility adjudication, Human-in-the-Loop (HITL) approval gating for high-value refunds, and priority ticket escalation.

---

## Architecture

```mermaid
flowchart TD
    User[Customer Request] --> Guardrails[PolicyGuardrailPlugin<br/>Injection Block + PII Scrub + Self-Eval]
    Guardrails --> Obs[ObservabilityPlugin<br/>Structured JSON Intent/Outcome + OTel Spans]
    Obs --> Coord[orderguard_coordinator<br/>Gemini Flash Tier]

    Coord -->|Order Lookup| T1[lookup_order_details]
    Coord -->|Policy Search| T2[search_return_policy]
    Coord -->|Cross-Session Recall| MemRead[PreloadMemoryTool]
    Coord -->|Refund / Dispute Delegation| Spec[refund_resolution_specialist<br/>Gemini Pro Tier]

    Spec -->|Policy Verification| T3[verify_refund_eligibility]
    Spec -->|Refund > $100 HITL Gate| T4[issue_customer_refund<br/>require_confirmation + ResumabilityConfig]
    Spec -->|Warranty / Loss / Fraud| T5[escalate_critical_ticket]

    T1 & T3 & T4 & T5 --> DB[(Persistent SQLite / Cloud SQL)]
    T2 --> Vec[(SQLite Vector Index / Vertex AI Search)]
    Coord -->|after_agent_callback| AsyncMem[Async Background Memory Task<br/>PII-Scrubbed -> Memory Bank / SQLite]
    App[ADK App] --> Compact[EventsCompactionConfig + ContextCacheConfig]
    App --> Secrets[SecretManagerStore / Env Fallback]
```

---

## AgentOps Implementation Map

### 1. Tool & Interface Design
- **Comprehensive Tool Docstrings & Descriptive Naming** (`app/tools.py`): Narrow, action-specific tools (`lookup_order_details`, `search_return_policy`, `verify_refund_eligibility`, `issue_customer_refund`, `escalate_critical_ticket`) with full Google-style docstrings.
- **Explicit JSON Schemas** (`app/schemas.py`): Strict Pydantic v2 `BaseModel` (`extra="forbid"`) input and output contracts with regex validation (`^ORD-\d{4}$`), numeric bounds, `Literal` enums, and `export_tool_json_schemas()`.
- **Guided Error Handling** (`app/tools.py`, `app/schemas.py`): Validation and lookup failures return structured `ToolErrorResponse` payloads with actionable `recovery_hint` instructions instead of crashing.

### 2. Context & Memory
- **Robust System Instructions** (`app/prompts.py`): Explicit operational constitutions (`COORDINATOR_INSTRUCTION`, `REFUND_SPECIALIST_INSTRUCTION`) defining persona, grounding, delegation, HITL respect, and privacy rules.
- **History Compaction & Context Caching** (`app/compaction.py`, `app/agent.py`): Token-triggered `EventsCompactionConfig` backed by `OrderGuardEventSummarizer(LlmEventSummarizer)` (PII-scrubbed, payload-capped, `REFERENCE ONLY` banner) paired with `ContextCacheConfig`.
- **Persistent Session State & Vector Retrieval** (`app/app_utils/services.py`, `app/store.py`): Persistent `DatabaseSessionService` (Cloud SQL Postgres in Cloud Run, SQLite locally) plus `SqliteVectorPolicyRetriever` / `VertexAiSearchPolicyRetriever` over synthetic policies.
- **Async Memory Operations** (`app/memory.py`): Non-blocking `after_agent_callback` (`schedule_async_memory_consolidation`) dispatching PII-scrubbed background `asyncio.Task` consolidation to ADK Memory Service / Vertex AI Memory Bank + SQLite, paired with `PreloadMemoryTool()`.

### 3. Orchestration & Logic
- **Multi-Agent Pattern** (`app/agent.py`): Coordinator (`orderguard_coordinator`) delegating refund adjudication and escalations to a dedicated specialist (`refund_resolution_specialist`).
- **Strategic Model Routing** (`app/config.py`): Centralized `ModelRouteSpec` table routing fast intake, tool lookups, and compaction summarization to **Gemini Flash** (`gemini-3.8-flash`) and complex policy adjudication to **Gemini Pro** (`gemini-3.1-pro-preview`).
- **Guardrails & Policy Plugins** (`app/plugins/guardrails.py`): Runner-wide `PolicyGuardrailPlugin(BasePlugin)` implementing session-poisoning protection (`on_user_message_callback` → `before_run_callback`), optional **Google Cloud Model Armor** screening, tool-call financial cap enforcement, and output self-evaluation (`after_model_callback`).
- **Human-in-the-Loop Hooks** (`app/tools.py`, `app/agent.py`): `App(..., resumability_config=ResumabilityConfig(is_resumable=True))` + `FunctionTool(issue_customer_refund, require_confirmation=needs_refund_human_approval)` pausing refunds over `$100.00` USD or `fraud_dispute` claims until explicit human confirmation.

### 4. Observability & Tracing
- **Structured JSON Logging** (`app/observability.py`): `structlog` JSON renderer injecting ISO timestamps, active OpenTelemetry `trace_id`/`span_id`, and automated PII redaction on every log line.
- **Intent vs. Outcome Capture** (`app/plugins/observability.py`): `ObservabilityPlugin(BasePlugin)` recording `llm_intent` / `llm_outcome` and `tool_intent` / `tool_outcome` / `tool_error` with latency and scrubbed arguments/results.
- **Distributed Tracing** (`app/fast_api_app.py`, `app/observability.py`, `app/tools.py`): ADK `get_fast_api_app(otel_to_cloud=True)` exporting to Google Cloud Trace alongside linked custom OpenTelemetry spans across tools, plugins, and background memory tasks.
- **PII Redaction** (`app/pii.py`): `PIIScrubber` supporting **Google Cloud DLP (`Sensitive Data Protection`)** when `GCP_DLP_ENABLED=true`, backed by a deterministic regex + Luhn fallback scrubbing emails, phones, SSNs, credit cards, and API tokens before logging or memory persistence.

### 5. Infrastructure, Evaluation & CI/CD
- **Automated Evaluation Suite** (`tests/eval/`, `tests/unit/`): Golden dataset (`tests/eval/datasets/basic-dataset.json`), `tests/eval/eval_config.yaml` with LLM-as-judge (`custom_response_quality`) + deterministic `zero_pii_leak` threshold gates runnable via `agents-cli eval run`, plus comprehensive deterministic `pytest` unit tests.
- **Infrastructure as Code & `agents-cli`** (`deployment/terraform/`, `Dockerfile`, `.github/workflows/`): Scaffolded with `agents-cli scaffold create orderguard-agent --agent adk_python --deployment-target cloud_run --session-type cloud_sql --cicd-runner github_actions`. Includes Terraform modules (`single-project/` and `cicd/`) provisioning Cloud Run, Cloud SQL, Secret Manager, Cloud DLP/Trace APIs, Artifact Registry, and Workload Identity Federation.
- **Secure Secret Management** (`app/secrets.py`, `deployment/terraform/single-project/service.tf`): Zero hardcoded keys; `SecretManagerStore` fetches versioned secrets from **Google Cloud Secret Manager** with TTL caching (and `EnvSecretStore` locally), paired with Terraform `google_secret_manager_secret` + IAM `roles/secretmanager.secretAccessor` and a CI secret hygiene check.

---

## Synthetic Test Orders

| Order ID | Tier | Status | Total | Scenario Demonstrated |
|---|---|---|---|---|
| `ORD-1001` | `standard` | `in_transit` | `$68.00` | Fast Flash order-status lookup & carrier tracking |
| `ORD-1002` | `plus` | `delivered` (5d) | `$34.50` | Eligible low-value refund (`<= $100`, auto-processed) |
| `ORD-1003` | `vip` | `delivered` (10d) | `$249.99` | Eligible high-value refund (`> $100`, **HITL confirmation gate**) |
| `ORD-1004` | `standard` | `delivered` (45d) | `$89.00` | Outside 30-day return window (`POL-01` decline) |
| `ORD-1005` | `standard` | `delivered` (3d) | `$25.00` | Digital gift card final-sale rule (`POL-04`) |
| `ORD-1006` | `vip` | `delivered` (7d) | `$420.00` | High-value appliance damage (HITL + priority escalation) |

---

## Quickstart with `agents-cli`

### 1. Prerequisites
```bash
# Install uv and google-agents-cli
uv tool install google-agents-cli

# Copy sample environment file (never commit .env)
cp .env.example .env
# Authenticate with Google Cloud ADC (or configure GEMINI_API_KEY in .env)
gcloud auth application-default login
```

### 2. Install Dependencies & Run Deterministic Checks
```bash
agents-cli install
uv run pytest tests/unit
uv run ruff check .
```

### 3. Smoke Test & Interactive Playground
```bash
# Single-prompt smoke test
agents-cli run "Where is my order ORD-1001?"

# Launch local ADK Web UI (supports HITL approval prompts)
agents-cli playground
```

### 4. Run Automated Agent Evaluation
```bash
agents-cli eval run
```

### 5. Provision Infrastructure & Deploy to Cloud Run
```bash
# Provision Terraform single-project infrastructure (Cloud Run, Cloud SQL, Secret Manager, Telemetry)
agents-cli infra single-project --apply --project YOUR_GCP_PROJECT_ID

# Deploy containerized agent to Cloud Run
agents-cli deploy --project YOUR_GCP_PROJECT_ID --region us-central1
```

---

## Project Layout

```text
orderguard-agent/
├── agents-cli-manifest.yaml       # agents-cli project manifest
├── Dockerfile                     # Production container for Cloud Run / A2A
├── pyproject.toml                 # Dependencies, ruff, ty, codespell, pytest config
├── .env.example                   # Template environment config (no secrets)
├── .github/workflows/             # GitHub Actions CI/CD (PR checks, staging, prod)
├── deployment/terraform/          # Terraform IaC (single-project + full CI/CD)
├── app/
│   ├── agent.py                   # Multi-agent Coordinator + Specialist + ADK App
│   ├── config.py                  # Strategic Flash/Pro model routing & settings
│   ├── prompts.py                 # Agent system instruction constitutions
│   ├── schemas.py                 # Strict Pydantic v2 input/output JSON schemas
│   ├── tools.py                   # 5 domain tools + guided errors + HITL gate
│   ├── store.py                   # Persistent SQLite DB & vector/Vertex AI retriever
│   ├── compaction.py              # EventsCompactionConfig + OrderGuardEventSummarizer
│   ├── memory.py                  # Async background memory consolidation + Memory Bank config
│   ├── pii.py                     # Cloud DLP + deterministic regex PII scrubber
│   ├── observability.py           # structlog JSON logging + OpenTelemetry tracing
│   ├── secrets.py                 # Google Cloud Secret Manager + env fallback store
│   ├── fast_api_app.py            # FastAPI + A2A + OTel Cloud Trace serving surface
│   ├── app_utils/services.py      # Shared Cloud SQL / SQLite session & memory services
│   └── plugins/
│       ├── guardrails.py          # PolicyGuardrailPlugin (injection, Model Armor, self-eval)
│       └── observability.py       # ObservabilityPlugin (Intent vs. Outcome + OTel spans)
└── tests/
    ├── unit/                      # Deterministic pytest suites (zero live LLM calls)
    ├── integration/               # In-process runner & FastAPI/A2A end-to-end tests
    ├── eval/                      # Golden eval dataset, YAML config, & judge metrics
    └── load_test/                 # Locust load testing harness
```
