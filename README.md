# BehaviorLens

> **Multimodal RAG behavioral intelligence pipeline**  
> Open-source · Event-driven · Hallucination-resistant

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/downloads/)
[![TypeScript](https://img.shields.io/badge/TypeScript-5.4-blue)](sdk/)
[![PRs Welcome](https://img.shields.io/badge/PRs-welcome-brightgreen.svg)](CONTRIBUTING.md)

BehaviorLens is an open-source pipeline that analyzes user behavior sessions by combining browser SDK event logs with video replay frames through a Multimodal RAG architecture. Every model output is grounded in a verified SDK event — eliminating the hallucination problem that plagues naive VLM-on-video pipelines.

---

## The Problem

Feeding raw video frames directly into a Vision-Language Model produces:

- **Confabulated UI element names** — the model invents button labels it cannot clearly read
- **Missed micro-interactions** — rage clicks, input blurs, and JS errors disappear between 1fps samples
- **Fabricated causal chains** — the model constructs plausible-sounding but wrong narratives

Observed hallucination rate with uniform 1fps sampling: **~18%**.

---

## The Solution

BehaviorLens fixes this with two architectural decisions (see [ADRs](docs/ADR_001-004.md)):

**1. SDK events as ground truth (ADR-001)**  
The TypeScript SDK captures DOM mutations, click coordinates, network logs, scroll positions, and form events deterministically. Video frames are supplementary visual context for already-verified events — not the source of truth. Every model output must include a `timestamp_citation` referencing a specific SDK event ID.

**2. Event-driven frame sampling (ADR-002)**  
Frames are extracted only around trigger events — rage clicks, errors, form submits — with configurable windows and frame counts per priority level. This reduces frames processed by **~85%** vs. uniform 1fps sampling, while capturing the moments that actually matter.

---

## Architecture

![BehaviorLens pipeline](docs/architecture.svg)

| Stage | Service | Responsibility |
|---|---|---|
| **Client** | BLTracker SDK | Captures browser events, clock-calibrates, batches to ingestion |
| **Ingest** | FastAPI | Receives events + video chunks, applies clock correction, publishes to Redis |
| **Sample** | Kafka consumer | Detects trigger events, extracts frames via FFmpeg |
| **Assemble** | Bundler | Joins SDK events + frames into a ContextBundle |
| **Infer** | LangGraph router | Routes bundles to agents; outputs Pydantic-validated insights |
| **Store** | PostgreSQL | Persists structured session insights |

---

## Prototype vs Production Stack

| Layer | Prototype (this repo) | Production |
|---|---|---|
| LLM | Gemini 2.5 Flash (free tier) | Claude Sonnet 4 |
| Vector DB | ChromaDB (local) | Pinecone |
| Event streaming | Redis Streams + Docker | Apache Kafka (MSK) |
| Video storage | Local filesystem | Cloudflare R2 |
| Infra | Docker Compose | Kubernetes |

> **One-line switch to production:**
> ```bash
> LLM_PROVIDER=anthropic  # in .env — no code changes required
> ```
> All agent code, Pydantic schemas, and ADR decisions are identical across both stacks.

---

## Quick Start

### Prerequisites

```bash
# Docker + Compose
sudo apt install docker.io docker-compose-v2 -y

# Python 3.12
sudo apt install python3.12 python3.12-venv python3-pip -y

# Node.js 20 (for SDK)
curl -fsSL https://deb.nodesource.com/setup_20.x | sudo -E bash -
sudo apt install nodejs -y

# FFmpeg (frame extraction)
sudo apt install ffmpeg -y
```

### Installation

```bash
git clone https://github.com/aryan105825/behaviorlens
cd behaviorlens

# Configure environment
cp .env.example .env
# Add your GEMINI_API_KEY (free: https://aistudio.google.com/app/apikey)

# Start infrastructure (Redis, PostgreSQL, ChromaDB)
docker compose -f infra/compose/docker-compose.yml up -d

# Python environment
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# TypeScript SDK
cd sdk && npm install && npm run build && cd ..

# Run tests
pytest tests/ -v --cov=.
```

### Running the Pipeline

Open five terminals:

```bash
# Terminal 1 — ingestion service
uvicorn ingestion.api:app --reload --port 8000

# Terminal 2 — sampler
python -m sampler.consumer

# Terminal 3 — assembler
python -m assembler.bundler

# Terminal 4 — inference engine
python -m inference.router

# Terminal 5 — demo store (optional)
cd demo && python3 -m http.server 3000
```

Open `http://localhost:3000` to interact with the VELA demo store. The SDK fires automatically on every click, scroll, and form interaction.

---

## SDK Integration

Drop two tags into any webpage:

```html
<script src="https://cdn.jsdelivr.net/gh/aryan105825/behaviorlens/demo/bl-tracker.js"></script>
<script>
  const tracker = new BLTracker({
    ingestionUrl: "https://your-ingestion-service.com",
    enableVideoCapture: true,   // optional screen recording
  });
  await tracker.init();
  window.addEventListener("beforeunload", () => tracker.destroy());
</script>
```

The SDK captures clicks, rage clicks, scroll stops, form submits, JS errors, and page loads. PII fields (passwords, card numbers, SSNs) are masked in-browser before any data leaves the client.

---

## API Endpoints

| Method | Path | Description |
|---|---|---|
| `POST` | `/calibrate` | Phase 1 clock calibration (ADR-004) |
| `POST` | `/heartbeat` | Phase 3 drift detection |
| `POST` | `/ingest/events` | Ingest SDK event batch |
| `POST` | `/ingest/video/{session_id}` | Upload session video chunk |
| `GET` | `/session/{id}/insights` | Retrieve processed insights |
| `GET` | `/health` | Pipeline health check |
| `GET` | `/metrics` | Prometheus metrics |

---

## Timestamp Synchronisation (ADR-004)

Browser clocks drift from server UTC. Without correction, video frame timestamps and SDK event timestamps diverge — breaking the ±50ms alignment required for accurate frame-event pairing.

BehaviorLens uses a three-phase sync protocol:

| Phase | Mechanism |
|---|---|
| **1 — Calibration** | SDK sends local timestamp to `/calibrate`. Server returns UTC. SDK computes `offset = server_time - client_time`. |
| **2 — Correction** | All subsequent events use `corrected_ts = client_ts + offset`. |
| **3 — Drift detection** | Heartbeats every 30s. Server tracks EMA drift (α=0.3). FAILED sessions (>500ms drift) are quarantined before inference. |

| Drift | Sync state |
|---|---|
| ≤ 50ms | `VERIFIED` |
| 51–200ms | `ACCEPTABLE` |
| 201–500ms | `DEGRADED` |
| > 500ms | `FAILED` — quarantined |

---

## Frame Sampling Table (ADR-002)

| Event | Priority | Window before | Window after | Frames |
|---|---|---|---|---|
| `on_error` | critical | 500ms | 500ms | 5 |
| `on_rage_click` | critical | 300ms | 300ms | 4 |
| `on_form_submit` | high | 400ms | 400ms | 4 |
| `on_page_load` | high | 0ms | 1000ms | 3 |
| `on_click` | medium | 200ms | 200ms | 3 |
| `on_scroll_stop` | medium | 150ms | 150ms | 2 |
| `on_input_blur` | low | 100ms | 100ms | 2 |
| `heartbeat` | fallback | 0ms | 0ms | 1 |

A 500ms deduplication window prevents redundant extractions on burst events.

---

## Switching to Production

```bash
# .env changes only — no code changes required
LLM_PROVIDER=anthropic
ANTHROPIC_API_KEY=sk-ant-...
KAFKA_BROKER=your-msk-broker:9092
VIDEO_STORAGE=cloudflare_r2
```

---

## Architecture Decisions

Full rationale in [`docs/ADR_001-004.md`](docs/ADR_001-004.md):

- **ADR-001** — Multimodal RAG over pure VLM: why SDK events must be ground truth
- **ADR-002** — Event-driven frame sampling: trigger table and deduplication
- **ADR-003** — Technology stack: prototype-to-production path for every layer
- **ADR-004** — Three-phase timestamp sync: clock drift, EMA detection, quarantine

---

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md). Issues and PRs welcome.

---

## License

MIT — see [LICENSE](LICENSE).

---

*Built by [Aryan Rajput](https://github.com/aryan105825)*
