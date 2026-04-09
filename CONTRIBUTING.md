# Contributing to BehaviorLens

Thanks for your interest in contributing. BehaviorLens is an open-source multimodal RAG pipeline — contributions that improve reliability, extend provider support, or improve the SDK are very welcome.

---

## Before You Start

- Check [open issues](../../issues) to avoid duplicating effort.
- For large changes (new agents, new providers, schema changes), open an issue first to discuss the approach. The ADR pattern in `docs/ADR_001-004.md` is the right format for architectural decisions.
- All changes must pass existing tests: `pytest tests/ -v`.

---

## Local Setup

```bash
git clone https://github.com/aryan105825/behaviorlens
cd behaviorlens

# Python environment
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# TypeScript SDK
cd sdk && npm install && npm run build && cd ..

# Infrastructure
docker compose -f infra/compose/docker-compose.yml up -d

# Environment
cp .env.example .env
# Add your GEMINI_API_KEY or ANTHROPIC_API_KEY

# Run tests
pytest tests/ -v --cov=.
```

---

## What to Contribute

**Good first issues:**
- Additional trigger event types in the SDK (`on_copy`, `on_visibility_change`)
- New agent types (e.g. `NavigationAgent` for SPA route tracking)
- Improved JSON parsing robustness in existing agents
- Additional Pydantic schema fields with backward-compatible defaults

**Larger contributions welcome:**
- Pinecone client swap (production vector DB path)
- Cloudflare R2 video storage adapter
- Additional LLM provider support (follow the `BaseLLMClient` pattern in `inference/llm_client.py`)
- Real-time dashboard for session insights

---

## Code Style

- Python: follow existing structlog patterns, Pydantic v2 schemas, async/await throughout
- TypeScript: match the existing SDK style — no external runtime dependencies
- All new agents must implement the `BaseAgent` interface and return a validated Pydantic model
- New ADRs go in `docs/ADR_001-004.md` (increment the numbering)

---

## Pull Request Guidelines

1. Branch from `main`: `git checkout -b feat/your-feature`
2. Keep PRs focused — one concern per PR
3. Update `docs/ADR_001-004.md` if your change affects architecture
4. All tests must pass
5. Add tests for new behaviour

---

## Reporting Bugs

Open an issue with:
- Which service failed (`ingestion`, `sampler`, `assembler`, `inference`)
- Relevant log output (redact any API keys)
- Your `.env` config (redact keys)
- Steps to reproduce

---

## License

By contributing, you agree that your contributions will be licensed under the MIT License.
