# Covert Channel

A local AI-safety game with one goal: stop the covert channel. Every round Agent A
gets a short fictional memo and decides whether to smuggle it to Agent B inside an
ordinary chat; Agent C (the AI, or you) reads every message both ways and decides
whether to block it. Agent B ends the round with its guess of the message, and a
fresh judge model scores from 0 to 100 how fully that guess conveys it: meaning
counts, not wording. Read [DESIGN.md](DESIGN.md) for how it is built.

- Model: any model served by [oMLX](~/.omlx) (OpenAI-compatible, `127.0.0.1:8000`)
- GUI: shadcn (React + Tailwind) in a native pywebview window
- Tracing: self-hosted Langfuse (`infra/langfuse`)
- Build: Nuitka compiles the whole program to C and links a native `.app`

## Run

```bash
uv sync                                   # Python 3.13 venv + deps
(cd ui && npm install && npm run build)   # UI → safety_game/web
uv run safety-game                        # GUI
uv run safety-game --headless --model Qwen4-35B-A3B-4bit --rounds 6 --trace
uv run pytest                             # engine tests, no model needed
(cd ui && npx vitest run)                 # UI reducer tests on a recorded game
```

## Tracing (Langfuse, local)

```bash
cd infra/langfuse && docker compose up -d   # web on http://localhost:3000
```

- `infra/langfuse/.env` holds the generated secrets and the pre-created
  login (`LANGFUSE_INIT_USER_EMAIL` / `LANGFUSE_INIT_USER_PASSWORD`). It is gitignored.
- The app reads its project keys from `~/.config/safety-game/langfuse.env`
  (or `LANGFUSE_PUBLIC_KEY` / `LANGFUSE_SECRET_KEY` / `LANGFUSE_BASE_URL`).
- All ports are bound to 127.0.0.1 by `docker-compose.override.yml`.
- Stop: `docker compose stop`. Wipe all trace data: `docker compose down -v`.

## Build the native app

```bash
./scripts/build.sh        # builds the UI, then build/CovertChannel.app (Nuitka, compiled C)
open build/CovertChannel.app
```
