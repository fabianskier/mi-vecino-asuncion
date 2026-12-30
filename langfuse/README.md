# Langfuse, self-hosted

Optional. It is for looking at evaluation runs, and the evaluation works without it. Questions from residents are never sent to it.

With the `LANGFUSE_` settings in the project's `.env`, this sends a graded run, one trace per test question. Send each run only once:
a second time repeats its steps.

```bash
uv run --env-file .env python -m mi_vecino.traces results/<answers>.jsonl results/<verdicts>.jsonl
```

`docker-compose.yml` is the [official file](https://github.com/langfuse/langfuse/blob/v4.107.0/docker-compose.yml) of Langfuse 4.107.0,
unchanged. Our changes are in `docker-compose.override.yml`: no automatic restarts, no AI gateway, and connections from this computer only.

```bash
cd langfuse
./setup.sh             # once: writes .env with random secrets
docker compose up -d   # start, then open http://localhost:3000
docker compose down    # stop and keep the data
```
