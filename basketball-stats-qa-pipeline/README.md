# Basketball Stats Q&A Pipeline

Ask questions about a basketball season in plain English and get back structured answers, each one citing the database rows it came from. When the data can't support an answer, the pipeline says so instead of guessing.

A small local LLM (Qwen via Ollama) only decides *what to look up*. Python does everything that has to be exact: SQL, filtering, ranking, arithmetic and evidence.

## How it works

For each question:

1. **Detect.** Python finds the teams, players, dates and months the question names.
2. **Plan.** Qwen fills in a JSON query plan in a single call. Ollama constrains the output to a JSON schema, so the reply is always valid JSON. A plan says:
   - **source:** which rows to use (`player_games`, `games`, `recaps` or `notes`)
   - **filters:** player, team, opponent, date, month, date range, result, minimum margin, starter, stat threshold, first/last game
   - **select:** all matching rows, the top row by a column, or the top player by a total
   - **answer:** how to compute each field (a value, a sum, a count, or a phrase read from recap or injury-note text)
3. **Check and run.** Python checks the plan against the question: every name, date and number in the plan must come from the question. Then it writes parameterized SQL, runs it read-only on PostgreSQL, computes the answer and builds the evidence list.
4. **Abstain on failure.** If any step doesn't check out, the question is declined, and the reason is logged.

The model never writes SQL, never does arithmetic and never sees a database ID.

Every prompt, model reply, plan, SQL statement, row and computation is logged to `part1/debug/planner_log.jsonl` for debugging.

## Stack

Python, PostgreSQL + pgvector, Ollama (`qwen3.5:2b`, `nomic-embed-text`), FastAPI, Angular, Docker

## Project layout

```
backend/
  ingest.py    load the CSVs into PostgreSQL
  views.py     read-only views (games, player_games, recaps, notes)
  embed.py     embed game documents into pgvector
  planner.py   the plan -> check -> SQL -> answer pipeline
  rag.py       entry point: answers every question in part1/questions.json
  server.py    FastAPI /api/chat endpoint used by the frontend
frontend/      Angular chat UI
```

## Data

The dataset is not included in this repo. To run the pipeline, put these CSVs in `backend/data/`:

`game_details.csv`, `player_box_scores.csv`, `players.csv`, `teams.csv`, `game_recaps.csv`, `injury_notes.csv`

Then put your questions in `part1/questions.json`.

## Running it

```bash
ollama pull nomic-embed-text
ollama pull qwen3.5:2b

docker compose up -d db
docker compose build app

docker compose run --rm app python -m backend.ingest
docker compose run --rm app python -m backend.embed
docker compose run --rm app python -m backend.rag        # writes part1/answers.json
```

Chat UI:

```bash
docker compose run --rm --service-ports app uvicorn backend.server:app --host 0.0.0.0 --port 8000
cd frontend && npm install && npm start                  # http://localhost:4200
```
