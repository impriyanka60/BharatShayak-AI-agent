# Bharat Sahayak AI

AI-powered Indian government services assistant built with FastAPI, LangGraph, LangChain, and Groq.

Bharat Sahayak helps citizens ask questions about government schemes, eligibility, documents, certificates, grievances, and related public-service workflows. It keeps session context so follow-up questions can reuse the citizen profile collected during the conversation.

## Features

- Multi-agent LangGraph workflow
- Citizen profile extraction from chat messages
- Intent detection and specialist routing
- Scheme discovery, eligibility, document, and grievance agents
- Final response synthesis into citizen-friendly guidance
- Session memory using LangGraph checkpointers
- FastAPI backend with a simple static UI
- Unit and integration test support

## Tech Stack

- Python 3.11+
- FastAPI
- LangGraph
- LangChain
- Groq
- Pydantic
- Pytest

## Project Structure

```text
app/
  agents/          # Orchestrator, intent detection, specialist agents, response generator
  api/routes/      # FastAPI routes
  config/          # App settings and environment loading
  graph/           # LangGraph state and graph builder
  memory/          # Checkpointer setup
  models/          # Pydantic models
  static/          # Static web UI
  tools/           # RAG-ready government scheme tool stubs
tests/             # Unit and integration tests
```

## Setup

Create and activate a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Create your local environment file:

```bash
cp .env.example .env
```

Edit `.env` and add your Groq API key:

```env
GROQ_API_KEY=your_groq_api_key_here
```

## Run Locally

Start the FastAPI server:

```bash
uvicorn app.main:app --reload
```

Open the app:

```text
http://127.0.0.1:8000
```

API docs:

```text
http://127.0.0.1:8000/docs
```

Health check:

```text
http://127.0.0.1:8000/health
```

## API Usage

Send a chat message:

```bash
curl -X POST "http://127.0.0.1:8000/api/v1/chat" \
  -H "Content-Type: application/json" \
  -d '{
    "message": "I am a farmer from Uttar Pradesh. Which schemes am I eligible for?",
    "language": "en"
  }'
```

Continue a session by passing the returned `session_id`:

```bash
curl -X POST "http://127.0.0.1:8000/api/v1/chat" \
  -H "Content-Type: application/json" \
  -d '{
    "message": "What documents do I need?",
    "session_id": "your-session-id",
    "language": "en"
  }'
```

Get session details:

```bash
curl "http://127.0.0.1:8000/api/v1/sessions/your-session-id"
```

## Tests

Run unit tests:

```bash
pytest
```

Run integration tests:

```bash
pytest -m integration tests/test_graph.py
```

Integration tests make live model calls, so make sure `GROQ_API_KEY` is set in `.env`.

## Environment Variables

The app reads configuration from `.env`.

```env
GROQ_API_KEY=your_groq_api_key_here
ORCHESTRATOR_MODEL=llama-3.3-70b-versatile
INTENT_MODEL=llama-3.3-70b-versatile
RESPONSE_MODEL=llama-3.3-70b-versatile
APP_NAME="Bharat Sahayak AI"
APP_VERSION=0.1.0
DEBUG=false
API_PREFIX=/api/v1
MEMORY_TYPE=in_memory
REDIS_URL=redis://localhost:6379
DATABASE_URL=
CORS_ORIGINS=*
```

Do not commit your real `.env` file. Commit `.env.example` instead.

## Notes

The tools in `app/tools/scheme_lookup.py` are currently RAG-ready stubs. They are wired for future retrieval from government scheme databases, vector stores, or structured eligibility engines.

## GitHub Push

After creating a GitHub repository, push the code with:

```bash
git init
git add .
git commit -m "Initial commit"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/YOUR_REPO_NAME.git
git push -u origin main
```

