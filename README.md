# Night Watch

Real-time bank fraud rule engine exposed as a single-worker FastAPI HTTP service.

## Endpoints

- `GET /health` -> `200 {"status": "ok"}`
- `POST /decide` -> accepts one event JSON and returns one JSON decision synchronously

## Local Setup

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate  |  Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --host 0.0.0.0 --port 8000 --workers 1
```

## Run Tests

```bash
pytest -v
```

## Docker

```bash
docker build -t night-watch .
docker run --rm -p 8000:8000 night-watch
```
