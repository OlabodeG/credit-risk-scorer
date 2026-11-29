# Credit Default Risk Scorer (web service)

Lightweight FastAPI version of the scorer: a web form plus a JSON API.

Portfolio project built on the public Home Credit Default Risk dataset. Not for real lending decisions.

Run locally:  pip install -r requirements.txt  then  uvicorn main:app --port 8000

Render settings:  Build command: pip install -r requirements.txt
Start command: uvicorn main:app --host 0.0.0.0 --port $PORT
Optional env var ALLOWED_ORIGINS: your website address, to restrict who may call the API.
