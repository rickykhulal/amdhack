# Self-contained app

Run everything from this directory.

Install dependencies:

```bash
pip install -r requirements.txt
```

Start the backend:

```bash
uvicorn main:app --reload --port 8000
```

Start a static server for the frontend in a second terminal:

```bash
python -m http.server 5500
```

Open:

```text
http://localhost:5500/index.html
```

## Netlify

Deploy `app/` as the site root on Netlify.

The frontend will run in demo mode if the FastAPI backend is not reachable, which makes the static site deployable on Netlify.

If you host the backend elsewhere, open the site with `?backend=https://your-backend.example.com` to point the WebSocket and API calls at it.