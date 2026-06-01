# MediGraph AI — Frontend

A modern, production-grade HTML/CSS/JS single-page application replacing the
previous Streamlit frontend. No Node.js or npm required — pure HTML served by
a tiny Python HTTP server.

## Structure

```
frontend/
├── index.html      ← Entire SPA (HTML + CSS + JS, ~600 lines)
├── server.py       ← Tiny Python server (port 5801)
└── README.md
```

## Running

```bash
# Start the backend first (port 8000)
python -m uvicorn backend.main:app --reload

# Then start the frontend
python frontend/server.py
```

Open http://localhost:5801 in your browser.

## Pages

| Page | Route (nav) | Auth Required |
|---|---|---|
| Dashboard Overview | Dashboard | No |
| MediBot Chat | MediBot Chat | Yes |
| Session History | Session History | Yes |
| Insurance Chat | Insurance Chat | Yes |
| Claims Status | Claims Status | Yes |
| Patient Profile | Patient Profile | No |

## Design

- **Fonts**: Instrument Serif (headings) + Geist Mono (data/labels) + Geist (body)
- **Theme**: Dark background `#050709`, teal accent `#3cffca`, blue secondary `#5b8fff`
- **Backend**: All API calls go to `http://localhost:8000` (configurable at top of `index.html`)
- **Demo mode**: If the backend is unreachable, chat pages fall back to scripted demo replies

## Changing the backend URL

Edit line ~8 in `index.html`:

```js
const API = 'http://localhost:8000';
```
