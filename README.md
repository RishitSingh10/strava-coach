# StravaCoach — AI-Powered Training Plan Generator

A Flask web application that connects to your Strava account, analyses your
last 90 days of training data, and generates a fully personalised, periodised
training plan using **GLM-4.5** (open-source, 355B parameter model) via the
Z.ai API.

---

## Features

- 🔐 **Strava OAuth 2.0** — secure, read-only access (never posts to your account)
- 📊 **Activity Analysis** — distance, elevation, heart rate, sport breakdown, weekly load chart
- 🤖 **GLM-4.5 AI Coach** — frontier open-source model with deep reasoning
- ⚡ **Real-time Streaming** — training plan streams in live via Server-Sent Events
- 📅 **Periodised Plans** — base → build → peak → taper with proper progressive overload
- 📋 **Copy to clipboard** — export your plan instantly

---

## Prerequisites

| Requirement | Details |
|---|---|
| Python | 3.10+ |
| Strava API App | Free — create at https://www.strava.com/settings/api |
| Z.ai API Key | Free tier available — https://z.ai/manage-apikey/apikey-list |

---

## Quick Start

### 1. Clone and install

```bash
git clone <your-repo>
cd strava-trainer

python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Create a Strava API application

1. Go to https://www.strava.com/settings/api
2. Create a new application
3. Set **Authorization Callback Domain** to: `localhost`
4. Note your **Client ID** and **Client Secret**

### 3. Get a Z.ai API key

1. Go to https://z.ai/manage-apikey/apikey-list
2. Sign up / log in and create an API key
3. **GLM-4.5-Flash is FREE** — perfect for getting started

### 4. Configure environment

```bash
cp .env.example .env
# Edit .env with your actual keys
```

Your `.env` should look like:

```env
FLASK_SECRET_KEY=some-random-secret-string
STRAVA_CLIENT_ID=12345
STRAVA_CLIENT_SECRET=abc123def456...
STRAVA_REDIRECT_URI=http://localhost:5000/auth/callback
ZAI_API_KEY=your-zai-api-key
```

### 5. Run the app

```bash
python app.py
```

Open http://localhost:5000 in your browser.

---

## How It Works

```
Athlete → Strava OAuth → /auth/callback
                              ↓
                    Fetch last 90 days activities
                              ↓
                    Dashboard (stats, charts, table)
                              ↓
                    Fill in goal form → POST /api/generate-plan
                              ↓
                    Build activity summary prompt
                              ↓
                    GLM-4.5 via Z.ai API (streaming)
                              ↓
                    SSE → Browser renders live Markdown
```

---

## Project Structure

```
strava-trainer/
├── app.py                  # Flask app — routes, Strava API, GLM integration
├── requirements.txt
├── .env.example
└── templates/
    ├── base.html           # Shared layout, styles, navbar
    ├── index.html          # Landing page with Strava connect CTA
    └── dashboard.html      # Stats, activity table, AI plan generator
```

---

## Using a Different GLM Model

In `app.py`, change the `GLM_MODEL` constant:

```python
GLM_MODEL = "glm-4.5"        # Most powerful (355B)
GLM_MODEL = "glm-4.5-air"    # Lightweight (106B), still excellent
GLM_MODEL = "glm-4.5-flash"  # FREE, fast — great for development
```

All models share the same OpenAI-compatible API at `https://api.z.ai/api/paas/v4/`.

---

## Production Deployment

For production, use gunicorn with gevent (required for SSE streaming):

```bash
pip install gunicorn gevent
gunicorn app:app -w 1 -k gevent --timeout 120 -b 0.0.0.0:8000
```

Also remember to:
- Set a strong `FLASK_SECRET_KEY`
- Update `STRAVA_REDIRECT_URI` to your production domain
- Add the production domain to your Strava app settings

---

## API Keys & Privacy

- Strava access is **read-only** — this app never creates, modifies, or deletes activities
- Activity data is sent to the Z.ai API only during plan generation
- No data is stored server-side between sessions (Flask session cookie only)