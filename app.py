"""
Strava Training Planner — Flask Application
Fetches athlete data from Strava and generates personalized training plans
using GLM-4.5 via the Z.ai API (OpenAI-compatible interface).
"""

import os
import json
import time
import logging
import logging.config
import requests
from datetime import datetime, timedelta
from functools import wraps

from flask import (
    Flask, session, redirect, request, url_for,
    render_template, jsonify, Response, stream_with_context
)
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

# ─── Logging Setup ─────────────────────────────────────────────────────────────
LOGGING_CONFIG = {
    "version": 1,
    "disable_existing_loggers": False,
    "formatters": {
        "detailed": {
            "format": (
                "%(asctime)s | %(levelname)-8s | %(name)s | %(funcName)s:%(lineno)d | %(message)s"
            ),
            "datefmt": "%Y-%m-%d %H:%M:%S",
        },
    },
    "handlers": {
        "console": {
            "class": "logging.StreamHandler",
            "level": "DEBUG",
            "formatter": "detailed",
            "stream": "ext://sys.stdout",
        },
        "file": {
            "class": "logging.handlers.RotatingFileHandler",
            "level": "DEBUG",
            "formatter": "detailed",
            "filename": "strava_coach.log",
            "maxBytes": 5242880,
            "backupCount": 3,
            "encoding": "utf-8",
        },
    },
    "loggers": {
        "strava":  {"level": "DEBUG", "handlers": ["console", "file"], "propagate": False},
        "llm":     {"level": "DEBUG", "handlers": ["console", "file"], "propagate": False},
        "auth":    {"level": "DEBUG", "handlers": ["console", "file"], "propagate": False},
        "routes":  {"level": "DEBUG", "handlers": ["console", "file"], "propagate": False},
        "urllib3":              {"level": "WARNING"},
        "httpx":                {"level": "WARNING"},
        "openai._base_client":  {"level": "WARNING"},
    },
    "root": {"level": "INFO", "handlers": ["console", "file"]},
}

logging.config.dictConfig(LOGGING_CONFIG)

log_strava = logging.getLogger("strava")
log_llm    = logging.getLogger("llm")
log_auth   = logging.getLogger("auth")
log_routes = logging.getLogger("routes")

# ─── App & Config ──────────────────────────────────────────────────────────────
app = Flask(__name__)
app.secret_key = os.getenv("FLASK_SECRET_KEY", "change-me-in-production-please")

STRAVA_CLIENT_ID     = os.getenv("STRAVA_CLIENT_ID")
STRAVA_CLIENT_SECRET = os.getenv("STRAVA_CLIENT_SECRET")
STRAVA_REDIRECT_URI  = os.getenv("STRAVA_REDIRECT_URI", "http://localhost:5000/auth/callback")
ZAI_API_KEY          = os.getenv("ZAI_API_KEY")

STRAVA_AUTH_URL  = "https://www.strava.com/oauth/authorize"
STRAVA_TOKEN_URL = "https://www.strava.com/oauth/token"
STRAVA_API_BASE  = "https://www.strava.com/api/v3"

GLM_MODEL = "glm-4.5"
GLM_BASE  = "https://api.z.ai/api/paas/v4/"

log_auth.info("=== StravaCoach starting up ===")
log_auth.info("STRAVA_CLIENT_ID     : %s", STRAVA_CLIENT_ID or "WARNING: NOT SET")
log_auth.info("STRAVA_CLIENT_SECRET : %s", ("***" + STRAVA_CLIENT_SECRET[-4:]) if STRAVA_CLIENT_SECRET else "WARNING: NOT SET")
log_auth.info("STRAVA_REDIRECT_URI  : %s", STRAVA_REDIRECT_URI)
log_auth.info("ZAI_API_KEY          : %s", ("***" + ZAI_API_KEY[-4:]) if ZAI_API_KEY else "WARNING: NOT SET")
log_llm.info("GLM model            : %s  |  base_url: %s", GLM_MODEL, GLM_BASE)

# ─── Z.ai / GLM-4.5 Client ────────────────────────────────────────────────────
glm_client = OpenAI(api_key=ZAI_API_KEY, base_url=GLM_BASE)
log_llm.info("OpenAI-compatible client initialised for Z.ai")


# ─── Auth helpers ──────────────────────────────────────────────────────────────
def login_required(f):
    @wraps(f)
    def decorated(*args, **kwargs):
        if "access_token" not in session:
            log_auth.warning("Unauthenticated request to '%s' — redirecting to index", request.path)
            return redirect(url_for("index"))
        return f(*args, **kwargs)
    return decorated


def strava_get(endpoint: str, params: dict = None) -> dict | list:
    """Make an authenticated GET request to the Strava API with detailed logging."""
    url = f"{STRAVA_API_BASE}{endpoint}"
    log_strava.debug("GET %s  params=%s", url, params)

    t0 = time.perf_counter()
    headers = {"Authorization": f"Bearer {session['access_token']}"}

    try:
        resp = requests.get(url, headers=headers, params=params or {}, timeout=15)
        elapsed = (time.perf_counter() - t0) * 1000

        log_strava.debug(
            "Response: HTTP %s  |  %.1f ms  |  size=%d bytes",
            resp.status_code, elapsed, len(resp.content)
        )

        rl_limit   = resp.headers.get("X-RateLimit-Limit")
        rl_usage   = resp.headers.get("X-RateLimit-Usage")
        rl_day     = resp.headers.get("X-ReadRateLimit-Limit")
        rl_day_use = resp.headers.get("X-ReadRateLimit-Usage")
        if rl_limit:
            log_strava.debug(
                "Rate limits — 15min: %s used of %s  |  daily: %s used of %s",
                rl_usage, rl_limit, rl_day_use, rl_day
            )

        resp.raise_for_status()
        data = resp.json()

        if isinstance(data, list):
            log_strava.info("  OK %s returned %d items", endpoint, len(data))
        else:
            log_strava.info("  OK %s returned object with keys: %s", endpoint, list(data.keys()))

        return data

    except requests.exceptions.Timeout:
        log_strava.error("TIMEOUT calling %s after 15 s", url)
        raise
    except requests.exceptions.HTTPError as exc:
        log_strava.error(
            "HTTP error %s from %s — body: %s",
            exc.response.status_code, url, exc.response.text[:500]
        )
        raise
    except requests.exceptions.RequestException as exc:
        log_strava.error("Network error calling %s: %s", url, exc)
        raise


def maybe_refresh_token():
    """Refresh the Strava access token if it has expired (or expires within 60 s)."""
    expires_at = session.get("expires_at", 0)
    remaining  = expires_at - time.time()

    if remaining > 60:
        log_auth.debug("Access token still valid — expires in %.0f s", remaining)
        return

    log_auth.info("Access token expired (%.0f s ago) — refreshing...", -remaining)
    t0 = time.perf_counter()

    try:
        resp = requests.post(STRAVA_TOKEN_URL, data={
            "client_id":     STRAVA_CLIENT_ID,
            "client_secret": STRAVA_CLIENT_SECRET,
            "grant_type":    "refresh_token",
            "refresh_token": session["refresh_token"],
        }, timeout=10)
        resp.raise_for_status()
        data = resp.json()

        session["access_token"]  = data["access_token"]
        session["refresh_token"] = data["refresh_token"]
        session["expires_at"]    = data["expires_at"]

        elapsed = (time.perf_counter() - t0) * 1000
        new_expiry = datetime.utcfromtimestamp(data["expires_at"]).strftime("%Y-%m-%d %H:%M UTC")
        log_auth.info("  OK Token refreshed in %.1f ms — new expiry: %s", elapsed, new_expiry)

    except requests.exceptions.HTTPError as exc:
        log_auth.error(
            "Token refresh failed: HTTP %s — %s",
            exc.response.status_code, exc.response.text[:300]
        )
        raise
    except Exception as exc:
        log_auth.error("Token refresh error: %s", exc)
        raise


# ─── Routes ────────────────────────────────────────────────────────────────────
@app.route("/")
def index():
    if "access_token" in session:
        log_routes.debug("Logged-in user hit index — redirecting to dashboard")
        return redirect(url_for("dashboard"))
    log_routes.debug("Anonymous user — rendering landing page")
    return render_template("index.html")


@app.route("/auth/login")
def auth_login():
    scope = "read,activity:read_all"
    url = (
        f"{STRAVA_AUTH_URL}"
        f"?client_id={STRAVA_CLIENT_ID}"
        f"&redirect_uri={STRAVA_REDIRECT_URI}"
        f"&response_type=code"
        f"&scope={scope}"
        f"&approval_prompt=auto"
    )
    log_auth.info("Redirecting to Strava OAuth — scope: %s", scope)
    log_auth.debug("Full auth URL: %s", url)
    return redirect(url)


@app.route("/auth/callback")
def auth_callback():
    code  = request.args.get("code")
    error = request.args.get("error")
    scope = request.args.get("scope", "")

    log_auth.info(
        "OAuth callback received — error=%s  scope='%s'  code_present=%s",
        error, scope, bool(code)
    )

    if error or not code:
        log_auth.warning("OAuth denied or missing code: error=%s", error)
        return render_template("index.html", error="Strava authorisation was denied.")

    log_auth.info("Exchanging authorisation code for access token...")
    t0 = time.perf_counter()

    try:
        resp = requests.post(STRAVA_TOKEN_URL, data={
            "client_id":     STRAVA_CLIENT_ID,
            "client_secret": STRAVA_CLIENT_SECRET,
            "code":          code,
            "grant_type":    "authorization_code",
        }, timeout=10)
        resp.raise_for_status()
        data = resp.json()
        elapsed = (time.perf_counter() - t0) * 1000

        session["access_token"]  = data["access_token"]
        session["refresh_token"] = data["refresh_token"]
        session["expires_at"]    = data["expires_at"]
        session["athlete"]       = data.get("athlete", {})

        athlete   = data.get("athlete", {})
        expiry_dt = datetime.utcfromtimestamp(data["expires_at"]).strftime("%Y-%m-%d %H:%M UTC")

        log_auth.info(
            "  OK Token exchange in %.1f ms — athlete: %s %s (id=%s)  expiry: %s",
            elapsed,
            athlete.get("firstname", "?"),
            athlete.get("lastname", "?"),
            athlete.get("id", "?"),
            expiry_dt,
        )
        log_auth.debug(
            "Athlete profile extras: city=%s  country=%s  sex=%s  premium=%s",
            athlete.get("city"), athlete.get("country"),
            athlete.get("sex"), athlete.get("premium")
        )

    except requests.exceptions.HTTPError as exc:
        log_auth.error(
            "Token exchange failed: HTTP %s — %s",
            exc.response.status_code, exc.response.text[:300]
        )
        return render_template("index.html", error="Could not exchange Strava token. Check your CLIENT_ID/SECRET.")
    except Exception as exc:
        log_auth.error("Unexpected error during token exchange: %s", exc)
        return render_template("index.html", error="An unexpected error occurred during login.")

    return redirect(url_for("dashboard"))


@app.route("/auth/logout")
def auth_logout():
    athlete = session.get("athlete", {})
    log_auth.info(
        "Logout — athlete: %s %s",
        athlete.get("firstname", "?"), athlete.get("lastname", "?")
    )
    session.clear()
    return redirect(url_for("index"))


@app.route("/dashboard")
@login_required
def dashboard():
    log_routes.info("=== Dashboard request ===")
    maybe_refresh_token()

    athlete = session.get("athlete")
    if not athlete:
        log_strava.info("Athlete not in session — fetching from /athlete")
        athlete = strava_get("/athlete")
    else:
        log_strava.debug("Athlete loaded from session (id=%s)", athlete.get("id"))

    since    = int((datetime.utcnow() - timedelta(days=90)).timestamp())
    since_dt = datetime.utcfromtimestamp(since).strftime("%Y-%m-%d")
    log_strava.info("Fetching activities since %s (last 90 days)...", since_dt)

    activities = strava_get("/athlete/activities", {
        "after":    since,
        "per_page": 60,
        "page":     1,
    })
    log_strava.info("Fetched %d activities for dashboard", len(activities))

    log_routes.debug("Computing dashboard statistics...")
    sport_counts: dict = {}
    total_distance_m   = 0.0
    total_elevation_m  = 0.0
    total_moving_s     = 0
    weekly_load: dict  = {}

    for act in activities:
        sport = act.get("sport_type") or act.get("type", "Other")
        sport_counts[sport] = sport_counts.get(sport, 0) + 1
        total_distance_m   += act.get("distance", 0)
        total_elevation_m  += act.get("total_elevation_gain", 0)
        total_moving_s     += act.get("moving_time", 0)

        start_dt = datetime.strptime(act["start_date"][:10], "%Y-%m-%d")
        week_key = start_dt.strftime("%Y-W%V")
        weekly_load[week_key] = weekly_load.get(week_key, 0) + act.get("moving_time", 0)

    stats = {
        "total_activities":  len(activities),
        "sport_counts":      sport_counts,
        "total_distance_km": round(total_distance_m / 1000, 1),
        "total_elevation_m": round(total_elevation_m),
        "total_hours":       round(total_moving_s / 3600, 1),
        "weekly_load":       weekly_load,
    }

    log_routes.info(
        "Stats — activities=%d  distance=%.1f km  elevation=%d m  hours=%.1f h  weeks=%d",
        stats["total_activities"], stats["total_distance_km"],
        stats["total_elevation_m"], stats["total_hours"],
        len(weekly_load)
    )
    log_routes.debug("Sport breakdown: %s", sport_counts)

    return render_template("dashboard.html",
                           athlete=athlete,
                           activities=activities[:20],
                           stats=stats)


# ─── API: Activities JSON ──────────────────────────────────────────────────────
@app.route("/api/activities")
@login_required
def api_activities():
    log_routes.info("API: /api/activities requested")
    maybe_refresh_token()
    since = int((datetime.utcnow() - timedelta(days=90)).timestamp())
    activities = strava_get("/athlete/activities", {
        "after":    since,
        "per_page": 60,
        "page":     1,
    })
    log_routes.info("API: returning %d activities", len(activities))
    return jsonify(activities)


# ─── API: Stream training plan from GLM-4.5 ───────────────────────────────────
@app.route("/api/generate-plan", methods=["POST"])
@login_required
def generate_plan():
    log_routes.info("=== /api/generate-plan ===")
    maybe_refresh_token()

    body          = request.get_json(force=True)
    goal          = body.get("goal", "general fitness")
    weeks         = body.get("weeks", 8)
    days_per_week = body.get("days_per_week", 4)
    focus_sport   = body.get("focus_sport", "Running")
    experience    = body.get("experience", "intermediate")

    log_routes.info(
        "Plan params — goal='%s'  sport=%s  experience=%s  weeks=%d  days/week=%d",
        goal, focus_sport, experience, weeks, days_per_week
    )

    since = int((datetime.utcnow() - timedelta(days=90)).timestamp())
    log_strava.info(
        "Fetching activities for prompt (since %s)...",
        datetime.utcfromtimestamp(since).strftime("%Y-%m-%d")
    )

    activities = strava_get("/athlete/activities", {"after": since, "per_page": 60})
    log_strava.info("Fetched %d activities for plan context", len(activities))

    athlete   = session.get("athlete", {})
    firstname = athlete.get("firstname", "Athlete")
    log_strava.debug("Building activity summary for: %s", firstname)

    # ── Build activity summary ──
    sport_totals: dict    = {}
    weekly_distances: dict = {}
    heart_rate_avgs        = []
    pace_samples           = []

    for act in activities:
        sport = act.get("sport_type") or act.get("type", "Other")
        d_km  = act.get("distance", 0) / 1000
        t_s   = act.get("moving_time", 0)

        if sport not in sport_totals:
            sport_totals[sport] = {"count": 0, "distance_km": 0, "time_h": 0}
        sport_totals[sport]["count"]       += 1
        sport_totals[sport]["distance_km"] += round(d_km, 2)
        sport_totals[sport]["time_h"]      += round(t_s / 3600, 2)

        start_dt = datetime.strptime(act["start_date"][:10], "%Y-%m-%d")
        week_key = start_dt.strftime("%Y-W%V")
        weekly_distances[week_key] = weekly_distances.get(week_key, 0) + d_km

        avg_hr = act.get("average_heartrate")
        if avg_hr:
            heart_rate_avgs.append(avg_hr)

        if "Run" in sport and d_km > 0 and t_s > 0:
            pace_samples.append(t_s / d_km)

    avg_weekly_km = (
        round(sum(weekly_distances.values()) / max(len(weekly_distances), 1), 1)
        if weekly_distances else 0
    )
    avg_hr       = round(sum(heart_rate_avgs) / len(heart_rate_avgs)) if heart_rate_avgs else None
    avg_pace_spm = round(sum(pace_samples) / len(pace_samples)) if pace_samples else None
    avg_pace_str = (
        f"{avg_pace_spm // 60}:{avg_pace_spm % 60:02d} min/km"
        if avg_pace_spm else "N/A"
    )

    log_strava.info(
        "Activity summary — avg_weekly_km=%.1f  avg_hr=%s bpm  avg_pace=%s  sports=%s",
        avg_weekly_km, avg_hr, avg_pace_str, list(sport_totals.keys())
    )
    log_strava.info(
        "Sample sizes — hr_readings=%d  pace_samples=%d  distinct_weeks=%d",
        len(heart_rate_avgs), len(pace_samples), len(weekly_distances)
    )
    log_strava.debug("Sport totals detail: %s", json.dumps(sport_totals, indent=2))

    if weekly_distances:
        wk_vals = list(weekly_distances.values())
        log_strava.debug(
            "Weekly distance range: min=%.1f km  max=%.1f km  avg=%.1f km",
            min(wk_vals), max(wk_vals), avg_weekly_km
        )

    sport_summary = "\n".join(
        f"  * {sp}: {v['count']} sessions, {v['distance_km']:.1f} km, {v['time_h']:.1f} h"
        for sp, v in sport_totals.items()
    )

    recent_acts = []
    for act in activities[:10]:
        sport = act.get("sport_type") or act.get("type", "Other")
        d_km  = round(act.get("distance", 0) / 1000, 2)
        t_s   = act.get("moving_time", 0)
        t_str = f"{t_s // 3600}h {(t_s % 3600) // 60}m" if t_s >= 3600 else f"{t_s // 60}m"
        hr    = act.get("average_heartrate")
        hr_str = f"  HR {int(hr)} bpm" if hr else ""
        recent_acts.append(f"  * {act['start_date'][:10]} | {sport} | {d_km} km | {t_str}{hr_str}")

    system_prompt = """You are an elite sports science coach and certified training plan designer.
You create detailed, periodised training plans grounded in modern exercise science.
Your plans are structured, practical, and include specific workouts with warm-up, main set, and cool-down.
Use Markdown for clear formatting: headers, tables, bullet points.
Always explain the physiological rationale behind each training week/phase."""

    user_prompt = f"""Design a personalised {weeks}-week training plan for {firstname}.

## Athlete Profile
- Experience level: {experience}
- Primary goal: {goal}
- Target sport / discipline: {focus_sport}
- Training days per week: {days_per_week}

## Last 90 Days of Strava Activity Data
Total activities: {len(activities)}
Average weekly volume: {avg_weekly_km} km

Sport breakdown:
{sport_summary if sport_summary else "  No activity data available"}

Average running pace: {avg_pace_str}
Average heart rate: {f"{avg_hr} bpm" if avg_hr else "N/A"}

10 most recent sessions:
{chr(10).join(recent_acts) if recent_acts else "  No recent sessions"}

## Plan Requirements
1. **Periodisation**: Divide {weeks} weeks into logical mesocycles (base -> build -> peak -> taper if appropriate).
2. **Weekly Structure**: Provide a full 7-day schedule for each week. Label rest/recovery days clearly.
3. **Session Detail**: For each training day include:
   - Session type (e.g., Easy Run, Tempo, Intervals, Long Run, Cross-Training, Strength)
   - Duration or distance target
   - Target intensity / heart-rate zone or pace range
   - Brief description of the workout
4. **Load Progression**: Apply ~10% volume increase rule with recovery weeks every 3-4 weeks.
5. **Key Workouts**: Highlight 2 key sessions per week with full drill descriptions.
6. **Recovery & Injury Prevention**: Include mobility, sleep, and nutrition recommendations.
7. **Week-by-Week Summary Table**: A markdown table at the top showing volume/intensity overview.

Be specific, science-backed, and motivating. Tailor the intensity and volume to the athlete's actual recent training load shown above."""

    prompt_chars     = len(system_prompt) + len(user_prompt)
    prompt_tok_est   = prompt_chars // 4
    log_llm.info(
        "Prompt built — system=%d chars  user=%d chars  total=%d chars  (~%d tokens est.)",
        len(system_prompt), len(user_prompt), prompt_chars, prompt_tok_est
    )
    log_llm.debug("--- USER PROMPT PREVIEW (first 600 chars) ---\n%s\n---", user_prompt[:600])

    # ── Streaming generator ──
    def stream_plan():
        log_llm.info("Starting GLM stream — model=%s  max_tokens=4096  temperature=0.7", GLM_MODEL)
        t_start     = time.perf_counter()
        chunk_count = 0
        word_count  = 0
        first_token = None

        try:
            stream = glm_client.chat.completions.create(
                model=GLM_MODEL,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user",   "content": user_prompt},
                ],
                stream=True,
                max_tokens=4096,
                temperature=0.7,
            )
            log_llm.info("Stream object created — waiting for first token...")

            for chunk in stream:
                delta = chunk.choices[0].delta
                text  = getattr(delta, "content", None) or ""

                if text and first_token is None:
                    first_token = time.perf_counter()
                    ttft = (first_token - t_start) * 1000
                    log_llm.info("  First token received — TTFT: %.0f ms", ttft)

                if text:
                    chunk_count += 1
                    word_count  += len(text.split())
                    yield f"data: {json.dumps({'text': text})}\n\n"

                    if chunk_count % 50 == 0:
                        elapsed = time.perf_counter() - t_start
                        log_llm.debug(
                            "  Progress — chunk=%d  words~%d  elapsed=%.1f s  rate~%.0f w/s",
                            chunk_count, word_count, elapsed,
                            word_count / elapsed if elapsed > 0 else 0
                        )

                # Log reasoning tokens if emitted by GLM thinking mode
                reasoning = getattr(delta, "reasoning_content", None)
                if reasoning:
                    log_llm.debug("  [reasoning chunk] %d chars", len(reasoning))

            elapsed_total = time.perf_counter() - t_start
            log_llm.info(
                "  Stream complete — chunks=%d  words~%d  total_time=%.2f s  avg_rate~%.0f w/s",
                chunk_count, word_count, elapsed_total,
                word_count / elapsed_total if elapsed_total > 0 else 0
            )

        except Exception as exc:
            elapsed = time.perf_counter() - t_start
            log_llm.error(
                "Stream error after %.2f s at chunk %d: [%s] %s",
                elapsed, chunk_count, type(exc).__name__, exc
            )
            yield f"data: {json.dumps({'error': str(exc)})}\n\n"

        finally:
            yield "data: [DONE]\n\n"
            log_llm.info("SSE stream closed for this request")

    return Response(
        stream_with_context(stream_plan()),
        mimetype="text/event-stream",
        headers={
            "Cache-Control":     "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


# ─── Request lifecycle ─────────────────────────────────────────────────────────
@app.before_request
def log_request():
    log_routes.debug(
        "-> %s %s  ip=%s  content-type=%s  size=%s",
        request.method, request.path,
        request.remote_addr,
        request.content_type,
        request.content_length,
    )


@app.after_request
def log_response(response):
    log_routes.debug(
        "<- %s %s  HTTP %s  size=%s",
        request.method, request.path,
        response.status_code,
        response.content_length,
    )
    return response


@app.errorhandler(Exception)
def handle_exception(exc):
    log_routes.exception("Unhandled exception on %s %s: %s", request.method, request.path, exc)
    return jsonify({"error": "Internal server error", "detail": str(exc)}), 500


# ─── Run ───────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    log_routes.info("Starting Flask dev server on http://localhost:5000")
    app.run(debug=True, port=5000)