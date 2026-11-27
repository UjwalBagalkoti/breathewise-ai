# BreatheWise AI

**Know the air. Choose your next move.** BreatheWise combines current air-quality estimates, forecasts, measured station data, and practical health guidance so people can make informed outdoor plans.

## What it does

- CPCB-style AQI, pollutant breakdown, health guidance, and the clearest forecast hour.
- A 48-hour trend, 30-day history, weather, and air-quality news.
- A Bengaluru neighbourhood map that distinguishes OpenAQ station readings from modelled area estimates.
- Route exposure comparisons with an uncertainty message when the model cannot distinguish routes reliably.
- Optional accounts, saved places, threshold alerts, community observations, moderation, and a Gemini-powered data-grounded advisor.

Air-quality values are estimates, not medical advice. Modelled neighbourhood and route values are not station measurements. Community observations are shown only after moderation.

## Run locally

```bash
python -m venv .venv
# Activate .venv, then:
pip install -r requirements.txt
uvicorn main:app --reload
```

The app uses local SQLite for development. Add provider keys to the environment to enable the AI advisor and measured OpenAQ readings. The app works without those optional integrations.

| Variable | Needed for | Notes |
| --- | --- | --- |
| `DATABASE_URL` | Production | Persistent PostgreSQL URL. Vercel requires this because serverless files are temporary. |
| `SECRET_KEY` | Production | A unique, random secret. Never use the example value. |
| `GEMINI_API_KEY` | AI advisor | Optional. |
| `GEMINI_MODEL` | AI advisor | Defaults to `gemini-3.8-flash`; set only to a model enabled for your API project. |
| `OPENAQ_API_KEY` | Measured station readings | Optional. |
| `ADMIN_EMAILS` | Moderation and health dashboard | Comma-separated account emails. |
| `CRON_SECRET` | Vercel alert endpoint | Set the same secret in the Vercel project so scheduled requests are authenticated. |

## Deploy on Vercel

The repository includes `vercel.json` and is configured for the FastAPI application. Import the GitHub repository into the existing Vercel project or create a new project, then add `DATABASE_URL` and `SECRET_KEY` before serving traffic. Add optional provider keys as needed. Set `CRON_SECRET` to enable authenticated alert checks from the configured Vercel Cron Job; check the schedule supported by your Vercel plan.

Vercel storage is ephemeral. Without PostgreSQL, saved accounts, places, and reports cannot be relied on across instances or restarts. Configure the database and secrets in each Vercel environment where the app should run.

## Deploy on Render

`render.yaml` provisions a FastAPI web service and PostgreSQL database. Create a Blueprint from the repository, then provide `GEMINI_API_KEY` and `OPENAQ_API_KEY` if desired. The blueprint generates `SECRET_KEY` and supplies the database URL. For scheduled alerts, add the database's external connection URL as the GitHub Actions repository secret `DATABASE_URL`; `.github/workflows/alerts.yml` runs the alert job every 15 minutes. Optional `SMTP_HOST`, `SMTP_USER`, and `SMTP_PASS` secrets enable email notifications.

## Verify locally

```bash
pytest
```

The app uses Open-Meteo for modelled air quality and weather, OpenAQ for measured station data, OpenStreetMap routing and map tiles, Google News RSS, and Gemini for the optional advisor.
