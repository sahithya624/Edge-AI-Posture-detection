# Edge-AI Smart Bed Posture Monitoring (Web Dashboard + Laptop Webcam)

Local-only posture monitoring with Python + OpenCV + MediaPipe Pose.
No video is uploaded to cloud. Only structured alert metadata can be synced to Supabase.

## Features
- Live webcam posture detection in browser dashboard
- Role-based access control:
  - `admin`: dashboard + settings
  - `caregiver`: dashboard only
- Posture classification:
  - Supine
  - Side Left
  - Side Right
  - Prone
- Risk analysis rules:
  - Neck angle deviation > 30 degrees
  - Spine alignment deviation > 20 degrees
  - Shoulder compression (vertical shoulder difference threshold)
  - Body immobility > 45 minutes
- Medical risk explanation overlays on live frame
- Patient profiles with per-profile thresholds and cooldowns
- Optional Supabase alert sync (`posture`, `status`, `risk_reason`, `timestamp`)
- Smart alert escalation via webhook when risk persists (default 5 minutes)
- Live dashboard cards for all metrics
- Recent risk event history panel (local + Supabase sync state)
- Trend analytics charts:
  - Posture distribution
  - Risky minutes (daily/weekly)
  - Nightly risk count (daily/weekly)
- Session reporting exports:
  - CSV report
  - PDF report
- Clean modular architecture

## Project Structure
- `app_state.py` (persistent users + patient profiles)
- `camera.py`
- `pose_detector.py`
- `posture_classifier.py`
- `reporting.py` (session report rendering)
- `risk_analyzer.py`
- `supabase_client.py`
- `ui.py`
- `main.py` (desktop OpenCV window mode)
- `web_app.py` (web dashboard mode)
- `requirements.txt`
- `.env.example`

## Supabase Setup (Alerts Only)
1. Create a project in Supabase.
2. Run SQL:

```sql
create table if not exists posture_alerts (
  id bigint generated always as identity primary key,
  posture text not null,
  status text not null,
  risk_reason text not null,
  timestamp timestamptz not null
);

alter table posture_alerts enable row level security;

create policy "Allow inserts for alerts"
on posture_alerts
for insert
to anon
with check (true);
```

3. Copy `.env.example` to `.env` and set values.

## Run Locally (Web Dashboard)
1. Create and activate virtual env.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

2. Install dependencies.

```powershell
pip install -r requirements.txt
```

3. Start web dashboard app.

```powershell
python web_app.py
```

4. Open:

```text
http://localhost:8000/login
```

After login:

- Dashboard: `http://localhost:8000/dashboard`
- Admin settings: `http://localhost:8000/settings`

Landing and marketing pages:

```text
http://localhost:8000/
http://localhost:8000/features
http://localhost:8000/about
```

## Default Auth Accounts
Configured by `.env` on first run:

```text
ADMIN_USERNAME / ADMIN_PASSWORD
CAREGIVER_USERNAME / CAREGIVER_PASSWORD
```

## Reporting and Analytics
- Live analytics endpoint: `/api/analytics?range=daily` or `/api/analytics?range=weekly`
- Session summary endpoint: `/api/reports/session-summary`
- CSV download: `/reports/session.csv`
- PDF download: `/reports/session.pdf`

## Escalation Webhook
When the same risk persists beyond `escalation_persist_sec` of the active profile, app posts JSON to:

```text
ESCALATION_WEBHOOK_URL
```

Set `ESCALATION_COOLDOWN_SECONDS` to control resend interval.

## Optional: Desktop OpenCV Window Mode
If you want the original popup UI:

```powershell
python main.py
```

Press `q` or `Esc` to quit desktop mode.

## Performance Optimization
- Lower camera resolution using `FRAME_WIDTH` and `FRAME_HEIGHT`.
- Reduce `TARGET_FPS` to lower CPU load.
- Use lower model complexity in `pose_detector.py` for weaker laptops.
- Increase tracking confidence thresholds to reduce noise.
- Keep Supabase sync enabled only for alert events (already event-based).

## Offline Behavior
- Pose inference and posture classification run entirely on-device.
- No video frames are sent to cloud.
- Only minimal alert JSON is sent when risk is detected.
