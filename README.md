# Baseball Swing Critique (MVP)

A zero-cost, client-side web app that analyzes a baseball hitter's swing from video using MediaPipe BlazePose + simple, rule-based metrics. No servers, no API keys, no data uploads.

## Features
- Upload a video and get pose keypoints per frame (runs in your browser)
- Detect swing phases: stance → load → stride → contact → follow-through
- Compute metrics: head stability, hip–shoulder separation, stride length, weight transfer, rotation timing
- Auto-generated coaching tips (rule-based, easy to tune)

## Recommended video
- **Side view** of the hitter (camera roughly parallel to the plate)
- Good lighting, ~30–60 FPS; keep the hitter mostly in frame

## Local run
1. Clone the repo.
2. Serve files locally (any static server). If you have Python:
   ```bash
   python3 -m http.server 8080
