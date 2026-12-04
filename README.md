# Squat Check

Browser-only, side-view barbell squat analysis against a document-derived skill.
Pose tracking (MediaPipe Pose Landmarker, in-browser WASM) → rep detection → per-rep checks → synchronized canvas overlay + structured findings. No backend, no API keys, no env vars. Video never leaves the device.

## Run locally
`python3 -m http.server 8000` then open http://localhost:8000 (ES modules and fetch need http, not file://).

## Deploy free on GitHub Pages (public, no login needed to view)
1. Create a **public** repo, push these files to `main`.
2. Settings → Pages → Source: *Deploy from a branch* → `main` / `(root)` → Save.
3. Open `https://<user>.github.io/<repo>/`.

## Free hosting options (all serve static files over https)
| Host | Steps |
|---|---|
| GitHub Pages (recommended) | See above. URL: `https://<user>.github.io/<repo>/` |
| Netlify | app.netlify.com/drop → drag the project folder in. Instant URL. |
| Cloudflare Pages | Workers & Pages → Create → Connect to Git → pick repo, build command empty, output dir `/`. |
| Vercel | vercel.com → Add New Project → import repo, Framework: Other, no build. |

## The skill
`skill/squat_skill.json` holds every rule, its reference-page citation, thresholds, feedback text and the list of criteria that cannot be assessed from the side. Edit a value (e.g. `BACK_ANGLE.target_deg`) and reload: findings change, no code edit. Values labelled `app_assumption` are NOT from the PDF.

## Build note (fill in your actuals)
- Architecture: static site; MediaPipe full pose model (float16) in browser; 15 fps sampling by seeking; 3-frame median smoothing; reps = prominent hip-height maxima ≥1 s apart.
- Decisions are deterministic code. No LLM is used at runtime (feedback text comes from the skill); an LLM would need a server-side key.
- Cost: build = your AI usage; per video = $0 (client-side).
- Time spent: ___ h.
- Known limits: barbell is NOT detected (shoulder landmark is a proxy, labelled estimate); patella top is estimated; one person only; tolerances for "about 45°", midfoot and bar path are app assumptions; MOV decoding is browser-dependent; no front-view criteria.
- Not done: real plate/bar detection (e.g. a fine-tuned detector), server-side LLM phrasing, rack/unrack checks.

## Evidence to collect (you must do this)
Run the common sample and one hard clip (front view or low light). Scrub frames, screenshot landmarks, bar proxy and findings, and write claim → how verified → result.

## AI-usage note (fill in)
Delegated: scaffolding, skill extraction. Inspected: thresholds vs PDF, landmark placement. One real mistake you caught: ___ (e.g. an invented threshold, swapped sides, double-counted reps).
