# Replay page: win, next move and shot chance

The integrated page consumes all three independent prediction JSON files.
Next Move shows the top three joint class/team outcomes in the page and,
on wide videos, the top-right HUD. `same`/`other` is resolved against the
team on the matching current event in `events.csv`, not against a team's
pitch side. All model lookups share the per-half video clock, including
the original second-half stream's 1.0 s offset.

## Integrated setup (PowerShell)

From the repository root, with the pinned Python dependencies installed:

```powershell
New-Item -ItemType Directory -Path jobs/demo,web/public -Force
Copy-Item data/shared/events.csv jobs/demo/events.csv
python -m models.shot jobs/demo
python -m models.win jobs/demo
python -m models.next jobs/demo
Copy-Item jobs/demo/events.csv web/public/events.csv
Copy-Item jobs/demo/predictions/shot.json,jobs/demo/predictions/win.json,jobs/demo/predictions/next.json web/public
cd web
npm ci
npm test
npm run check
npx vite build
npm run dev
```

Supply `half1.mp4` and `half2.mp4` in `web/public/` as below. For an
authorized streaming walkthrough, server-only environment variables
`SOCCER_HALF1_URL` and `SOCCER_HALF2_URL` may instead contain HTTP(S) URLs
to those same original files before `npm run dev`. They are proxied by
Vite with range requests and are not bundled into the client. Do not
commit signed URLs or credentials. Keep original stream timestamps; a
re-encoded file that resets timestamps needs a matching clock offset.

Generate the optional player tracks using the instructions below. Missing
Next Move data gives a visible warning while win/shot remain available.
Missing tracks disable player tags; all three model HUDs still work.
Training-half predictions are explicitly labeled in sample. Percentages
in the next-move list are the top three of 24, so do not sum to 100%.

Plays one half of match 117092 and shows the shot-chance prediction from the latest event at the current video time, with a player overlay (tags, rings and a minimap). Static files only, no backend.

## Setup

Run from the repo root, with the Python environment from the main README active.

```bash
(cd web && npm install)
mkdir -p web/public
```

**Predictions.** `shot.json` comes from `models/shot/` (branch `feat/model-shot` until it is merged):

```bash
mkdir -p jobs/117092 && cp data/shared/events.csv jobs/117092/
python -m models.shot jobs/117092
ln -sfn ../../jobs/117092/predictions/shot.json web/public/shot.json
```

**Win chance** (optional). `win.json` comes from `models/win/`. The page also reads `events.csv` for the score (the `Goal` rows):

```bash
python -m models.win jobs/117092
ln -sfn ../../jobs/117092/predictions/win.json web/public/win.json
ln -sfn ../../jobs/117092/events.csv web/public/events.csv
```

The HUD shows a win-chance box under the shot box: score, and one bar split into A win, draw and B win, from the latest event. Assumed goal rates, not validated. It stays at the last event's value until the next event.

**Videos** (about 13.4 GB). Accept the dataset conditions on Hugging Face first.

```bash
hf auth login
hf download atomscott/soccertrack-v2 --repo-type dataset \
  --include "videos/117092/*" --local-dir data/soccertrack
ln -sfn ../../data/soccertrack/videos/117092/117092_panorama_1st_half.mp4 web/public/half1.mp4
ln -sfn ../../data/soccertrack/videos/117092/117092_panorama_2nd_half.mp4 web/public/half2.mp4
```

If the browser stutters or cannot play a file, make a 1920-wide H.264 copy (`docs/ARCHITECTURE.md`) and link that instead.

**Player overlay** (optional). Needs the GSR tracking files (`gsr/117092/`, about 5.4 GB, the same files data prep reads):

```bash
hf download atomscott/soccertrack-v2 --repo-type dataset --include "gsr/117092/*" --local-dir data/soccertrack
python web/tracks.py data/soccertrack/gsr/117092/117092_1st.json 1 jobs/117092/tracks_half1
python web/tracks.py data/soccertrack/gsr/117092/117092_2nd.json 2 jobs/117092/tracks_half2
for h in 1 2; do for ext in bin json; do
  ln -sfn ../../jobs/117092/tracks_half$h.$ext web/public/tracks$h.$ext
done; done
```

Each half takes a few minutes and writes 12 to 18 MB. Without these files the page still works, without the overlay.

**Run.**

```bash
cd web
npm run dev     # open the printed localhost URL
npm test        # lookup, track and camera tests
npm run check   # type check
```

Everything linked into `web/public/` is ignored by git.

## What it shows

- Each half has its own video and its own predictions. The clock restarts near 0 in the 2nd half.
- The big number is the latest event's `p_shot`: the chance that event's team has a shot or goal within the next 10 events. Each team's row shows the value from that team's own latest event.
- 1st half: labelled training data. The model was fitted on those events, so its numbers there are not a fair test.
- Goal estimate: a rough heuristic, `p_shot` times a fixed goals-per-shot rate. Not validated.
- The panel follows the video's `timeupdate` event, about 4 times a second, so it can lag an event by up to about 0.25 s.
- Team sides come from the event annotations (A is the left side in the 1st half). On the video, A wears blue and B white.
- The 2nd-half video stream starts at 1.0 s, so its first frame is shown from video time 0:01. The page subtracts this (`VIDEO_START_S` in `src/replay.ts`) before looking up events and tracks.

## Player overlay

- A replay of the dataset's annotated tracking (GSR), not detection from the video. Players without a GSR position that frame have no tag.
- Tags show jersey numbers in kit colours: blue for team A, white for team B, yellow for the goalkeepers. The minimap uses the same positions, with the far touchline on top as in the video.
- Where a tag sits: `web/tracks.py` takes each player's GSR pitch position and projects it with a camera fitted to the GSR pitch-line points (`web/camera.py`; 61 points, median 2 px from their lines). The GSR image boxes are not used: on this curved panorama they miss players by up to about 150 px.
- GSR pitch positions are snapped to a grid of about 1 m, so each is averaged over 11 frames (0.44 s). Tags can sit about a player's width off, mostly on the near side.
- The overlay redraws on every frame the video presents. Use the page's **Full screen** button: the video's own full screen would hide the overlay.
- The HUD repeats the panel below: each team's latest shot chance, the base rate (white tick, the 1st-half positive rate) and whether the half is training data.
