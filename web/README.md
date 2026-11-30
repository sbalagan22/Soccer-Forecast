# Replay page: shot chance

Plays one half of match 117092 and shows the shot-chance prediction from the latest event at the current video time. Static files only, no backend.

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

**Videos** (about 13.4 GB). Accept the dataset conditions on Hugging Face first.

```bash
hf auth login
hf download atomscott/soccertrack-v2 --repo-type dataset \
  --include "videos/117092/*" --local-dir data/soccertrack
ln -sfn ../../data/soccertrack/videos/117092/117092_panorama_1st_half.mp4 web/public/half1.mp4
ln -sfn ../../data/soccertrack/videos/117092/117092_panorama_2nd_half.mp4 web/public/half2.mp4
```

If the browser stutters or cannot play a file, make a 1920-wide H.264 copy (`docs/ARCHITECTURE.md`) and link that instead.

**Run.**

```bash
cd web
npm run dev     # open the printed localhost URL
npm test        # lookup tests
npm run check   # type check
```

Everything linked into `web/public/` is ignored by git.

## What it shows

- Each half has its own video and its own predictions. The clock restarts near 0 in the 2nd half.
- The big number is the latest event's `p_shot`: the chance that event's team has a shot or goal within the next 10 events. Each team's row shows the value from that team's own latest event.
- 1st half: labelled training data. The model was fitted on those events, so its numbers there are not a fair test.
- Goal estimate: a rough heuristic, `p_shot` times a fixed goals-per-shot rate. Not validated.
- The panel follows the video's `timeupdate` event, about 4 times a second, so it can lag an event by up to about 0.25 s.
- Team sides come from the event annotations (A is the left side in the 1st half). They are not checked against the video.
