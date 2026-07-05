# Team Markhor — Track 1: Hybrid Token-Efficient Routing Agent

AMD Developer Hackathon: ACT II. Agent decides per-task whether to answer
with a free local model or escalate to a paid Fireworks API call, trying
to minimize remote tokens without dropping below the accuracy threshold.

## How it works

`src/router.py` asks the local model first. It escalates to the remote
model (Fireworks) if either:
- local confidence is below `CONFIDENCE_THRESHOLD` (default 85), or
- the prompt matches a known trick-question pattern (`TRAP_PATTERN`),
  regardless of confidence — the local model is measurably overconfident
  on these, so confidence alone can't be trusted for them.

These numbers aren't guesses — they came from `practice/run_sweep.py`,
a simulation built to validate the design before wiring up real models.
Run it yourself:

```bash
cd practice && python3 run_sweep.py
```

It generates 800 synthetic tasks, sweeps confidence thresholds, and prints
real accuracy/token numbers, including an ablation showing exactly what
the trap-pattern override buys you. This is how threshold=85 was chosen.

## Repo layout

```
src/
  config.py            # model IDs, threshold, env-driven — edit this at kickoff
  local_client.py       # real client for the local model (any OpenAI-compatible endpoint, e.g. vLLM)
  fireworks_client.py   # real client for the remote model via Fireworks API
  router.py             # the routing decision (route())
  eval.py               # reads tasks.jsonl, writes answers.jsonl, optional local scoring
practice/
  tasks.py              # synthetic task generator (trivia / math / logic-trap)
  sim_models.py         # calibrated stand-ins for local/remote model behavior
  sim_router.py         # same routing logic, wired to the simulated models
  run_sweep.py          # threshold sweep + trap-override ablation, real measured output
```

## Before kickoff (tonight/tomorrow)

1. Fill in `.env` (copy from `.env.example`) once Fireworks credits land and
   your AMD Developer Cloud GPU instance is up.
2. Sanity check without hitting any network: `cd src && python3 eval.py --dry-run`

## At kickoff

1. Real task file lands — check its exact format against what `src/eval.py`
   expects (`{"id", "prompt"}` per line). Adjust `load_jsonl`/field names if
   the real format differs.
2. Update `LOCAL_MODEL_NAME` / `FIREWORKS_MODEL` in `.env` to the actual
   revealed model IDs.
3. Point `LOCAL_MODEL_URL` at your AMD Developer Cloud instance running
   vLLM (or whatever serves an OpenAI-compatible endpoint).
4. **Get the dumb baseline submitted first**: force everything remote
   (skip the router, call `fireworks_client.ask` directly on every task)
   so there's a working submission within the first hour. Optimize after.
5. Re-run `practice/run_sweep.py`-style threshold tuning against a sample
   of the *real* revealed tasks once you have gold answers for even a
   small labeled subset — the 85 threshold was tuned on synthetic data,
   not the real distribution.

## Known limitations (be aware of these, don't get blindsided)

- `TRAP_PATTERN` in `router.py` is a hand-written regex validated only
  against synthetic templates (100% catch rate there is suspiciously
  clean). Real trick questions will phrase things differently — treat
  this as a starting point, broaden it as real task phrasing is observed.
- The threshold=85 pick came from a **single-seed** sweep. Before trusting
  it on the real leaderboard, re-run the sweep with a few different seeds
  — the practice run itself found threshold=90 scoring *below* 85 purely
  from sampling noise, so small deltas aren't reliable signal yet.
- Docker build has not been runtime-verified yet (`docker build .` +
  `docker run`) — Docker Desktop wasn't running when this repo was
  scaffolded. Run `docker build -t track1 . && docker run --env-file .env
  track1` yourself once Docker is up, before relying on it for submission.

## Run it

```bash
# practice / validate the design (no credentials needed)
cd practice && python3 run_sweep.py

# real run once .env is filled in and models are up
cd src
cp ../.env.example ../.env   # then edit ../.env
python3 eval.py --tasks tasks.jsonl --out answers.jsonl
```
