# Trial: lsched on your real agents for a day or two

Goal: find out whether managed mode helps on your *actual* traffic, and catch what the synthetic test cannot. Nothing here needs
the fake server. Rollback is one line: point the agents back at `http://127.0.0.1:11434`.

## 0. Before you start
- **No real agents yet?** `examples/agents/` has a ready-made chat + router + batch workload for Ollama and a step-by-step guide
  (`examples/agents/README.md`). Use it as the trial workload until you have your own.
  `examples/agents/desk.py` is a fuller one: five agents that feed each other and work on a folder of real files.
- **Ready-made agents for this trial:** `examples/trial/` (README there) has tool-using agents, configs and a one-command report
  collector; follow it instead of steps 2-5 below if you have no agents of your own.
- **Python 3.10?** `lschedaemon run --config` needs 3.11+ or `pip install tomli`. Use command-line flags instead (see `examples/agents/README.md`, step 2).
- Python 3.10+, Ollama running, the repo unzipped (or `pip install .`, which gives the `lschedaemon` command). Pick a state dir: `export LSCHED_HOME=~/.lsched`.
- Write down which agents exist and which are interactive (you wait on them), service (routers, short calls) or background
  (batch). Everything unlabelled falls to `proxy_class` (default `service`).

## 1. Calibrate once (about 10-20 min, uses the GPU)
    python3 -m lsched init
    python3 -m lsched calibrate --ollama auto --models qwen2.5:14b,mistral-nemo,llama3.2:1b,qwen2.5:7b --num-ctx 4096
Use the models and `num_ctx` your agents really use (check the Ollama logs or the agents' settings).

## 2. Config: copy `deploy/lsched.toml` to `$LSCHED_HOME/lsched.toml`
- Fill `[classes]` with substrings of your agents' User-Agent, or set the header `X-Lsched-Class: interactive|service|background`
  in the agent where you can.
- Enable `preload` only for models that will stay resident beside the batch model (README, "Which setup?"). If unsure, leave it off
  for the first day and compare.
- Set `min_run_s = 20` and `protect_after = 3` for the trial.

## 3. Run
    python3 -m lsched run --config $LSCHED_HOME/lsched.toml
(or the systemd user unit in `deploy/lschedaemon.service`). Point each agent's Ollama base URL at `http://127.0.0.1:11435`.
Check: `curl -s localhost:11435/lsched/status` and `python3 -m lsched top`.

## 4. During the trial
- Use things normally. Note by hand, with the time, any moment that felt slow or wrong; that is the ground truth the audit lacks.
- If anything misbehaves, stop lsched and repoint the agents to port 11434. Abort criteria: an agent errors repeatedly through
  the proxy; chat waits longer than it did without lsched; a batch job is requeued to FAILED.

## 5. What to send back
    python3 -m lsched report                # whole period (add --since 24 for the last day)
    python3 -m lsched report --json > report.json
    python3 -m lsched verify                # audit chain intact
    python3 -m lsched audit --last 300
plus the notes on slow moments, and which agents mapped to which class. The report counts only requests that waited over 1 s, were
cold or evicted something, so also tell me roughly how many chats and routes you made.

## What good looks like
Interactive slow-or-cold requests rare with max wait near one model load (10-15 s for a 14B), no FAILED jobs, preempts and
requeues that resolve (not hundreds), no `PRELOAD_FAILED`, no repeated `EVICTION_SUSPECTED`, and few `PRELOAD_EVICTED` (each one means a preload was wasted).
