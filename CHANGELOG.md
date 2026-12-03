# Changelog

## 17.11.15 (2026-12-03)

* Documentation only: Open WebUI v0.13.5 checked by hand through the proxy, including two tabs at once (see PRODUCTION.md and `examples/trial/CLIENTS.md`).

## 17.11.13 (2026-12-03)

* Documentation pass only, no code change: README "Status" section, real-use commands use `lschedaemon`, layout lists the proxy/calibration/report modules and the trial kit; PRODUCTION.md now records what was validated on the 6 GB laptop (3B+1B 8-hour run, 7B+1B conflict, failure drill on both machines, client checks) and the drain/outage/calibrate fixes; stale "not measured" statements corrected.

## 17.11.12 (2026-12-03)

* Real-client checks: `examples/trial/clients_check.py` (protocol shapes for Ollama and OpenAI-compatible clients, streaming and not, plus the `ollama` and `openai` packages when installed; fails a request that bypassed lsched) and `examples/trial/CLIENTS.md` (Open WebUI checklist). Tested against the fake server only; real results are the point of running it.

## 17.11.11 (2026-11-30)

* Trial kit for 6 GB cards: `workday.3b*.json` use `qwen2.5:3b` + `llama3.2:1b`, which are meant to stay loaded together. The README's small-card section now says that `qwen2.5:7b` + `llama3.2:1b` does not fit together on 6 GB (measured: Ollama evicts one when the other loads).

## 17.11.10 (2026-11-30)

* Fix (seen in the failure drill on the 6 GB laptop): `lschedaemon drain` never finished while a request was queued but not yet admitted. A drain stops admission, so a queued request could not run and the daemon waited for it until its client gave up. Requests still queued when a drain begins are now refused with 503 + `Retry-After: 30`, like new ones; running requests finish. `pause` is unchanged (queued requests wait and are served after `resume`).

## 17.11.9 (2026-11-30)

* `calibrate` waits up to 15 s for the server to list a model it has just loaded (it checked once after 0.5 s) and, if the model still is not listed, says what the server does list and what it answered to the load request.

## 17.11.8 (2026-11-30)

* Trial kit for an 8 GB card: `workday.small.json`, `workday.small.unattended.json`, `workday.small.drill.json` use only `qwen2.5:7b` and `llama3.2:1b` (the chat uses the 7B). Documented in `examples/trial/README.md`.

## 17.11.7 (2026-11-19)

* Fix (seen in failure drill 4): after an Ollama outage the daemon audited `EVICTION_SUSPECTED` for every model the restarted server no longer had loaded. A server that answers again after failed polls and has lost models is now audited once as `MODEL_SERVER_RESTARTED` (with the list of models); no eviction is suspected and no conflict is learned from it.
* Fix: `/lsched/health` took about 24 s to report an outage (five failed polls at 5 s). It now turns unhealthy after two failed polls (about 10 s), or at once when the proxy cannot reach the model server, and recovers on the next good poll. The `server_unreachable` alert still fires at five.

## 17.11.6 (2026-11-19)

- Failure drill: the analyst and reviewer had no files to read in the first real run, so the setup check failed. The drill now copies `.py/.md/.txt` files into the agents' folder (`--docs DIR`, default the lsched package) and refuses to start if there are none. `workday.py` warns when its docs folder is empty.
* Fix (`examples/trial/workday.py`): the reviewer's `write_note` saved into `notes/`, so `reviews/` looked almost empty. Each agent now saves to its own folder.
* README: dependencies section, how this was made (AI-assisted development), non-affiliation notice.
* Commands in the docs, `--help` (`usage: lschedaemon`) and printed hints now say `lschedaemon`; `deploy/lsched.service` is now `deploy/lschedaemon.service`.
* Distribution renamed `lschedaemon` (command `lschedaemon`); the module stays `lsched`.
* Apache License 2.0 (`LICENSE`, `NOTICE`), license and author in `pyproject.toml`.

## 17.11
* Failure drill runner `examples/trial/drill.py` (drain, kill -9, optional Ollama outage; PASS/FAIL report).
* Fix: `lsched drain` left its request in the database, so the next daemon drained and exited at once. Cleared when the drain finishes and at start.
* The daemon announces saved operator settings (`lsched tune`) when it starts and audits them as `restored`; `lsched tune --reset` clears them.
* `pyproject.toml` (`pip install .` gives an `lsched` command), CI workflow, this changelog, rewritten PRODUCTION.md header.

## 17.10.1
* Fix: the proxy answered `HEAD` with 501, so the `ollama` command failed through it. It is forwarded now; duplicate Server/Date headers are no longer sent.

## 17.10
* Real-agents trial kit `examples/trial/` (tool-calling agents on `/api/chat`, configs, `collect.sh`); `--config` falls back to `tomli` on Python 3.10.

## 17.9
* `--proxy-protect-interactive` (also `lsched tune --proxy-protect-interactive on|off`): new background requests wait while an interactive one is answered.
* Multi-agent workload `examples/agents/desk.py`, Ollama timings in the agent logs, two-user and soak runners.
