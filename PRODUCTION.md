# Running lsched for real agents

Tested against a fake Ollama server and simulated hardware (335 tests, v17.11.15), and on two real machines:
* a WSL2 laptop with a Quadro RTX 5000 Max-Q (16 GB), Ollama 0.40.14, qwen2.5:14b / 7b / llama3.2:1b / mistral-nemo, `num_ctx` 4096;
* a second laptop with a Quadro RTX 3000 (6 GB), Ollama 0.40.19, qwen2.5:3b / 7b and llama3.2:1b, `num_ctx` 4096 (installed from scratch
  with `pip install .` in a virtual environment).

**Validated on the 16 GB machine**
* The request proxy in front of Ollama with three classes: a chat that starved for 600-890 s against a cold 14B when going direct was answered
  about once a minute through lsched; a 2-hour soak with five agents (5,845 calls, 0 errors, flat throughput and memory); two chat users at once.
* A trial with tool-calling agents (`examples/trial/`): about 1,060 agent calls in 1.4 h with 0 errors; chat waits imposed by lsched 0-2.4 s;
  the slow chat starts were the cold ones after more than 5 minutes idle (about 3-4 s felt).
* `--proxy-protect-interactive` helps when several chat users share the 14B; with one chat user it mainly costs background throughput.

**Validated on both machines: the failure drill** (`examples/trial/drill.py`, v17.11.10 and later): a drain with requests in flight (new requests get 503 with
`Retry-After`, the daemon exits 0 in 5-10 s, DRAINED is audited, no answer cut off), `kill -9` of the daemon (restart on the same home, agents carry on,
audit chain intact) and a real Ollama outage (`systemctl stop`: clean 502s, health unhealthy at once, healthy again 6 s after Ollama returns, every agent
served again).

**Validated on the 6 GB machine**
* `qwen2.5:3b` + `llama3.2:1b` (calibration: kept together in both orders, 3,811 of 6,144 MB): an 8-hour run with a scripted chat, two background
  agents and a service agent: 6,122 requests, 0 errors, 0 evictions, no waiting inside lsched, flat first-token times hour by hour, audit chain intact.
* `qwen2.5:7b` + `llama3.2:1b` do not stay loaded together on 6 GB (calibration: Ollama evicts one when the other loads; the 7B is only 82% on the
  GPU). lsched handled the resulting swaps (28 evictions in 12 minutes; service waits up to 31 s) and the drill passed, but this pairing is a stress
  test, not a setup to run.
* Client protocols through the proxy (`examples/trial/clients_check.py`): Ollama and OpenAI-shaped requests, streamed and not, and the `ollama` and
  `openai` Python packages (17 of 17 checks).

**Open WebUI v0.13.5** (6 GB laptop, Ollama connection to the proxy on port 11435, `qwen2.5:3b`): the model list filled in, answers streamed word by word, chat titles
appeared, and stopping an answer left nothing in flight and the next chat worked at once. lsched added no wait (0.000 s) and a watcher showed requests admitted
immediately; one prompt produces about 4 proxy requests (answer plus Open WebUI's own title and similar calls). One first prompt of a session stalled for
minutes with no error logged anywhere and was not reproduced on the next cold start; the cause is unknown (nothing points to lsched, which had admitted
nothing slower than 0 s, but it was not excluded). Two browser tabs asking at once both answered, one after the other (Ollama serves one request at a time per model); the second tab showed a popup containing the first tab's response, which looks like Open WebUI's own completed-chat notification and was not investigated.

**Not validated anywhere yet:** other chat front ends and other Open WebUI versions (checklist: `examples/trial/CLIENTS.md`), `OLLAMA_NUM_PARALLEL` above 1, other
GPUs or Ollama versions than the two above, job-path (`lschedaemon submit`) preemption under real load beyond the early smoke tests, runs of days.

**Things that surprised us (read before relying on it)**
* Saved `lschedaemon tune` settings are restored at every start and override the matching flags (v17.11 prints them at start; `lschedaemon tune --reset` clears them).
* A drain left in the database used to make the restarted daemon exit at once (fixed in v17.11). A drain used to wait for requests that were queued
  but not yet admitted, which a drain never admits, so it could hang until their clients gave up (found on the 6 GB laptop, fixed in v17.11.10:
  queued requests now get 503 with `Retry-After`).
* After an Ollama outage the restarted server has no models loaded; that used to be audited as `EVICTION_SUSPECTED` for each model (fixed in
  v17.11.7: it is one `MODEL_SERVER_RESTARTED` row). `calibrate` checked `/api/ps` once, half a second after loading a model, and failed on one
  machine; it now waits up to 15 s and says what the server listed (v17.11.9).
* The `ollama` command sends `HEAD /` before every command; the proxy rejected it until v17.10.1. Other clients may send requests that have not been seen yet.
* Ollama serves one request at a time per loaded model on this card, so two chat users on the 14B queue behind each other regardless of lsched.

## The pieces

| piece | what it does | command |
|---|---|---|
| calibration | measures each model's real VRAM size and which model pairs the server will not keep resident together (both load orders); saved with a fingerprint of the environment | `lschedaemon calibrate --models a,b,c` |
| pair conflicts | the ledger never places a cold model next to a conflicting one (since v17 only in the order that breaks the pair, measured by the probe); an idle conflicting model is evicted first, a busy one makes the GPU unavailable. Finer than the old global VRAM reserve | automatic after calibrate |
| run-time learning | when the server drops an idle model soon after one other model was loaded, the pair can be remembered (`CONFLICT_LEARNED`, `learned_conflicts.json`). **Off by default (v16.1)**: in the first v16 rerun it appears to have blamed the small router model for evictions it only suffered as collateral; without it such events are audited as `EVICTION_SUSPECTED` | opt-in `--learn-conflicts` |
| request proxy | an Ollama-compatible endpoint; agents change only their base URL. Requests are queued by class, admitted by the ledger, never cut off mid-stream | `lschedaemon run --ollama --proxy-port 11435` |
| anti-thrash | `--min-run-s N` (a job is not preempted until it has run N s), `--protect-after N` (a job pushed aside N times stops being a victim); in the proxy `--proxy-hold` and `--proxy-max-wait` | off by default (jobs), hold 5 s (proxy) |
| outside VRAM | `--watch-external-vram`: VRAM used by other programs is treated as unavailable | opt-in, not validated |
| service | one daemon per state directory (lock file), TOML config file, systemd user unit | `deploy/` |

## First run on the laptop

1. `lschedaemon init`, then with nothing else using the GPU: `lschedaemon calibrate --models mistral-nemo,qwen2.5:14b,llama3.2:1b,qwen2.5:7b --num-ctx 4096`
   (takes several minutes; it unloads every model). Expect `qwen2.5:14b + qwen2.5:7b` to be listed as conflicting in ONE order (loading the 14B while the 7B is resident). A calibration.json written by v16 or earlier is read as conflicting in both orders; rerun `lschedaemon calibrate` to get the directed form.
2. `lschedaemon run --ollama --proxy-port 11435`. The start-up lines say whether the calibration was loaded or ignored as stale.
3. Point one agent at `http://127.0.0.1:11435` and send it a request with `curl -H 'X-Lsched-Class: interactive' ...`. The response
   carries `X-Lsched-Wait` and `X-Lsched-Cold`. `curl localhost:11435/lsched/status` shows the queue, `/lsched/metrics` is Prometheus text.
4. To compare with the old behaviour of the workload test: `python3 workload_test.py --heavy --arms U,M --reps 2` now uses pair
   conflicts instead of a global reserve (`--legacy-reserve` brings the reserve back). **Please rerun it once**: for this
   laptop the two should schedule the same way (the only conflicting pair is 14B + 7B), but that is a prediction, not a measurement.

## Behaviour to know about

* **Preemptions count against `max_requeues` (default 3).** A background job preempted more often than that is marked FAILED. For
  jobs that interactive requests will preempt regularly pass `lschedaemon submit --max-requeues N` (new in v17.1; the workload test uses 20, which a run of 20+ chat
  questions can still exhaust). Treating a preemption as a failure is questionable; the default has not been changed.
* **A preempted job is held until the job it was preempted for has started** (v17.1, `fence_max_s`, default 60 s), so a victim that
  leaves quickly does not restart into the room and get preempted again while a slower victim is still leaving.
* **Backfill also uses spare resources** (v17.2, `backfill_extra`): a job with a long wall limit may start beside a blocked head job
  if the head's earliest start does not change. Measured effect on the laptop: not yet known.
* **Start-up preload** (v17.3, `lschedaemon run --preload MODEL[=MB] ...`, `Daemon.preload`): loads models in the given order and pins them
  (no idle TTL, evicted last). Needs `--ollama`. Order matters (a big model loaded after an idle small one can drop the small one), and
  a model that would evict another or break a calibrated pair is skipped. A request that sets its own `keep_alive` overrides the
  server-side keep-alive of -1, so a pinned model that nobody uses can still be unloaded by the server after that; the ledger
  then forgets it at the next reconcile. Measured effect on the laptop: not yet known.

* **The unit of lost work is a request.** The proxy never aborts a request that is streaming (an agent cannot replay half an
  answer). A chat request that needs a model conflicting with one in flight waits for that request to finish (seconds for a
  tagger-sized item), and lower-class requests do not overtake it. Background JOBS holding a conflicting model are asked to
  yield (SIGUSR1), as before.
* **Model switches are not free.** Each switch costs a model load (measured 4-8 s for the 14B). The hold-down (`--proxy-hold`) and
  `--min-run-s` bound how often it happens; their defaults are guesses, not measurements.
* **Requests the proxy cannot account for pass through**: no model name, `options.num_gpu = 0` (CPU only), a model larger than the
  card, a model whose size is unknown (then its file size + 500 MB is used, flagged `size_estimated` in the audit).
* **Sizes are for the calibrated context.** A request that asks for a different `num_ctx` makes Ollama reload the model with a
  different size; reconcile corrects the ledger afterwards, but admission decisions in between use the calibrated size.
* **A job requeued after yielding to a request can take the room back** as soon as the request ends (the hold-down applies to
  requests, not to jobs).

**Trial and report (v17.4).** `TRIAL.md` is the runbook for a day or two on real agents; `lschedaemon report [--since HOURS] [--json]` summarises
the audit log and jobs for it. README "Which setup?" says when to use managed mode and when preload alone is enough.

**Preload upkeep (v17.5).** `preload_refresh_s` (config/Config, default 60) re-asserts keep_alive on preloaded models and reloads a lost one when it fits
without evicting and nothing is queued. Watch `PRELOAD_EVICTED` / `PRELOAD_WARNING` in `lschedaemon report`: they mean the preload is being wasted.
v17.5.4: a model in use (refs > 0) is not refreshed and the call gives up after 2 s. v17.5.3: the refresh load runs under the daemon lock and only while the ledger holds the model (outside the lock it could cancel an
eviction's unload); each refresh is audited as `PRELOAD_REFRESH`. Known gap: the refresh interval is also the longest a request-set short `keep_alive` can win; not measured on real Ollama.

## Operating it (v17.7)

Drain, restart after `kill -9` and an Ollama outage have been run against a real Ollama (see above). The rest of this section was tested against
the fake server and a real daemon process, plus the long runs listed above.

* **Unloads no longer hold the daemon lock.** Evicting a model used to call Ollama while every other request and the scheduler tick
  waited (a 7 GB model can take many seconds to unload). Now the ledger entry goes at once, the room is booked for the request that evicted
  it, and that request (not the others) waits for the unload before it is forwarded. `ADAPTER_UNLOAD` rows carry `took_s`. A model
  that is being unloaded, or was unloaded in the last 15 s (`unload_grace_s`), is not "adopted" back from `/api/ps`, which removes most
  `LEDGER_ADOPT` / `LEDGER_OVERCOMMIT` / `EVICTION_SUSPECTED` noise. `/api/ps` is also queried outside the lock, and a run of timeouts
  is audited once (and again at the 10th), not once per tick. Job-path evictions (`lschedaemon submit` jobs) still unload under the lock.
* **Restart.** Jobs still RUNNING when the daemon died are requeued and their orphan process group is killed (`RECOVER`); a restarted
  daemon adopts the models Ollama still holds. A second daemon on the same `--home` is refused (lock file).
* **Audit log.** Rows older than `--audit-keep-days` (default 30; 0 = keep all) are archived to `<home>/audit-archive/*.jsonl.gz` and removed hourly;
  `lschedaemon audit-prune --keep-days N` does it by hand. The hash chain stays verifiable (the last removed row's hash is stored as the anchor).
  The hourly check verifies the newest 100,000 rows; `lschedaemon verify` checks everything.
* **Schema versions.** `PRAGMA user_version`; a database from a newer lsched is refused with a clear message, and `store.MIGRATIONS` holds
  future data migrations (run in one transaction each). There are none yet.
* **Controls without restarting** (they write to the database; the daemon applies them within a tick, so there is no network admin surface):
  `lschedaemon pause` / `lschedaemon resume` (running work continues, nothing new is admitted), `lschedaemon drain` (new requests get 503 + Retry-After, the daemon
  exits 0 when current work has finished, for upgrades), `lschedaemon tune --proxy-hold S --proxy-max-wait S --proxy-max-queue S`.
* **Health and alerts.** `GET /lsched/health` (also `lschedaemon health [--url ...]`, exit 0 = ok) is unhealthy when the tick loop stopped, `/api/ps`
  failed twice in a row (about 10 s), or the proxy could not reach the model server since the last good poll (v17.11.7; it was 5 failed polls, 24 s). `--alert-cmd CMD` runs CMD on `slow_request` (a request waited `--alert-wait-s`, default 300), `server_unreachable` (still after 5 failed polls)
  and `audit_chain_broken`, with `LSCHED_ALERT_KIND` / `LSCHED_ALERT_JSON` in its environment, at most once per kind per 5 minutes; every alert is also an `ALERT` audit row.
  The starvation bound makes a background request legitimately wait `--proxy-max-wait` (120 s), so keep `--alert-wait-s` above it.
* **Service.** `deploy/lschedaemon.service` is a systemd user unit (flags, not `--config`, so it works on Python 3.10); stopping it drains first.
* **Soak.** `python3 tests/soak.py 600` runs five mixed agents through the proxy for ten minutes against the fake server and prints file
  descriptors, threads, queue length and audit rows over time. A 90 s run served 2,119 requests with no errors, flat descriptors and threads and about
  3 audit rows per second, which is why the pruning exists (~260,000 rows a day at that load).

**v17.7.1.** Evictions made off the lock need two ordering guarantees the lock used to give for free: (1) requests for the evicted model are held
until the evicting request has its first response bytes (`Gate._loading`, max 120 s), (2) the evicting request waits until `/api/ps` stops listing the model
(max 8 s, `took_s` in `ADAPTER_UNLOAD` includes it). Without them a busy evicted model kept the new one from loading (measured: 600 s chat stall).

## Not done

* Other model servers (llama.cpp, vLLM, LM Studio): there is still only the Ollama adapter.
* An independent code review.
* Multi-GPU placement of adopted models (the server gives no GPU index; they go to GPU 0).
* Authentication or TLS on the proxy (it binds 127.0.0.1 by default; do not expose it).
* A nightly test against a real Ollama, and soak tests with a real agent framework (`tests/soak.py` runs a mixed load against the fake server only).
* Re-running calibration automatically: a stale calibration is ignored with a warning; you run `lschedaemon calibrate` again.
* The server's own `OLLAMA_*` settings are not visible from here; recalibrate after changing them.
