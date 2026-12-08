# lschedaemon

**A scheduler for local AI agents that share one GPU.** It sits in front of [Ollama](https://ollama.com), decides which request runs
and which model stays loaded, and keeps your chat from waiting minutes behind a batch job. Pure Python, no dependencies, Apache-2.0.

[![PyPI](https://img.shields.io/pypi/v/lschedaemon)](https://pypi.org/project/lschedaemon/)
[![Python](https://img.shields.io/pypi/pyversions/lschedaemon)](https://pypi.org/project/lschedaemon/)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue)](LICENSE)

```bash
pip install lschedaemon
```

## The problem

Run one chat model and a few background agents (a summarizer, a tagger, a reviewer, a router) on a single GPU with Ollama and you meet the
same failures. Ollama serves a loaded model one request at a time, and it will not load a second model while the first one is busy. So a chat
question can sit behind a batch job for minutes, or never get a first token at all. Models evict each other without telling you. Nothing
tells you why a request was slow.

## What lschedaemon does

It is a drop-in proxy: your agents and apps change **only their base URL** (`http://127.0.0.1:11435` instead of `:11434`).

- **Priorities.** Every request has a class: `interactive` (a person is waiting), `service` (routers, short calls) or `background`
  (batch work). Higher classes go first, and a background request is held back only for a bounded time, never starved.
- **Memory accounting.** It knows how much VRAM each model really uses (it measures them with `lschedaemon calibrate`), which pairs of
  models your Ollama will not keep loaded together, and plans around that instead of finding out by thrashing.
- **No cut-off answers.** A request that is already streaming is never aborted.
- **Fewer reloads.** A hold-down keeps the chat model loaded between questions, and preloading warms models at start-up.
- **Operations.** Pause, resume and drain without a restart, a health endpoint (`/lsched/health`), Prometheus metrics, alert hooks,
  a systemd unit, and a report that summarises a day of traffic (`lschedaemon report`).
- **A tamper-evident audit log.** Every decision (admitted, waited, evicted, preempted) is recorded in a SQLite hash chain, so "why was
  that slow?" has an answer, and `lschedaemon verify` finds edited or deleted rows.
- **Jobs, too.** Besides the proxy, it can schedule whole processes Slurm-style: CPU, RAM and VRAM budgets, fair share, backfill,
  preemption with checkpoints, wall-time, token and tool-call limits.

## What it measured

On a 16 GB laptop GPU (Quadro RTX 5000 Max-Q, Ollama, WSL2), chat on `qwen2.5:14b`, a router on `llama3.2:1b`, two batch agents on `qwen2.5:7b`,
all started cold:

| | Chat first answer | Router | Batch work done |
|---|---|---|---|
| Straight to Ollama (2 runs) | **no answer in 601 s** (the agents' timeout) | no answer for ~601 s | 156-159 calls |
| Through lschedaemon (3 runs) | median 0.3 s, worst 10-16 s (the one cold load) | worst 1.7-10.8 s | 125-133 calls |

The price is batch throughput (about 15-20% fewer batch calls here), because batch agents yield the card to the chat. That is the point
of the tool. A five-agent workload with one chat user showed the same pattern: unmanaged Ollama answered the chat once in 15 minutes
(first token after 890 s); through lschedaemon it answered 15 to 18 times. Also measured:

- **8 hours on a 6 GB laptop GPU** (Quadro RTX 3000, `qwen2.5:3b` + `llama3.2:1b`, five scripted agents): 6,122 requests, 0 errors,
  0 evictions, no waiting inside lschedaemon, first-token times flat hour by hour, audit chain intact.
- **A failure drill on both machines:** drain with requests in flight, `kill -9` of the daemon, and a real Ollama outage. Everything
  recovered and the audit chain stayed intact.
- **Real clients:** the `ollama` and `openai` Python packages (streamed and not), `curl`, and Open WebUI v0.13.5.

These are a few runs on two machines, not a benchmark: read them as the size of the effect. The full tables, the runs that did not
go well, and what was **not** tested are in [`PRODUCTION.md`](PRODUCTION.md) and further down this page.

## Quick start

You need Python 3.10+, Ollama running, and the models you use already pulled.

```bash
pip install lschedaemon
export LSCHED_HOME=~/.lsched          # where it keeps its state (set this in every terminal you use)
lschedaemon init                      # detects your CPUs, RAM and NVIDIA GPUs
lschedaemon calibrate --models qwen2.5:3b,llama3.2:1b --num-ctx 4096   # a few minutes; unloads your models
lschedaemon run --ollama --proxy-port 11435                            # leave this running
```

Use the same `--num-ctx` your agents use. Then point a client at the proxy, and optionally say who it is:

```bash
curl -s localhost:11435/api/generate -H 'X-Lsched-Class: interactive' \
  -d '{"model":"qwen2.5:3b","prompt":"hello","stream":false}' -D - | grep -i x-lsched
```

```python
from ollama import Client            # pip install ollama
Client(host="http://127.0.0.1:11435", headers={"X-Lsched-Class": "interactive"}).chat(
    model="qwen2.5:3b", messages=[{"role": "user", "content": "hello"}])
```

The response carries `X-Lsched-Wait` (seconds spent waiting in lschedaemon) and `X-Lsched-Cold` (whether the model had to be loaded).
Requests with no header get the proxy's default class (`service`); you can map clients to classes in a config file. See what is
happening with `lschedaemon top`, `curl localhost:11435/lsched/status`, and `lschedaemon report`.

For Open WebUI, set its **Ollama API** connection to `http://127.0.0.1:11435`. A step-by-step trial with ready-made agents is in
[`examples/trial/README.md`](examples/trial/README.md); setup for a 6-8 GB card is there too.

## How it works

```
 your agents / chat UI                 lschedaemon                              Ollama
 ─────────────────────        ┌──────────────────────────────┐        ┌──────────────────┐
  chat  (interactive) ───────▶│ proxy: queue by class        │        │ loaded models    │
  router (service)    ───────▶│ ledger: VRAM per model,      │───────▶│ one request at a │
  batch  (background) ───────▶│   conflicting pairs, holds   │        │ time per model   │
                              │ audit log (SQLite hash chain)│◀───────│ /api/ps          │
                              └──────────────────────────────┘        └──────────────────┘
```

The scheduling decision is a pure function of the resource ledger, so it is tested without a GPU: the test suite (335 tests) runs against
a fake Ollama server.

## Honest status

A **validated proof of concept**, not a finished product.

- **Tested on:** two NVIDIA laptops (16 GB and 6 GB), Ollama 0.40.x, Linux and WSL2.
- **Not tested:** AMD or Apple GPUs, other Ollama versions, `OLLAMA_NUM_PARALLEL` above 1, runs of days, other model servers
  (llama.cpp, vLLM and LM Studio have no adapter yet).
- **Not built:** authentication or TLS on the proxy (it binds to `127.0.0.1`; do not expose it), and an independent code review. A large
  part of the code was written with AI assistance and verified by tests and the hardware runs described here; see "How this was made" below.

Bug reports with the output of `lschedaemon report` and `lschedaemon audit --last 100` are the most useful contribution.

**More:** [`PRODUCTION.md`](PRODUCTION.md) (what is validated, what is not, operating it) ·
[`TRIAL.md`](TRIAL.md) (run it on your own agents for a day) · [`WORKLOAD.md`](WORKLOAD.md) · [`CHANGELOG.md`](CHANGELOG.md)

The project is called **lschedaemon** (the name `lsched` is used by another project). The command and the PyPI package are `lschedaemon`; the Python
module is `lsched`, and `python3 -m lsched <command>` is the same program.


---

# Reference and measurements

## Dependencies

None to run lsched: standard library only (Python 3.10+). Optional: `tomli` on Python 3.10 if you use `--config`; PyTorch is used by
`examples/gpu_agent.py` only if it is installed (otherwise that example uses the CUDA driver API through `ctypes`, or `--fake`).
Neither is bundled or required.

## Try it

```bash
python3 demo.py                       # 15-second scripted scenario, simulated 6-core / 12 GB-VRAM box
python3 -m unittest discover -s tests    # 335 tests (or: python3 -m pytest tests -q)
python3 gpu_smoke.py                  # real GPU: ledger vs nvidia-smi, over-use kill, preemption
python3 ollama_smoke.py               # real Ollama models: tokens, shared weights, preempt + unload, reconciliation
python3 spill_smoke.py                # REAL CPU spill: a model larger than the GPU (needs e.g. ollama pull qwen2.5:32b, ~20 GB)
python3 backend_smoke.py              # REAL systemd/cgroup backend: CPU pinning, RAM limit, preempt signal, cancel (needs systemd in WSL)
python3 workload_test.py             # multi-agent workload, same agents with and without lsched (~40 min; see WORKLOAD.md)
python3 long_eta_smoke.py             # how good are wait estimates for a LONG job on a GPU that slows as it heats (~5 min)
python3 speed_ab.py                   # alternating direct / streaming / lsched-managed speed test with GPU temperature log
python3 pressure_smoke.py             # REAL VRAM pressure (Q1/Q1b unmanaged baselines, Q2-Q4): two big models that can't co-reside (needs ~16 GB of pulls on a 16 GB GPU)
(both smoke tests take --dry-run to check their logic without a GPU / Ollama)
```

Real use (after `pip install .`; or replace `lschedaemon` with `python3 -m lsched`):

```bash
export LSCHED_HOME=~/.lsched
lschedaemon init                          # detects cores, RAM, NVIDIA GPUs (or: --sim cpus=6,ram=6000,vram=12000)
lschedaemon run --ollama auto --proxy-port 11435 &     # daemon + Ollama adapter + request proxy; point agents at port 11435
lschedaemon submit --name research --user me --class background \
    --ram 2000 --model llama-8b --model-vram 5000 --vram 1000 \
    --wall 3600 --max-tokens 200000 --stuck 300 -- python3 my_agent.py
lschedaemon top | queue | status N | cancel N | usage | audit | verify | report | health
```
For agents that talk to Ollama, the proxy is the usual way in (`examples/trial/README.md` has a full, tested walkthrough).

## What it does, mapped to the earlier discussion

| Capability | Where | How |
|---|---|---|
| Resource inventory | `inventory.py` | cores from affinity mask, RAM from `/proc/meminfo` minus OS reserve, GPUs via `nvidia-smi` |
| Job model with budgets | `spec.py` | cpus/RAM/VRAM, model residency, wall time, token and tool-call budgets, stuck/heartbeat timeouts, class, deps |
| Admission control | `spec.validate` | rejects jobs that can never fit before they queue |
| Ledger incl. VRAM | `ledger.py` | explicit accounting; **model weights shared** between jobs; idle models stay warm, are evicted LRU on demand or after a TTL |
| Priority + fair-share | `policy.py` | class base + bounded aging − decayed per-user usage share |
| Backfill | `policy.py` | small jobs run in gaps only if they finish before the blocked head job could start |
| Preemption | `policy.py`, `daemon.py` | interactive jobs displace the *minimal* set of lower-priority preemptible jobs; freed resources are reserved for the beneficiary |
| Cooperative checkpointing | `client.py` | `SIGUSR1` → checkpoint → exit 75 → requeue with checkpoint; `SIGKILL` after `grace_s` (or longer for an agent that reports `yield_in_s`, see below) |
| Progress tracking | `client.py`, `daemon.py` | heartbeat file; detects *stuck* (alive but no progress) and *lost* heartbeats |
| Enforcement | `daemon.py`, `runner.py` | wall, RAM (RSS from `/proc`), VRAM (reported), tokens, tool calls; core pinning |
| Accounting / right-sizing | `store.py`, `cli.py usage` | requested vs observed, with hints |
| Overhead accounting | `ledger.py` | each resident model is charged `model_overhead_mb` (CUDA context) on top of weights; measured +134/+139 MB (Ollama) and +119 MB (raw CUDA), default 150 on real GPUs |
| Ledger reconciliation | `ledger.reconcile`, `daemon._reconcile` | every few seconds the ledger is compared with the model server's `/api/ps`: vanished models dropped, hand-loaded models adopted (evictable, never TTL-expired), wrong declared sizes corrected, over-commit flagged once |
| Tamper-evident audit | `store.py` | SHA-256 hash chain; `lschedaemon verify` finds edited or deleted rows |
| Restart safety | `daemon._recover` | orphaned jobs killed and requeued |

## The agent contract (`lsched/client.py`)

```python
from lsched.client import Agent
a = Agent()
state = a.load_checkpoint() or {"step": 0}
while work_left:
    if a.preempt_requested:
        a.save_checkpoint(state); sys.exit(a.EXIT_PREEMPTED)
    ...; a.add_tokens(n); a.heartbeat(progress=0.4, vram_mb=measured)
```
It is just files plus one signal, so agents in any language can implement it.
Jobs that don't cooperate still get core pinning, RAM/wall limits and fair
scheduling; they just can't report progress/tokens and are killed rather than
checkpointed on preemption.

**v17.5: preload that stays loaded, and wasted preloads made visible.** A preloaded model is re-asserted with `keep_alive=-1` every
`preload_refresh_s` (default 60 s, 0 = off), so an agent request carrying its own `keep_alive` cannot quietly let it unload. A
preloaded model the server lost is reloaded, but only if it fits without evicting anything and no job is queued. Evicting a preloaded
model for a job or request is audited as `PRELOAD_EVICTED`. If a job already queued at start-up would evict the model, `preload`
prints and audits `PRELOAD_WARNING` (the model is still loaded). `lschedaemon report` counts both. Tested on the fake server only.

**Example workload (v17.6).** `examples/agents/` is a small chat + router + batch agent set for Ollama with a step-by-step guide, for trying lsched
without your own agents. No scheduler change.

**Starvation fix (v17.6.1).** On the example workload through the proxy, chat and router waited ~12 minutes: two batch agents on two resident models kept each other's gaps covered, and a lower-class request on an already-resident model was allowed to overtake the blocked chat request every time. A request now may not overtake a higher-class one whose room it occupies (the blocked request would have to evict its model); other warm requests still pass. Tested with two overlapping background agents and no calibrated conflict.

**Hold deadlock fix (v17.6.2).** v17.6.1's guard had a side effect found on the laptop: a batch request that had waited past `--proxy-max-wait` became top priority but was still held by `--proxy-hold`, and the guard then kept the chat request waiting behind it until the hold expired (chat waits of 55-90 s with `--proxy-hold 90`). Now a held request blocks nobody, the hold gives way once a request has waited `--proxy-max-wait`, and the guard only applies against a strictly higher class. A starved batch request now gets in after about `--proxy-max-wait` seconds, evicting the chat model once, instead of waiting for the hold.

**Operations (v17.7).** Unloads happen off the daemon lock (a slow unload no longer stalls other requests), `/api/ps` is queried off the lock and does not flood the audit log, a model being unloaded is not mistaken for a foreign one. New: audit-log archiving/pruning with a verifiable chain, schema versions, `lschedaemon pause|resume|drain|tune|health|audit-prune`, `GET /lsched/health`, `--alert-cmd`, a soak harness (`tests/soak.py`). See PRODUCTION.md, "Operating it".

**v17.7.1 (regression fix).** On the laptop v17.7 stalled the chat and router for ~600 s while two 7B agents ran back to back. The audit showed lsched admitting chat in 6 s; the stall was in Ollama, which cannot load the 14B (or the 1B) while the 7B it was asked to drop keeps getting requests (a request for a model cancels its pending unload). v17.6.2 had unloaded under the lock, which kept requests for the evicted model away until the unload was done. Now: a model evicted for a cold request is not re-admitted until that request has started answering (a 'loading barrier', at most 120 s), and the evicting request waits until `/api/ps` no longer lists the evicted model (at most 8 s). Confirmed on the laptop: three cold runs through the proxy were clean (see the proxy table in the decision guide).

**v17.9 (opt-in): `--proxy-protect-interactive`.** On the laptop, with ingest, tagger and reviewer generating on the same card, a 120-token chat answer took about 13.6 s and its first token about 5 s; alone, the same answer took about 4.7 s. The cause is two generations sharing one GPU, not a model swap (the report showed one eviction in 15 minutes). With the flag, a new background request waits while an interactive request is being answered, and is released after `--proxy-max-wait` (so a steady stream of chats cannot stop batch work). Requests already running are not touched, service-class requests (routers) are never held, and an interactive request is never held. The cost is batch throughput, roughly the share of time chat is active. Default off; `lschedaemon tune --proxy-protect-interactive on|off` switches it on a running daemon; `lschedaemon report` shows how many background requests were held and for how long. Measured on the 16 GB laptop in the desk workload below (v17.9 runs and a 2-hour soak); not measured on the 6 GB laptop.

## Which setup? A decision guide from the laptop measurements

These tables come from the 16 GB machine. On a 6 GB card the same logic held in the later runs (see `PRODUCTION.md`): pick models that the
calibration says stay loaded together (`qwen2.5:3b` + `llama3.2:1b`: yes; `qwen2.5:7b` + `llama3.2:1b`: no), and lsched then adds no measurable
wait; with a pair that conflicts it keeps working but every swap costs a load.

Quadro RTX 5000 Max-Q (16 GB), Ollama, WSL2. Chat and router agents on `qwen2.5:14b`/`llama3.2:1b`, a batch pipeline (summarizer,
reviewer) plus a tagger. Synthetic workload (a chat about every 40 s), **about 2 runs per arm, one machine**: read the numbers as
the size of the effect, not as a benchmark. `U` = unmanaged Ollama, `M` = lsched managed (v17.2 backfill, with or without v17.3
preload). "Batch done" is the later of pipeline and tagger finishing.

| Batch summarizer | Preload | Arm | Chat median / worst | Router worst | Batch done |
|---|---|---|---|---|---|
| nemo (does not fit beside the 14B) | no | U | 24-82 s / up to ~120 s | p90 62-171 s | 322-352 s |
| nemo | no | M | 12 s / <= 14.2 s | p90 0.75-1.44 s | 392-394 s |
| nemo | yes | U | 19-33 s / 76-119 s | 101-220 s | 342-352 s |
| nemo | yes | M | 13-14 s / 14.4-16.6 s | 1.7-5.6 s | 415-430 s |
| 7B (shares weights with the tagger) | no | M | 1.2-1.5 s / 9.3 s (25 s once) | 13.6 s (71 s once) | 241-272 s |
| 7B | no | U | ~285 s stall (unexplained) | n/a | 505 s |
| 7B | yes | M | 0.4-0.8 s / 4.6 s (24.8 s once) | <= 1.04 s | 202-218 s |
| 7B | yes | U | 0.4-0.8 s / 1.6-5.7 s | <= 1.04 s | 219-221 s |

(The 7B writes shorter summaries, so 7B and nemo batch times are not like-for-like: about 50 s of the gap is output length.)

**Rules of thumb these support**

1. **The batch model cannot stay resident beside the chat model (nemo case): use `M`.** Unmanaged chat waits tens of seconds to minutes
   behind loads; managed chat is held to about 12-14 s and routers to seconds, for roughly +65-80 s (~20%) of batch time. That cost is
   the point: the batch work is what yields.
2. **Everything fits at once (7B + 14B + 1B case): `M` and `U` are equivalent with preload.** No preempts, no evictions. lsched adds
   nothing measurable there but also costs nothing; keep it if the model mix may change, skip it if it will not.
3. **Preload only models that will stay resident.** The 1B router: yes (`router-0` first call ~0.5 s instead of ~15 s). The 7B chat
   model when everything fits: yes (first chat 0.4-0.8 s). The 14B when a queued batch job needs the room: wasted, it was evicted 0.02 s
   after the job was submitted. Big model first in `--preload`; `--preload-num-ctx` must equal the agents' value.
4. **Do not make item-boundary drain (`D`) the default.** It did not beat `M`: summarizer ~50 s later and worst chat +2.5 s in v17.1.
5. **Keep `learn_conflicts` off.** `EVICTION_SUSPECTED` events came from lsched's own slow unload of nemo, which would teach a false conflict.

**Not measured, so not claimed:** other GPUs than the two tested (the tables above are the 16 GB one only); a real mixed day of agents (see TRIAL.md); more than 2 runs per arm;
why unmanaged 7B chat stalled ~285 s (a keep-alive expiry is the hypothesis, unverified); run-1 outliers in the 7B runs (router 71 s,
chat 24.8 s); why `M` ran 5-9% slower with preload (GPU clock was lower, a weak inference); a pinned model whose requests carry their own
`keep_alive` can still unload (no periodic refresh built); the first chat when the 14B cannot stay resident is still cold.

### Through the proxy, models unloaded before the run (v17.7.1)

Same machine. Chat on `qwen2.5:14b`, router on `llama3.2:1b`, summarizer and tagger both on `qwen2.5:7b`, all agents pointed at the
proxy (`--proxy-class service --proxy-hold 90 --min-run-s 20 --protect-after 3`) or straight at Ollama. Each run started after
`ollama stop` on every model and an empty `ollama ps`, except where noted. About 10 minutes per run.

| Arm | Runs | Chat | Router | Batch calls (summarizer + tagger) |
|---|---|---|---|---|
| Direct to Ollama, cold | 2 | **1 call, ~601 s** (both runs) | **2 calls, ~601 s** (both runs) | 159, 156 |
| Direct to Ollama, run not confirmed cold | 1 | 11 calls, worst 0.30 s | worst 0.12 s | 134 |
| lsched v17.7.1, cold | 3 | 11 calls, median 0.29-0.30 s, worst 10-16 s | worst 1.7-10.8 s | 125-133 |

One more arm, with the summarizer on `mistral-nemo` (does not fit beside the 14B), lsched v17.7.1, cold, 1 run:

| Arm | Runs | Chat | Router | Batch |
|---|---|---|---|---|
| lsched v17.7.1, nemo summarizer | 1 | 10 calls, median 0.32 s, p90 15.1 s, **worst 24.3 s** | worst 4.9 s | summarizer 8 calls (median first token 66 s, max 127 s), tagger 120 |

The median is far better than the earlier managed nemo runs (12-14 s) because the 90 s hold keeps the 14B resident, but the worst
chat did not improve (earlier worst 14-16 s): a cold swap still costs about an 11 s wait plus a load. The summarizer pays for the
warm chat. The report's "interactive max 11.3 s" counts the wait before admission only; the client's first-token time also includes
the load. One run, 10 chat calls: a hint, not a measurement. On this card the shared-7B setup is still the recommended one.

601 s is the agents' request timeout, so the real wait may be longer. Reading it:

1. **Unmanaged Ollama stalled in both confirmed-cold runs.** Chat and router waited the whole run for their first token while the
   two 7B agents kept the card busy and Ollama would not load another model beside a busy runner. The one fine run was not
   confirmed cold. Three runs on one machine: the size of the effect, not a rate.
2. **Through lsched, chat and router were fine in 3 of 3 cold runs.** The worst chat call (10-16 s) is the single cold 14B load.
3. **The price is batch throughput:** 125-133 calls against 156-159 for the stalled direct runs, roughly 15-20% fewer, because the
   batch agents yield the card to chat and router. The warm direct run (134) shows the cost is smaller when nothing needs loading.

**What made it work (all three are needed)**

- `--proxy-hold` longer than the gap between chat messages (90 s, not the 5 s default), so a batch model is not re-admitted
  between chats and the 14B is not evicted again.
- Put the batch agents on a model that fits beside the interactive one (the 7B here; 14B + 7B + 1B is about 15.5 GB of 16 GB). With
  nemo, any nemo turn forces a swap.
- The loading barrier and wait-until-gone in v17.7.1 (built in, nothing to configure): without them a busy 7B kept Ollama from
  loading the 14B.

Wording to keep: "unmanaged Ollama stalled in both cold runs on this workload", not "always stalls". Not measured: other GPUs,
a real mixed day of agents, more than 3 runs per arm.

### The multi-agent desk workload (`examples/agents/desk.py`, v17.8-v17.9)

Same machine and models. Five agents that feed each other (ingest 7B, tagger 7B, reviewer 14B, router 1B, assistant 14B) working on
this project's own files, 900 s per run. The assistant is the interactive agent; the other four are batch or service.

| Arm | Runs | Assistant answers | Assistant first token (median / p90 / worst) | Assistant total (median) | Ingest / tagger / reviewer calls |
|---|---|---|---|---|---|
| Direct to Ollama, cold | 1 | **1** (first token after 890 s) | 890 s | 895 s | 390 / 388 / 0 (reviewer's one call never finished) |
| lsched v17.8 | 2 | 15, 15 | 5.1, 4.8 s / 9.2, 12.0 s / 16.4, 13.7 s | 18.5, 18.4 s | 149, 145 / 147, 144 / 69, 66 |
| lsched v17.9 + `--proxy-protect-interactive` | 2 (the second started cold) | 18, 18 | 4.4, 5.3 s / 6.3, 7.2 s / 15.0, 12.7 s | **10.3, 10.7 s** | 139, 133 / 138, 132 / 80, 80 |
| reviewer moved to the 7B (`desk.review7b.json`), flag on | 2 (the first cold) | 17, 18 | **0.9, 1.0 s** / 1.3, 1.5 s / 6.3, 1.6 s | 11.7, 11.1 s | 186, 195 / 185, 194 / 155, 162 |
| same, flag off | 1 | 17 | 0.9 s / 1.5 s / 16.2 s | 12.0 s | 179 / 176 / 148 |

1. **Unmanaged Ollama starved the interactive agent again.** The two 7B batch agents kept the card busy for the whole run, so the
   14B (chat and reviewer) did not load until they stopped. Same pattern as the earlier cold direct runs; it needs a busy 7B and a
   14B that is not yet loaded.
2. **Through lsched the whole pipeline ran**, with chat answered about once a minute and no errors. There were no swaps after the
   first load (one eviction per run).
3. **Chat was then slow because of the GPU being shared, not because of swaps.** A 120-token answer took about 13.6 s with the batch
   agents generating, against about 4.7 s alone (measured at the end of the direct run).
4. **`--proxy-protect-interactive` brought chat's total time from about 18.4 s to 10.3 s** with about the same total number of
   batch calls (355-365 without, 357 with; the reviewer finished more, ingest and tagger a little fewer). Each chat answer held back
   about three new batch requests (one per batch agent) for 4-9 s. The first-token median barely moved (4.4 s against 4.8-5.1 s):
   requests already running when chat arrives still finish first, and the reviewer sharing the 14B turned out to be the cause (see 5).
5. **Moving the reviewer from the 14B to the 7B** (the 7B then has three batch agents; the 14B only chat) cut chat's first-token
   median from about 5 s to 0.9 s and raised batch calls by about 50% (526 against 345-357): the reviewer no longer shares the
   chat model, and three agents on one runner cost the card less than two models taking turns. Chat's total time went up slightly
   (11.7 s against 10.3-10.7 s), probably because the chat now starts answering while the 7B requests already running are still
   finishing (the flag only holds new requests; this is an explanation, not tested). The cost is that the reviews come from the 7B;
   how good they are was not measured. In that run the flag held 47 background requests (median 4.1 s, worst 11.7 s, 233 s in
   total, about 9% of the batch agents' time), with one eviction at the start and none after.
   **With the reviewer on the 7B the flag makes little difference to chat:** first-token median 0.9-1.0 s and total 11-12 s with it
   on (2 runs) and off (1 run). The flag-on runs did slightly more batch work (526 and 551 calls against 503) at lower pipeline
   latency (end-to-end median 10.3 and 10.7 s against 14.0 s; p90 17.1 and 16.6 s against 26.2 s); the two flag-on runs differ by
   5% themselves, and the flag-off run's worst first token (16.2 s against 6.3 and 1.6 s) may have been a cold load (not checked).
   Read it as: with one chat user and this setup, switching the flag on costs nothing visible and may help the batch side a little
   (with two chat users its effect on first-token time could not be separated from overlap, see below); its large effect
   (chat total 18.4 s to 10.3 s) appeared only when a batch agent shared the chat model (item 4).

**Two-hour soak** (`desk.review7b.json`, flag on, one run, one daemon, started with the models cold): 5,845 calls, **0 errors,
nothing unfinished**. Chat answered 140 times: first token median 1.3 s, p90 1.6 s, worst 16.0 s (the first chat's cold load; the
only cold chat and the only eviction of the run), total median 11.5 s. Batch throughput matched the 15-minute runs (ingest 0.20
calls/s, reviewer 0.17 calls/s: no slowdown). The flag held 405 background requests (about 3 per chat answer, median 4.7 s, worst
14.5 s, about 10% of the batch agents' time in total). GPU memory stayed at 15,477-15,479 MiB and temperature at 76-79 C for the
whole run; the models unloaded on their TTL after it ended. Audit chain intact, no preempts or requeues. Not sampled: the daemon's
own `health` over time (the sampling loop was started in the wrong folder). A first attempt was started twice by accident and
discarded (two copies of the workload on one card: no errors either, chat first-token median 1.3 s, router worst 0.15 s).

**Two chat users at once** (`desk.2users.json`, reviewer on the 7B, started cold, 900 s each, zero errors in every run):

| | Flag off | Flag on | Flag on, second run |
|---|---|---|---|
| chat-a first token (median / p90 / worst) | 1.2 / 2.1 / 18.8 s | 3.4 / 11.7 / 13.2 s | 1.0 / 7.9 / 12.1 s |
| chat-b first token (median / p90 / worst) | 0.8 / 1.3 / 2.3 s | 1.2 / 9.2 / 13.1 s | 1.25 / 9.7 / 13.4 s |
| Chat total (median), a / b | 14.6 / 14.3 s | 11.4 / 12.2 s | 11.4 / 11.0 s |
| All batch calls | 363 | 421 | 412 |
| Pipeline end-to-end (median / p90) | 31.3 / 38.1 s | 11.8 / 23.7 s | 15.5 / 27.5 s |

The 18.8 s worst in the flag-off column is the first chat's cold load. With the flag on, lsched admitted every chat within a
second and held about 60 background requests per run (median about 10 s, worst 20 s, about 640 s in total, about 24% of the
batch agents' time; nothing near the 120 s limit); batch work was still 13-16% higher than with the flag off.

**The first-token tail is Ollama serving the 14B one request at a time, not lsched and not the flag.** `desk.py` records Ollama's
own timings; the slow first tokens are neither model loading (under 3 s, first chat only) nor prompt evaluation (about 0.4 s).
Checked against the logs (a flag-off and a flag-on run): every call that waited more than 2 s (4 of 4 and 18 of 18) started while
the other chat user's answer was still running, and its wait equalled the time that answer had left to within 0.1 s; after
waiting it generated at the uncontended speed (about 5.4 s for 120 tokens). The flag-off run shows the same on its overlapping
calls (waits of 2-7 s). How often it happens depends on how the two users' timings fall: 5 chats started during the other's
answer in one flag-off run, 20 in a flag-on run, none in another flag-off run. So these runs cannot say whether the flag changes
first-token time with several users; the totals and batch figures above are the comparison they do support. (An earlier version of
this guide blamed the flag; that was wrong.) Letting Ollama serve two chats on the 14B together (`OLLAMA_NUM_PARALLEL=2`) would
remove the wait but needs more memory (estimated 0.8 GB more KV cache for the 14B at 4096 tokens, on a card with about 0.9 GB
free) and a new calibration; untested. `ARMS=on bash examples/agents/ab_two_users.sh` re-runs only the flag-on arm.

Caveats: two runs with the flag on the 14B reviewer (and two without); with the 7B reviewer two with the flag and one without; the first flagged run's models were already loaded when it started (no eviction, no cold request); run-to-run differences of 3-4% in call counts were seen between the two unflagged runs. Not measured: more than two runs per arm, review quality
on the 7B, the flag with several chat users at once, other GPUs. The flag is off by default.

## Honest limitations

* **Where it has been verified.** The test suite (335 tests, `python3 -m unittest discover -s tests`)
  passes in a 2-core GPU-less sandbox (it takes about 18 minutes) and, per the user, on a 16-core WSL2 laptop. The sections below record the
  early hardware runs; for what is validated today see `PRODUCTION.md`.
  `gpu_smoke.py` passed on a Quadro RTX 5000 Max-Q (16 GB) under WSL2: detection,
  ledger vs real VRAM (+119 MB CUDA-context overhead per process, not accounted),
  over-use kill with memory returned in 0.2 s, and preemption under real VRAM pressure.
  `ollama_smoke.py` O0-O4 passed on the same machine with Ollama 0.40.14 on the GPU
  (llama3.2:1b, qwen2.5:1.5b): real token counts, token-budget kill, shared weights,
  preempt + checkpoint-resume + model swap via the Ollama API. The overhead accounting
  and reconciliation checks (O3 residual, O5a-c) were added afterwards and have only been
  validated against a fake Ollama so far; treat them as pending real-hardware results.
* **Large-model pressure (`pressure_smoke.py`).** Measured on the same 16 GB card with two models
  that each fit alone but not together (the pair is only ~102 MB over capacity by the ledger's
  arithmetic, so the margin is thin; one machine, one run, no repeats): preempt-and-swap gave the
  interactive job its first token in 3.9 s (0.2 s checkpoint + 3.8 s model load, warm file cache);
  with the background job non-preemptible the same job waited 28.4 s; GPU peak 9,187 MB, models
  never co-resident, no CPU spill, 29.4 tok/s managed vs 30.7 unmanaged. With the first model
  *idle*, Ollama alone swapped models without trouble (Q1), so lsched's value there is policy,
  preemption, checkpointing, queueing, budgets and audit, not preventing an OOM.
  **Q1b, Ollama alone with the first model mid-generation (measured, one run):** Ollama did not
  interrupt A, did not error and did not spill B to the CPU; it queued B behind A. B's first token
  came 19.2 s after the request (A had ~583 of 600 tokens left, so the wait is set by how much A has
  left), versus 4.1 s with lsched preemption (4.7x). The price is on the other side: lsched interrupts
  A and resumes it from a checkpoint, while Ollama lets A finish undisturbed. A second run of Q2/Q3
  reproduced the first within ~5% (4.1 vs 3.9 s, 28.6 vs 28.4 s; GPU peak 9,187 MB both times).
  Q3 (28.6 s) is not comparable with Q1b (19.2 s): its background job is longer.
  **Cost to the background job (Q2a/Q5/Q3, measured once):** alone the background job took 34.1 s;
  preempted it took 47.3 s (+13.1 s, +39%): 7.7 s while the interactive job held the GPU, 3.5 s to
  reload A and reach its first token after resume, and a 2.0 s remainder (partial prompt redone,
  scheduling gaps). The non-preemptible control (Q3) took 36.7 s, i.e. +2.6 s with nothing preempted,
  so the 2.0 s remainder is not distinguishable from that noise floor. Net trade in this setup:
  ~10.5 s of extra background time bought ~25 s less interactive waiting (4.1 s vs 29.3 s). Checkpoints
  are per prompt, so a mid-prompt preemption redoes that prompt from its start.
  **Managed vs unmanaged generation speed (resolved by `speed_ab.py`, one 27-run session):** the
  earlier gap (managed 4-15% slower in three runs) was a measurement-order artefact. With arm order
  rotated, direct non-streaming vs direct streaming vs lsched-managed were indistinguishable (paired:
  M vs U -0.5% +/- 0.8; after fitting a smooth drift curve to all 27 runs: M vs U -0.1% +/- 0.3,
  streaming vs direct -0.1% +/- 0.3), so any cost of lsched or streaming on generation speed is
  under about 1% here. **Replicated (second 27-run session):** M vs U -0.2% +/- 0.7 paired, +0.1% +/- 0.3 after drift
  fitting; pooling both sessions M vs U is -0.01% +/- 0.22 (SE), i.e. under ~0.5% either way. Both sessions ended at
  the same plateau (21.8-21.9 tok/s at 78 C, ~680 MHz, ~84 W). The real effect is the GPU itself: over ~9 minutes of back-to-back generation
  the Quadro RTX 5000 Max-Q fell from 30.0 to 21.8 tok/s (-27%, ~1.2% per run), SM clock 1092 -> 671
  MHz, 61 -> 78 C, power pinned near 85 W with throttle reason 0x4 (software power cap) throughout,
  flattening near the end. Consequence: absolute tok/s depends on how long the GPU has been busy, so
  speeds are only comparable within one rotated session, and static wall-time/ETA estimates from a
  cold benchmark will be optimistic on this laptop. Other timings reproduced well: Q2 interactive
  latency 3.9/4.1/4.1 s, Q3 28.4/28.6/29.3 s, Q1b 19.2/19.0 s (those latencies include some
  throttle-dependent generation time).
  `MODEL_PARTIAL_OFFLOAD` is audited when a loaded model runs partly on the CPU; a real spill
  (model > VRAM) is still untested.
* **VRAM is cooperative.** Under WSL2/Windows (WDDM) `nvidia-smi` reports `[N/A]`
  for per-process memory (measured), so nothing independent checks what a job
  really allocates; the daemon only kills jobs whose *self-reported* usage exceeds
  the declaration. For Ollama-served models, `/api/ps` gives per-model VRAM and the
  daemon now reconciles the ledger against it (`--ollama`), but that still tells you
  *which model* is using memory, not *which job* - a job that requests a different model
  than it declared is adopted as a "foreign" model and could be evicted while in use.
* **Token budgets are soft**: enforcement runs once per tick on heartbeat values, so a job
  overshot a 120-token limit by 24 tokens on a real GPU.
* **Model "residency" is bookkeeping, plus one adapter.** The scheduler decides when
  a model is warm/cold and tells the job (`LSCHED_MODEL_WARM`). With
  `--ollama`, ledger evictions and TTL expiries are made real by unloading the model
  through Ollama's API; there are no adapters for vLLM / llama-swap yet.
* **RAM/CPU limits are reactive** (polled every tick). The `--backend systemd`
  option wraps jobs in a cgroup scope for hard kernel limits, but it could not be
  tested in the sandbox (no systemd user bus). `backend_smoke.py` is the real-host test (CPU pinning,
  RAM limit and who enforces it, preemption signal through the scope, cancel kills the tree); written and
  first run on a real WSL2 host (systemd 'running'): B0, B3 (preempt signal through the scope) and B4 (cancel kills
  the tree) passed; **B1 and B2 FAILED**: a job given `AllowedCPUs` for 2 CPUs saw all 16, and a job that touched 900 MB
  under `MemoryMax=300M` finished, i.e. the cgroup limits were not enforced although `systemd-run` accepted them. Likely
  causes (not yet confirmed; the updated test prints the in-job `memory.max`, `memory.swap.max` and
  `cpuset.cpus.effective` to tell): the cpuset controller is not delegated to the user manager by default, and with swap
  a `MemoryMax` job is throttled/swapped rather than killed. Changes made in response: the systemd scope now also sets
  `MemorySwapMax=0`, and CPU pinning with `sched_setaffinity` is applied for the systemd backend too (it was only
  applied for the process backend; the test's simulated inventory also skipped it, so the test now uses the real
  inventory). **Re-test on the same host: all five pass.** The in-job probe confirms the diagnosis: `memory.max` =
  314572800 and `memory.swap.max` = 0 were applied, and the 300 MB job was killed by the kernel (exit -9, not by lsched's
  monitor) at ~250 MB touched, so the earlier B2 failure was swap absorbing the limit. `cpuset.cpus.effective` does not
  exist in the job's cgroup, so the cpuset controller is NOT delegated to the user manager here: B1 passes only through
  the `sched_setaffinity` fallback, and `AllowedCPUs` is a silent no-op on this host (enabling it needs
  `Delegate=cpuset` on `user@.service`, not done or tested). Affinity pinning is per process tree and a job can undo
  it for itself, unlike a cpuset. One host, one run.
* **Egress / permissions are recorded and exported (`LSCHED_EGRESS`) but not
  enforced.** That belongs to the sandbox layer (e.g. NemoClaw/OpenShell), which
  this PoC doesn't integrate with.
* **CPU spill (model larger than VRAM) - measured once with `spill_smoke.py` (qwen2.5:32b, 18.9 GB file, 16 GB card).**
  Ollama put 70% on the GPU (14,094 of 20,229 MB; 6,135 MB on the CPU). Generation ran at 3.2 tok/s vs 28.9 for the fully
  resident 14B (9x; roughly half of that gap is just the 32B being ~2x the bytes per token, so the spill itself costs
  about 4x - an estimate, not measured). `MODEL_PARTIAL_OFFLOAD` was audited on real hardware, and with the GPU part
  declared (14,094 MB, taken from a calibration load) the ledger matched nvidia-smi mid-run to 3 MB (14,244 vs 14,241,
  the 150 MB per-model overhead holds for spilled models too); no reconciliation events. nvidia-smi showed +145 MB over
  /api/ps for the load. Cold load of the 32B took 8.7 s with a warm file cache but 28 s (job's first token) and 23 s
  (reload after preemption) after another model had been loaded in between, likely because page cache was evicted
  (inferred, not checked). Preempting the spilled job with an interactive job on the 14B: 14.7 s to first token (1.3 s
  checkpoint + 13.4 s loading the 14B, vs ~4 s for the earlier 7B/14B pair; its weights were not in the page cache), the
  spilled job finished in 111 s vs 91 s alone (+22%), S and R never co-resident, R 100% on GPU. The interactive wait
  without preemption was NOT measured here (the spilled job had ~50-60 s left, so roughly 4x, an estimate).
  CPU-resident weights are file-backed pages: MemAvailable dropped only ~0.7 GB while 6.1 GB sat on the CPU, so
  MemAvailable and the agent's RSS both under-report them. Those results were obtained by declaring the model at its
  GPU part and adding the CPU part to `ram_mb` by hand, which needed a calibration load first.
  **`allow_spill` (new, `--allow-spill`, `JobSpec.allow_spill`).** With it, `model_vram_mb` is the model's TOTAL size:
  admission accepts it if at least half can sit on the largest GPU and the rest fits in RAM; the ledger puts what fits
  on the GPU (minus the 150 MB overhead and the job's own `vram_mb`) and charges the remainder to RAM once per resident
  model (shared across jobs, freed when the model is evicted, expires or vanishes); a spill that would leave under 50%
  on the GPU, or whose RAM part does not fit, waits instead of starting. After the model loads, reconcile corrects the
  split to Ollama's real `size_vram`. Covered by 10 new tests (mutation-checked: dropping the RAM charge fails 4);
  `spill_smoke.py` phase S6 submits blind and checks the ledger against Ollama and nvidia-smi. Real run (qwen2.5:32b,
  16 GB card): declared 20229 MB, the ledger's initial guess was GPU 16234 / CPU 3995 MB (off by ~2.1 GB), one LEDGER_RESIZE
  corrected it to Ollama's 14094 / 6135 MB, RAM charged 6735 MB (600 + 6135), ledger GPU use 14244 MB vs nvidia-smi 14241 MB.
  One run, one model.
  **Reconcile window (new).** Until reconcile reports the real split, the ledger's GPU figure is a plan, and the
  RAM it holds for the spilled part is the WORST split the 50% floor allows (so a job that fits only if the
  split is better than feared waits; one that would overcommit RAM never gets in). The model record is marked
  `pending` until reconcile sees it; a RAM overcommit is audited as `LEDGER_RAM_OVERCOMMIT`. Admission checks the
  same worst case. Note: this corrects what I said earlier: the risk in the window is RAM under-charge, not VRAM
  (the planned GPU part is the most that fits, so VRAM is over- not under-reserved). Covered by unit tests and a
  fake-server test. **Real run (qwen2.5:32b, 16 GB card, one run):** S6 held 10,714 MB of RAM in the window against a
  real need of 6,735 MB, then reconcile corrected it to Ollama's 14,094 / 6,135 split (GPU use 14,244 MB vs nvidia-smi
  14,241 MB). S7: a 14,430 MB job (fits the real split, not the worst case) waited then ran; a 15,030 MB job (300 MB more
  than exists) stayed queued; by the ledger's planned split it would have been admitted. **S8, the control S5 lacked:**
  with a non-preemptible spilled job the interactive job waited 46.7 s (first token 59.8 s after submit, the last ~13 s
  being the load of the 14B); the queue note at arrival said `est. start in ~47s (#1 is 25% done)`, i.e. the estimate was
  right to within a second on this run. With preemption (S5, same run) first token came after 14.6 s, about 4x sooner,
  and cost the spilled job +33 s (120 s vs 88 s alone, +37%; reloading the 32B after resume took 21.4 s). In the earlier
  run that cost was +22%, so expect +20-40%. The 50% floor is a guess, not a measurement. Until reconcile runs
  (one reconcile interval) the ledger's GPU figure is the planned split, not Ollama's. One run, one machine, one model.
* **Item-boundary yield and yield hint (new; motivated by the workload test below).** An agent that makes many
  short requests need not be aborted mid-request. On `SIGUSR1` it may *drain*: finish the current item,
  checkpoint after it, exit 75, so nothing is redone. While it works it reports `yield_in_s` (estimated seconds
  to its next safe stopping point) in its heartbeat; when preempting, the daemon allows
  `max(grace_s, min(yield_in_s + drain_margin_s, drain_max_s))` (defaults 2 s margin, 30 s cap) instead of the fixed
  `grace_s`, ignores a hint older than `hint_stale_s` (5 s), audits the hint and the grace actually allowed in
  `PREEMPT`, and tells the waiting job `(#1 expected to yield in ~3s, hard stop in 5s)`. Agents that report no
  hint get exactly the old behaviour, and `use_yield_hint=False` turns it off. `LSCHED_GRACE_S` and
  `LSCHED_DRAIN_MAX_S` are exported so an agent can decide between draining and aborting (the workload agent
  aborts when the item cannot finish in time or has not produced a token yet). 7 new tests (mutation-checked:
  without the extension the draining agent is killed mid-step). **Not measured on real hardware yet**: whether it
  recovers the batch time that preemption cost in the workload test; `workload_test.py --arms U,M,D` does that.
  Not done: the hint is not used to choose between victims or to decide not to preempt at all.
* **Wait estimates (progress-based).** The queue note reads e.g.
  `waiting for resources; est. start in ~35s (#1 is 50% done); at most 570s`; until a running job has
  gained >=10% progress over >=3 s it says `up to 600s (wall limit; ...)`. The estimate uses the
  recent rate over the progress updates of the last 20 s (so the one-time model load is not counted
  as slowness), counts down from the last update, is inflated 5% (`--eta-safety`), and never exceeds the wall limit;
  a job that is overdue relative to its own pace gets a growing estimate. With only ONE progress
  update so far the rate can only be the whole-attempt average, which includes the model load: the
  note then says `(#1 is 33% done, rough)`.
  **Blind period (new).** For a long job the 10% threshold can mean minutes with only the wall limit.
  After 30 s of running, with >= 2 updates and >= 2% progress, the note now gives an `early - wide margin`
  estimate using a 1.25 margin instead of 1.05 (`eta_early_after_s`, `eta_early_min_progress`,
  `eta_early_safety`). The 1.25 is a guess informed by the measured ~15% optimism in the first ~30% of a
  cool-start job, not a fitted value, and it has NOT been measured on a real long job. It never drives
  backfill (tested).
  **Real-hardware history:** run 1 (whole-attempt average) predicted ~4 s when 0.2-0.6 s remained; run 2
  (recent-rate fix) still predicted ~11 s when 1.4-2.7 s remained at the first update (33%, x4-7 too
  high, because `ollama_agent` reported progress only once per prompt and a 14B cold load sits inside
  the first prompt) while the 67% updates were fine (~2 s vs 1.3 s). Both reproduced in simulation.
  The fix is in the agent contract: report progress often. `ollama_agent` now reports progress inside
  a prompt every 4 streamed tokens; with the fake server and a 4 s cold load the same scenario that
  predicted 18 s for a true 3 s now stays within max(1.5 s, 50%) at every sample (tested; the test
  fails if the agent goes back to per-prompt progress). **Re-measured on real hardware (run 3):** 22 samples,
  none flagged rough, 3-prompt jobs with ~3.5 s left at the first estimate; at every progress level the
  estimate tracked the actual wait (e.g. 10-19%: ~4 s vs 3.5 s; 50-59%: ~2 s vs 2.1->1.8 s); worst case with >= 1 s
  left x1.4 over / x0.78 under (was x7.0 over). One run, seconds-long horizon: it validates the load-bias fix,
  not long jobs, throttling drift or resume-after-preemption.
  Simulated gradual slowdown (each step 2% slower, ~2.2x by the end): averaging over everything seen gives
  ~0.79x of the true remaining time (optimistic), a short 0.8 s window ~0.99x but noisier (0.73-1.46x); the
  default window is 20 s. `long_eta_smoke.py` measures this on real hardware with a long job (pending your run).
  **Long job on real hardware (`long_eta_smoke.py`, one 245 s run, qwen2.5:14b, started cool at 48 C):** speed fell
  29.6 -> 23.4 tok/s (-21%), SM clock 1272 -> 746 MHz. First estimate appeared after 23 s (9% of the job; until
  then only the wall limit is shown, because 10% progress is required). 1,423 samples, none rough, the "at most"
  bound never wrong, 100% of samples within x0.7..1.4 of the truth. But the estimator was **pessimistic by ~17%**
  (median pred/actual x1.17; per 10% bucket x0.94, 1.01, 1.08, 1.14, 1.18, 1.19, 1.18, 1.17, 1.16) and, with that
  margin, no better than the naive whole-attempt average (x0.94 median, 0.87..0.99, optimistic early), just wrong in
  the other direction. Dividing out the 15% margin gives ~x0.82, 0.88, 0.94, 0.99, 1.03, 1.03, 1.03, 1.02, 1.01: within
  ~3% from 40% progress on, up to ~18% optimistic during the first 30% while the cold card slows fastest. So the
  20 s recent-rate window tracks a real thermal slowdown, and the margin I guessed is what makes it pessimistic.
  **Replicated (second run, also a cool start at 46 C):** per-bucket x0.93, 0.99, 1.05, 1.11, 1.15, 1.19, 1.18, 1.16, 1.16
  (within 0.03 of run 1 everywhere), speed -23%, 1,418 samples, bound never wrong. Without the margin: x0.81..1.03,
  median ~1.01 from 25% on. Neither run was a warm start.
  **Warm start (run 3, 67 C at start, speed nearly flat, -4%):** per-bucket x1.12, 1.19, 1.20, 1.19, 1.17, 1.16, 1.16,
  1.15, 1.15 (naive average x1.02-1.04). Rescaling all three runs to other margins (bucket medians, from the printed
  tables): margin 1.00 -> cool x0.81-1.03, warm x0.97-1.04; 1.05 -> cool x0.85-1.09, warm x1.02-1.10; 1.10 -> cool
  x0.89-1.14, warm x1.07-1.15; 1.15 (old default) -> cool x0.93-1.19, warm x1.12-1.20. **Default lowered to 1.05**:
  1.0 and 1.05 tie on worst case from 30% progress on (about x1.10 either way); 1.05 was chosen because an
  optimistic wait estimate is worse than a slightly long one. Early in a cool-start job (first ~30%) it is still up
  to ~15% optimistic. Evidence: three runs, one machine, one model; the rescaling is arithmetic on bucket medians. `--eta-safety` (and `--eta-min-progress`, `--eta-window`) are
  now `lschedaemon run` / `long_eta_smoke.py` settings, and the script prints a what-if table of other margins computed
  from the same samples. Also: a 10% progress threshold means a long job shows only the wall limit for its first 10%
  (an hour of a 10 h job); a time-based trigger may be better.
  Still: gradual slowdown (thermal throttling, -27% over 9 min measured) is under-estimated by whole-run averages;
  backfill still uses the wall-limit time (only limits are a guarantee, estimates are not); jobs that
  report no progress keep the wall-limit estimate; only the head waiting job gets an ETA.
* Single machine, single user-trust domain. No authentication on the CLI, the database or the request proxy; the proxy binds 127.0.0.1
  by default, so do not expose it.
* Fair-share cost weights and aging constants are guesses, not tuned.

## Next steps

NVML-based per-process VRAM enforcement; cgroup v2 backend beyond the single-host `backend_smoke.py` run recorded above (CPU
pinning there works only through the `sched_setaffinity` fallback); a model-server adapter (llama-swap/vLLM) so "warm" means actually loaded;
policy-to-sandbox hand-off for egress/filesystem grants; a small web dashboard
over `state.json` and the audit log.

## Layout

```
lsched/spec.py       job spec, states, admission validation
lsched/inventory.py  hardware detection / simulation
lsched/ledger.py     CPU/RAM/VRAM ledger, shared model residency
lsched/policy.py     priority, fair-share, backfill, preemption (pure function)
lsched/store.py      SQLite jobs, decayed usage, hash-chained audit log
lsched/runner.py     process launch, pinning, /proc measurement
lsched/daemon.py     tick loop: monitor → enforce → reap → schedule → launch
lsched/client.py     worker-side heartbeat / checkpoint / preemption helper
lsched/cli.py        command line (`lschedaemon`; `python3 -m lsched` is the same program)
lsched/proxy.py      Ollama-compatible request proxy: classes, queueing, hold-down, drain
lsched/calibration.py  measures model sizes and which pairs the server will not keep together
lsched/report.py     `lschedaemon report`: summarises the audit log for a trial
lsched/adapters/     model-server adapter (Ollama)
examples/sim_agent.py  fake agent used by tests and demo
examples/trial/      real-agents trial kit: workday agents, failure drill, client checks (README there)
deploy/              systemd user unit and example config
tests/               unit + integration tests
demo.py              scripted end-to-end scenario
```

## Eviction policy (cost-aware)

When a placement needs VRAM, the ledger no longer evicts idle models in plain LRU order.
It picks the cheapest set of idle models (size incl. per-model overhead) that covers the
deficit; ties go to fewer models, then the stalest. At most 12 idle models are searched
exhaustively, beyond that it falls back to greedy LRU. In-use models are never evicted.
Effect: a small always-on model (e.g. a 1B router) is no longer unloaded together with a
large one when the large one alone frees enough. This removes avoidable reloads; it does
not reduce the per-swap cost (loading the big model), which is the floor on contended latency.

## Model-aware ordering (affinity)

Among pending jobs, one whose model is already loaded goes first: it starts with no load and
evicts nothing. `Config.affinity_bonus` (default 30 priority points, 0 = off) is added to the job's
*ordering* priority only. It is never used for the preemption decision, it is smaller than the aging
cap and the class gap (so it cannot lift a background job over a service job), and a job that has
waited `affinity_max_wait_s` (150 s) gets the same bonus, so a job on a cold model is not starved
(plain aging also catches up in 150 s). `Plan.boosted` lists the jobs ordered ahead of their plain
priority. Jobs without a model are unaffected.

It only matters when two or more *independent* jobs with different models compete for one slot. In
the default workload the reviewer depends on the summarizer, so there is nothing to choose between;
use `python3 workload_test.py --independent --arms N,M --reps 2` (N = affinity off, M = on) to
measure it: the reviewer (14B) then reviews canned summaries while the summarizer (nemo) runs, and
after a chat question has loaded the 14B the scheduler runs the reviewer on it instead of reloading nemo.
Tests: `AffinityTests` (9, unit) and `AffinityEndToEndTests` (2, real daemon: with affinity the warm
model is loaded once, without it twice). Real-hardware effect: not yet measured.

## Workload options: CPU-only router and an oversubscribed scenario

`workload_test.py --router-cpu` runs the 1B router with `num_gpu 0` (no VRAM; declared to lsched as RAM only; the
adapter's `loaded_mb` skips CPU-only models so the ledger never charges them overhead). `--heavy` adds an
independent background tagger on a third model (`--extra-model`, default qwen2.5:7b) so demand exceeds the card.
Tests: `tests/test_workload_options.py` (8: fake server CPU-only semantics, adapter, tagger role, `--cpu`,
driver end to end). Real-hardware results: not yet measured. Measured sizes that motivated them: at num_ctx 2048
llama3.2:1b 1382, nemo 6823, qwen2.5:14b 8655 MB (4096: 1448 / 7145 / 9041).

## VRAM reserve (the card is smaller than its label)

Measured on the 16 GB laptop (nothing else on the GPU: 16,147 MiB free): Ollama will **not** keep mistral-nemo and
qwen2.5:14b resident together, at num_ctx 2048 or 1024, although their sizes plus overhead (~15.8 GB) fit. It evicts
one to load the other, so every chat question reloaded the 14B. A ledger that trusts the nominal size plans both
at once and does nothing, which is what the CPU-router test showed (16 loads, no preemptions).
`Config.vram_reserve_mb` (default 0) is VRAM per GPU that the ledger never plans on; the snapshot reports it.
`workload_test.py --vram-reserve-mb auto` (default) loads every pair of the models that run together, sees which
pairs Ollama really keeps resident, and gives lsched the smallest reserve that makes it refuse those pairs too
(a number sets it by hand, 0 turns it off). The reserve is a blunt instrument: one number for all pairs.
Tests: `VramReserveTests` (5), `VramReserveEndToEndTests` (2), `CoResidencyProbeTests` (4). Real-hardware effect: not yet measured.

## Pausing co-resident jobs while an interactive one runs (compute-aware)

Memory is not the only thing an interactive job needs. In the heavy workload (the 7B tagger resident next to the 14B chat
model) the audit shows lsched starting every chat job within 0.2-1.2 s and the summarizer leaving within 1 s, yet the
questions that arrived while the tagger ran took 15-24 s to their first token, and 4 s once it had finished. Both models
fit in VRAM; what the ledger cannot see is that a decoding job on the same GPU slows the other one's load and first token.
(This is the explanation that fits the numbers; the pause arm below is the test of it.)

`Config.pause_coresident` (default off; `lschedaemon run --pause-coresident`): while an interactive job that uses a model runs on a
GPU, every lower-class, preemptible job with a model on that same GPU is frozen with SIGSTOP and thawed with SIGCONT when the
interactive job is gone. Its VRAM stays allocated, so nothing reloads and nothing is redone; no cooperation from the agent is
needed. Rules: only jobs at least `preempt_margin` below the interactive job (a service router is never frozen), only jobs with a
model (a CPU-only job does not use the GPU), and never longer than `pause_max_s` (120 s) in one stretch (then it is thawed and
not frozen again until that interactive stretch ends). Frozen time is not held against the job: the wall limit, `stuck_after_s`
and `hb_timeout_s` clocks skip it. A frozen job that must be preempted for memory is thawed first, because a stopped process
cannot take SIGUSR1. Audit events: `PAUSE`, `RESUME` (with `paused_s` and the reason).

Limits: a request already in flight at the model server finishes (fine for the tagger's ~1-2 s items; a long generation would
keep the GPU busy until it ends), and a frozen job's own progress stops, so the background job finishes later by about the length
of the chat questions. Whether the chat latency gain is worth that is what the arm measures:

    python3 workload_test.py --heavy --arms U,M,P --reps 2 --out workload_results_pause

The report adds "chat TTFT, questions in first N s (tagger ran)": the questions that arrived before the earliest tagger finish in
any run, the same window for every arm. Tests: `PauseCoresidentTests` (6, real daemon and processes: frozen and thawed, off by
default, class/model/GPU rules, no kill for frozen time, preempting a frozen job, the cap) and 3 driver tests.

Measured (heavy workload, 2 reps per arm): freezing worked as designed (nothing killed; each PAUSE sits in the tick the chat job starts,
each RESUME when it ends) but gained less than hoped. Chat first-token time for questions that arrived while the tagger ran: M 22.8 s,
P 16.2 s (medians of 2 reps; reps overlap: P 19.3 / 13.1, M 25.4 / 20.2). It cost batch time: tagger finished at 213 s against 128 s under M,
pipeline 393 s against 358 s. Even with the tagger frozen, chat questions took 13-19 s to first token against 4.7-4.9 s once the tagger had
finished, so the tagger's decoding is not the main cause; its model being resident next to the 14B seems to matter. Hand test on the laptop:
14B cold load alone 7.7 s; with an idle 7B resident 12.6 s (Ollama evicted the 7B itself); 7B stopped first, then the 14B loaded 16.0 s.
Unloading the neighbour ahead of time therefore does not help, and no unload arm was built. Keep `pause_coresident` opt-in: it trades
about 10% batch time for a modest, not clearly significant latency gain.

Probe order blind spot, found and fixed (v15): `probe_reserve` used to load each pair once, first model first, so the 14B + 7B pair
passed (14B first) although a resident 7B is evicted when the 14B is loaded after it, the order the real workload produces. The probe
now loads every pair in both orders by default (it takes about twice as long at start-up; `--probe-one-order` restores the old probe).
Measured on the laptop (heavy workload, 2 reps per arm, old arm "R" = M with the both-order reserve): chat first-token time for the
three questions in the tagger window 10.3 / 9.3 s against 27.0 / 17.1 s for M with the old reserve and 43.6 / 22.4 s unmanaged; worst
chat question 13.2 / 13.9 s against 29.0 / 36.6 s (M) and 55.1 / 26.2 s (U); router p90 0.9 / 0.7 s against 17.2 / 34.0 s (M).
Costs: the tagger is preempted 6-7 times and finishes at about 373 s instead of about 120 s; the whole workload ends about 20 s (6%)
later than M or U on average; the median over all 8 chat questions is worse than M's (9-10 s against 6.8 s) because M often finds the 14B
ready. Summarizer and pipeline finish times were not worse (spread between repetitions is as large as the difference). Two reps, one
machine, synthetic workload. Tests: 2 probe tests, 2 driver tests.


## Running it for real agents (v16)

Calibration (`lschedaemon calibrate`), per-pair model conflicts, run-time learning, a request-level Ollama-compatible proxy so
unmodified agents are scheduled, anti-thrash limits, a config file and a single-instance lock were added in v16. See
**PRODUCTION.md** for what each piece does, what is validated on real hardware and what is not, the checks to run first, and what is
not done.

**v16.1 measurements and what v17 changes.** Heavy workload on the laptop, 4 runs each: unmanaged `U` had chat first token 24-82 s
(worst 65-184 s) and router p90 62-171 s; managed `M` had chat 12-13 s (worst <= 15.7 s) and router p90 <= 1.8 s in all 8 runs, at
the cost of a later whole workload (382-407 s against 322-352 s), because the background tagger finishes last. Item-boundary yield
(`D`) did not change chat or router latency and finished the whole workload 10-35 s earlier in 2 runs (368 and 391 s against 401
and 404 s for `M`; small sample, `D` falls back to aborting when an item cannot finish in time). The audits (`audit.json`) show the
tagger idle for about 92 s behind the 14B reviewer although everything fits in VRAM: the 14B + 7B conflict was refused in both
orders. v17 refuses only the order the probe found to break the pair. This is untested on the laptop.

**v17 on the laptop (first run) and the v17.1 fix.** The first v17 runs (M, D, M, D) looked better on paper (whole workload
finished at 305-324 s) but the tagger FAILED in all four: it was marked failed by `max_requeues` after 21 attempts, having produced
543-955 of its ~2200 tokens, so those makespans are not comparable. The audit shows why: when chat-1 arrived, the summarizer needed
11.6 s to leave while the tagger left in 0.16 s; the freed room let the tagger (its 7B still loaded) restart at once, it was
preempted again for the same chat, and this repeated 20 times in 8 s. The same cycle can happen in any version when one victim
exits much faster than another. v17.1 holds a preempted job back until the job it was preempted for has started (at most
`fence_max_s`, default 60 s; 0 = off). In those runs chat-1 was also the slowest question every time (19-21 s against about 13 s).

**v17.2: backfill on resources, not only wall limits.** After v17.1 the whole workload was still about 400 s, and the audit
showed the tagger restarting only when each chat ended. The likely cause (read from the code, not proven on hardware): a job could
backfill only if its `max_wall_s` fit before the blocked head job's earliest start, and a background job has the default
3600 s. v17.2 adds EASY's second rule (`Config.backfill_extra`, default on): a job whose wall limit is too long may still
backfill if, with it in place, the head job's earliest start does not move. No runtime estimate is used, since a job that has
not run has none. Expect the tagger to share the GPU with the chat's 14B (chat may slow a little; arm P is the fallback).

**v17.3: start-up preload.** With a 7B summarizer sharing the model with the tagger (`--batch-model qwen2.5:7b`, 4 runs) the batch
finished in 241-272 s (393 s with mistral-nemo, though about 50 s of that gap is the 7B writing shorter summaries) and warm chats
answered in 0.3-1.5 s. What remained was the cold start: first chat 9.3 s (25.5 s in one run) and the first router call 13.6-15 s,
every run. `lschedaemon run --ollama --preload qwen2.5:14b llama3.2:1b` (MB from the calibration, or `MODEL=MB`) loads them at start-up,
in that order, recorded in the ledger as idle pinned residents: no idle TTL, evicted last, never reserved against a job that needs
the room, and skipped (audited `PRELOAD_SKIPPED`) if they would evict something or break a measured conflict, so list the big model
first. `workload_test.py --preload` warms the chat and router models before the clock starts in every arm (U with plain loads).
`--preload-num-ctx` must equal what the agents use or the server reloads the model. **Not yet measured on the laptop.**

## License

Copyright 2026 Michael A Hultquist. Licensed under the Apache License, Version 2.0; see `LICENSE` and `NOTICE`.
Unless you state otherwise, a contribution you submit for inclusion is under the same license.

## How this was made

This project was developed with substantial AI coding assistance (Anthropic's Claude, used through Claude Code): much of the code,
tests and documentation was written by the assistant under the author's direction. The author, Michael A Hultquist, set the goals, ran
every hardware test and trial on his own machines (a WSL2 laptop with a 16 GB NVIDIA GPU and a second laptop with a 6 GB NVIDIA GPU,
both with Ollama), and decided what to keep.

What that does and does not give you: the code is exercised by an automated test suite against a fake Ollama server and by the
hardware runs described in `PRODUCTION.md`, but it has **not had an independent human code review**, and it has been validated on two
machines only. Treat it as a proof of concept and read `PRODUCTION.md` ("Validated" and "Not validated") before relying on it.

## Not affiliated

Not affiliated with or endorsed by Slurm / SchedMD, Ollama, Anthropic, or any model provider. Those names are used only to say what
this software works with or is modelled on.
