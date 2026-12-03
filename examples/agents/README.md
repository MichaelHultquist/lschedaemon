# Example agent workload for Ollama

A small, self-contained workload for trying lsched on your own machine without writing an agent framework. Three kinds of
agent, standard library Python only (works on Python 3.10), talking to Ollama through the lsched proxy:

| Agent | Plays the part of | lsched class | Model (default) | Pattern |
|---|---|---|---|---|
| `chat` | a person using a chat UI | `interactive` | `qwen2.5:14b` | a question every ~40 s, waits for the answer |
| `router` | software that labels messages | `service` | `llama3.2:1b` | tiny call every ~20 s, must be quick |
| `summarizer`, `tagger` | batch workers | `background` | `mistral-nemo`, `qwen2.5:7b` | long generations back to back |

The point is to see whether the person (chat) and the software (router) stay responsive while the batch workers hog the GPU,
with lsched and without it. Edit `agents.example.json` to match your own models and rhythm.

## 1. Get the models

    ollama pull qwen2.5:14b
    ollama pull mistral-nemo
    ollama pull llama3.2:1b
    ollama pull qwen2.5:7b

Smaller card? Swap in models that fit; the idea needs a chat model and a batch model that do not both fit in VRAM at once.

## 2. Start lsched in front of Ollama (once)

From the `lsched-poc` folder, in a terminal that stays open:

    python3 -m lsched --home ~/.lsched init
    python3 -m lsched --home ~/.lsched calibrate --models qwen2.5:14b,mistral-nemo,llama3.2:1b,qwen2.5:7b --num-ctx 4096
    python3 -m lsched --home ~/.lsched run --ollama --proxy-port 11435 --proxy-class service --proxy-hold 90 \
        --min-run-s 20 --protect-after 3

* `--proxy-hold` must be LONGER than the gap between chat requests (40 s here). A model a higher class used less than
  that long ago is not evicted for a lower class, so the chat model stays loaded between questions. With a short hold
  (5 s) the batch agent evicts the 14B after every answer and each chat question pays a 14 s reload plus queueing.
  A held batch request still gets in after `--proxy-max-wait` (120 s).
* `calibrate` takes 10-20 minutes and uses the GPU; run it once per set of models.
* Agents now use `http://127.0.0.1:11435` instead of Ollama's `http://127.0.0.1:11434`. Nothing else changes for them.
* `--num-ctx 4096` is what the example agents send. **If your agents use another context size, calibrate with that value**,
  or Ollama reloads the model on every mismatch.
* On Python 3.11+ you can keep these options in a file instead: `python3 -m lsched --home ~/.lsched run --config deploy/lsched.toml`.
  (On Python 3.10 the `--config` option is unavailable; use the flags above.)
* Optional start-up preload of the small model: add `--preload llama3.2:1b`. Do not preload a model that a queued batch
  job will evict (see README, "Which setup?").

## 3. Run the workload through lsched

In a second terminal, from `examples/agents`:

    python3 run_agents.py agents.example.json --out runs/lsched

It runs for `duration_s` (600 s by default), then prints one table: per agent the number of calls, errors, time to first
token (median, p90, max) and total time. Chat and router TTFT are the numbers that matter; for the batch agents look at
how many calls finished.

## 4. Run the same workload without lsched, for comparison

Unload everything first, then point the agents straight at Ollama:

    ollama stop qwen2.5:14b; ollama stop mistral-nemo; ollama stop llama3.2:1b; ollama stop qwen2.5:7b
    python3 run_agents.py agents.example.json --base-url http://127.0.0.1:11434 --out runs/direct

Same GPU, same agents, same length. Wait a few minutes between runs (the card warms up and slows down, so alternate
the order if you repeat them). The lschedaemon run should show lower chat and router wait times and slower batch progress.

## 5. After the lschedaemon run

    python3 -m lsched --home ~/.lsched report
    python3 -m lsched --home ~/.lsched verify

`report` lists evictions, preemptions, wasted preloads and the slowest requests the proxy saw. Send `runs/*/summary.json`
and the report if you want help reading them.

## Using your own agents instead

The proxy speaks Ollama's API, so a real agent needs one change: its base URL.

* **Base URL:** `http://127.0.0.1:11435` (Open WebUI: `OLLAMA_BASE_URL`; OpenAI-compatible clients: `http://127.0.0.1:11435/v1`).
* **Class**, either of:
  * a header `X-Lsched-Class: interactive | service | background` on every request (best, explicit):

        ollama.Client(host="http://127.0.0.1:11435", headers={"X-Lsched-Class": "background"})          # ollama-python
        OpenAI(base_url="http://127.0.0.1:11435/v1", api_key="x", default_headers={"X-Lsched-Class": "service"})
        ChatOllama(model="...", base_url="http://127.0.0.1:11435", client_kwargs={"headers": {"X-Lsched-Class": "background"}})

  * or no code change: map the client name (a substring of its `User-Agent`) in the `[classes]` table of the config file
    (Python 3.11+). Unlabelled requests get `--proxy-class` (here `service`).
* Use the same `num_ctx` everywhere, and do not set a very short `keep_alive`.

## A multi-agent workflow with real work: `desk.py`

`run_agents.py` runs independent loops with canned prompts. `desk.py` is closer to a real multi-agent system: five agents that
depend on each other, doing real work on a folder of files (default: this project; `--corpus ~/notes` for your own).

    ingest (7b, background) -> router (1b, service) -> tagger (7b, background)
                                                    -> reviewer (14b, background, Python chunks only)
    assistant (14b, interactive): a person asking about the files every ~40 s, answered from the notes made so far;
                                  every message goes through the router first

What it exercises that the simple workload does not: the router is hit in bursts that follow batch throughput; the batch work
has backpressure (ingest pauses when 6 items are queued); the reviewer shares the 14B with chat; and chat prompts grow as notes
accumulate. The summary adds a `pipeline` block (chunks ingested and tagged, Python chunks reviewed, questions answered,
end-to-end latency per item) so you can see what the batch side got done, not just how long chat waited.

All four models are the ones you already calibrated with (num_ctx 4096), so there is nothing new to calibrate. Start lsched as in
step 2, then, in a new `--out` folder each time:

    python3 desk.py desk.json --out runs/desk-lsched                                    # through lsched
    ollama stop qwen2.5:14b; ollama stop mistral-nemo; ollama stop llama3.2:1b; ollama stop qwen2.5:7b   # then check: ollama ps
    python3 desk.py desk.json --base-url http://127.0.0.1:11434 --out runs/desk-direct  # plain Ollama

`desk.review7b.json` moves the reviewer from the 14B to the 7B: use it to see whether chat's first token improves when nothing else
shares the chat model.

`desk.json` fits on a 16 GB card (14B + 7B + 1B, about 15.5 GB). `desk.nemo.json` puts ingest on `mistral-nemo`, which cannot sit
beside the 14B, so it forces swaps: use it to see how managed mode behaves when it has to. To try the interactive protection, add `--proxy-protect-interactive` to the daemon command in step 2 (or switch it on a running
daemon with `python3 -m lsched --home ~/.lsched tune --proxy-protect-interactive on`) and run `desk.py` again into a new `--out`
folder. Compare chat first-token and total time, and how many ingest/tagger/reviewer calls finish.

Default length is 900 s
(`--duration 600` to match the other runs). Calls still waiting at the end appear as errors "unfinished after N s": a stall
shows up in the table instead of disappearing. Unload the models before each run and use a new folder, as with the other test.

## A long soak (unattended)

Start the daemon as in step 2, then, **from the `lsched-poc` folder** (`python3 -m lsched` only works there), once:

    python3 -m lsched --home ~/.lsched tune --proxy-protect-interactive on
    mkdir -p examples/agents/runs
    nohup python3 examples/agents/desk.py examples/agents/desk.review7b.json --duration 7200 --out examples/agents/runs/soak > examples/agents/runs/soak.log 2>&1 &
    nohup bash -c 'while true; do date +%T; python3 -m lsched --home ~/.lsched health; nvidia-smi --query-gpu=memory.used,temperature.gpu --format=csv,noheader; sleep 600; done' > examples/agents/runs/soak-health.log 2>&1 &

Nothing prints in the terminal; the results table is at the end of `runs/soak.log`. Check that exactly one copy runs
(`pgrep -af desk.py`): two copies write to the same logs and double every count. Afterwards stop the sampling loop
(`pkill -f "while true; do date"`) and run `python3 -m lsched --home ~/.lsched report --since 3` and `verify` at once.

## Two chat users at once, unattended: `ab_two_users.sh`

`desk.2users.json` has two interactive users (`chat-a`, `chat-b`, each asking about every 30 s, offset so their answers overlap)
on the 14B, with the batch agents (including the reviewer) on the 7B. Any config may have several assistants: give each a
different `name`. `ab_two_users.sh` runs it twice, with `--proxy-protect-interactive` off and then on: it sets the flag, unloads
the four models, runs `desk.py` (900 s), saves `report.txt` (report, verify and health) in the run folder straight away, cools
down for 90 s and does the other arm. About 35 minutes, no input needed (`ARMS=on` or `ARMS=off` in front of the command runs one arm). Start the daemon first, then from the `lsched-poc` folder:

    nohup bash examples/agents/ab_two_users.sh > ab_two_users.log 2>&1 &

Progress and the final file paths are in `ab_two_users.log`. It refuses to start if a `desk.py` is already running or the daemon
does not answer. Send `summary.json` and `report.txt` from both folders (`runs/two-users-<time>-off` and `-on`). What to look for:
each user's first token and total time, how long the batch agents were held (the report's "held" line) and that no hold comes
near `--proxy-max-wait` (120 s), and how many batch calls finished.

`desk.py` also records what Ollama itself reports for each call (model load, prompt evaluation, generation). `summary.json` then
has a `server` block per agent: `load_max_s`, `prompt_median_s`/`prompt_max_s`, and `other_median_s`/`other_p90_s`/`other_max_s`,
the first-token time that was neither loading nor prompt evaluation (waiting in a queue). Use it to see where a slow first token went.

## What each file is

* `agents.py`: the three agent kinds (edit the prompts to resemble your real ones).
* `agent_common.py`: one streaming call, records time to first token, retries when the proxy answers 503.
* `run_agents.py`: starts the agents from the JSON file, waits, prints the summary. Add or remove agents in the JSON; set
  `"keep_alive": "5m"` on an agent to mimic one that overrides the server default.
* `agents.example.json`: the default four-agent mix.
* `desk.py`, `desk.json`, `desk.nemo.json`, `desk.review7b.json`, `desk.2users.json`, `ab_two_users.sh`: the multi-agent workflow above (reads `agent_common.py`, `run_agents.py`).

## Troubleshooting

* `connection refused` on 11435: lsched is not running, or another program uses that port (`--proxy-port` to change it).
* All agents error with HTTP 404: the model name does not exist in Ollama (`ollama list`).
* Chat is slow even through lsched: check the class is `interactive` (`curl localhost:11435/lsched/status`) and that
  `num_ctx` matches what you calibrated with.
* Running Ollama on Windows and lsched in WSL (or the reverse): use the address the other side can actually reach in `--ollama`
  and for the agents; `127.0.0.1` only works inside the same environment.

## Real-agents trial

`examples/trial/` has tool-calling agents (triage, analyst, reviewer) on `/api/chat` and a guide for running the `TRIAL.md` protocol for a day or two.
