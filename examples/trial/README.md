# Real-agents trial kit (no agent framework needed)

For running the `TRIAL.md` protocol on a machine with no agents of its own. Standard library Python only (3.10 is fine).
You supply the **interactive** part (you, in a chat), `workday.py` supplies the **service** and **background** agents.

| Who | Class | Model | What it does | How lsched learns the class |
|---|---|---|---|---|
| you, in `ollama run` or any chat UI | `interactive` | `qwen2.5:14b` | you ask, you wait | daemon default (`--proxy-class interactive`) |
| `triage` agent | `service` | `llama3.2:1b` | labels tickets that land in `inbox/` (JSON answer) | header `X-Lsched-Class` |
| `analyst` agent | `background` | `qwen2.5:7b` | chat with tools: lists files, reads one, writes `notes/` | header |
| `reviewer` agent | `background` | `qwen2.5:7b` | chat with tools: reviews a Python file, writes `reviews/` | header |
| `feeder` | (no model) | | drops a fake ticket in `inbox/` every ~25 s | |
| `chat` (optional) | `interactive` | `qwen2.5:14b` | a scripted person, for hours when you are away | header |

Why `--proxy-class interactive`: every `workday.py` agent labels itself, so anything *unlabelled* is a human tool (the `ollama`
command, a chat UI). Their requests then become interactive without any per-client setup.

## 1. One-time setup (about 20 minutes, mostly calibration)

From the `lsched-poc` folder:

    mkdir -p ~/lsched-trial/docs
    cp -r lsched README.md PRODUCTION.md TRIAL.md ~/lsched-trial/docs/        # something real for the agents to read
    ollama pull qwen2.5:14b; ollama pull qwen2.5:7b; ollama pull llama3.2:1b
    python3 -m lsched --home ~/.lsched init
    python3 -m lsched --home ~/.lsched calibrate --models qwen2.5:14b,llama3.2:1b,qwen2.5:7b --num-ctx 4096

(Already calibrated with `--num-ctx 4096` and these models? Skip the last two commands.) Put your own code or notes in
`~/lsched-trial/docs/` if you like: the agents read `.py`, `.md` and `.txt` files there (hidden folders are skipped).

## 2. Start lsched (terminal 1, leave it open)

    cd ~/projects/lsched-poc
    python3 -m lsched --home ~/.lsched run --ollama --proxy-port 11435 --proxy-class interactive \
        --proxy-hold 90 --min-run-s 20 --protect-after 3

`--proxy-hold 90` must exceed the gap between your chat questions so the 14B stays loaded. Add `--proxy-protect-interactive` if
you want new background requests to wait while you are being answered (README, "decision guide": it helps most with several chat users).

## 3. Start the agents (terminal 2, or in the background)

    cd ~/projects/lsched-poc
    nohup python3 examples/trial/workday.py examples/trial/workday.json \
        --root ~/lsched-trial --out ~/lsched-trial/runs/day1 > ~/lsched-trial/day1.log 2>&1 &

It runs until you stop it. Use a **new `--out` folder every run** (it refuses a used one). Start it once only: check
`pgrep -af workday.py` shows one line.

* **While you work:** `workday.json` (no scripted chat; you are the chat).
* **Overnight or away:** `workday.unattended.json` adds a scripted chat user every ~60 s and stops after 8 hours.

## 4. Be the interactive user

Point your chat at the proxy, not at Ollama. In a third terminal:

    export OLLAMA_HOST=127.0.0.1:11435
    ollama run qwen2.5:14b
    >>> /set parameter num_ctx 4096

`num_ctx 4096` matters: a different value makes Ollama reload the model. Ask real questions through the day. Any chat UI that
lets you set the Ollama address works the same way (use `http://127.0.0.1:11435`).

**Check you are classed correctly** (while the 14B is answering a long question):

    curl -s localhost:11435/lsched/status | python3 -m json.tool | grep -A3 inflight

Your request should show `"class": "interactive"`. The agents show `background` / `service`.

Keep a note with times of anything that felt slow or odd; that is the ground truth the audit lacks.

## 5. Stop and collect

    pkill -INT -f workday.py          # waits for calls in progress, prints the table, writes summary.json
    cd ~/projects/lsched-poc && bash examples/trial/collect.sh 24     # last 24 h; no argument = whole audit

`collect.sh` saves `report.txt` (report + verify + health), `report.json`, `audit-last300.txt`, `status.json` into
`~/lsched-trial/collect-<time>/`. Send me those, `~/lsched-trial/runs/day1/summary.json`, your notes, and roughly how many chats you made.
Or rerun the table any time: `python3 examples/trial/workday.py summarise ~/lsched-trial/runs/day1`.

## What to look at

* `summary.json`: per agent the first-token and total times, how many calls were cold, and the wait **lsched** imposed
  (`lsched_wait_*`, from the proxy's `X-Lsched-Wait` header). Errors should be 0. An agent that crashes logs `agent-crash` and restarts.
* `outputs`: tickets triaged vs waiting (triage should keep up), notes and reviews written (the agents are getting work done).
* Good looks like `TRIAL.md` "What good looks like". Rollback: stop the agents, `export OLLAMA_HOST=127.0.0.1:11434`.

## Optional: classes by client name (TOML)

Instead of `--proxy-class interactive` you can map clients with `deploy/lsched.toml` `[classes]` and run with `--config FILE`.
On Python 3.10 first `pip install tomli`. Header names a client sends: `X-Lsched-Client` or `User-Agent`, matched as a substring.

## Honest limits

These agents are real in that they loop with tools and write files, but the model's tool use is real only on your machine: the
tests drive them against a fake Ollama that scripts tool calls. If a 7B model answers in plain text instead of calling
`write_note`, the agent saves that text as the note, so output counts stay meaningful. Quality of the notes is not what is measured.

## Smaller cards (6-8 GB): two sets

Both use only two models and the same commands as above, with the config swapped. Calibrate first with the models you will use; the
calibration report says whether the pair can stay loaded together.

* **`qwen2.5:3b` + `llama3.2:1b`** (`workday.3b.json`, `workday.3b.unattended.json`, `workday.3b.drill.json`): meant to fit together
  on a 6 GB card, so this is the realistic day-to-day set. Check the calibration report: it must not list the pair as conflicting.
* **`qwen2.5:7b` + `llama3.2:1b`** (`workday.small*.json`): on a 6 GB card this pair does NOT stay loaded together (measured on a
  Quadro RTX 3000: 4005 MB + 1448 MB, Ollama evicts one when the other loads), so it exercises conflict handling and swapping.
  It fits together on larger cards.

In both, the chat uses the larger of the two models, the same one the analyst and reviewer use, so Ollama answers them one at a time and
a chat can wait behind a background call; that wait is Ollama's queue, not an lsched wait. Examples:

    nohup python3 examples/trial/workday.py examples/trial/workday.3b.unattended.json --out ~/lsched-trial/tiny1 > ~/lsched-trial/tiny1.log 2>&1 &
    nohup python3 examples/trial/drill.py --agents-config examples/trial/workday.3b.drill.json --out ~/lsched-trial/tinydrill1 --with-outage > ~/lsched-trial/tinydrill1.log 2>&1 &

(run only one of these at a time). `drill.py` checks that the models in the config you give it are pulled; the 14B is not required.

## Real clients

`CLIENTS.md` has a two-minute scripted check (`clients_check.py`: Ollama and OpenAI-shaped requests, streaming, the `ollama` and `openai`
Python packages when installed) and a short by-hand checklist for Open WebUI.

## Failure drill (unattended, about 15 minutes)

`drill.py` starts its own daemon and the agents, then drains the daemon, kills it with `kill -9`, and (with `--with-outage`) stops and
restarts Ollama, checking after each step that lsched and the agents recover. Nothing needs your attention while it runs.

1. Stop your own lsched daemon (Ctrl-C) and any `workday.py` (`pgrep -af "lsched|workday"` should print nothing).
2. From the `lsched-poc` folder:

       nohup python3 examples/trial/drill.py --out ~/lsched-trial/drill1 --with-outage > ~/lsched-trial/drill1.log 2>&1 &
       tail -f ~/lsched-trial/drill1.log          # optional; Ctrl-C leaves the drill running

3. Send me `~/lsched-trial/drill1/drill-report.txt` (and `daemon.log` if anything FAILED).

Notes: it uses a new `--out` folder each time. The outage step stops Ollama with `pkill -f 'ollama serve'` and starts it with
`nohup ollama serve &`. If Ollama runs as a service that restarts itself, the report says "no outage was made"; give a command that
keeps it down with `--ollama-stop-cmd` and `--ollama-start-cmd`. A run without `--with-outage` skips that step. The models in the
agents config you use (default `workday.drill.json`: `qwen2.5:14b`, `qwen2.5:7b`, `llama3.2:1b`; on a 6 GB card `--agents-config
examples/trial/workday.3b.drill.json`) must be pulled and calibrated in `~/.lsched`.
