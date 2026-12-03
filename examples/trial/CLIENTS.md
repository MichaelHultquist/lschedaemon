# Checking real clients through the proxy

lsched's proxy is meant to be a drop-in for Ollama: a client changes only its base URL. So far that has been tested with the `ollama`
command line, the trial agents (`workday.py`) and a fake server. This page checks the clients people actually use.

Start lsched as in `README.md` (proxy on port 11435) and pull one small model, for example `ollama pull qwen2.5:3b`.

## 1. The scripted check (2 minutes)

    python3 examples/trial/clients_check.py --model qwen2.5:3b

It sends eleven small requests in the exact shapes clients use (`/api/generate` and `/api/chat`, streamed and not, JSON mode,
`/v1/models`, `/v1/chat/completions` streamed as server-sent events, an unknown model) and prints PASS or FAIL for each. A managed
request must also come back with lsched's `X-Lsched-Wait` header, which proves it went through the scheduler and not straight past
it. If the `ollama` or `openai` Python packages are installed it also runs them (otherwise those lines say SKIPPED):

    pip install ollama openai        # inside your venv, then run the script again

Send me the whole printout.

## 2. Open WebUI (10 minutes, by hand)

Install and start it any way you like (for example `pip install open-webui` then `open-webui serve`, or Docker). In its settings,
Admin > Settings > Connections, set the **Ollama API** URL to `http://127.0.0.1:11435` (from Docker use `http://host.docker.internal:11435`).
Then check, and note what happens:

1. The model list fills in (`/api/tags` through the proxy).
2. A chat answers and streams word by word.
3. Press the stop button during an answer. Afterwards `curl -s localhost:11435/lsched/status` should show nothing in flight,
   and a new chat should work at once.
4. Open WebUI makes its own small requests (chat titles, suggestions). They carry no class header, so they count as the
   proxy's default class; that is fine, but tell me if titles never appear.
5. Ask two questions in two browser tabs at the same time. Both should answer.

**Result so far (v0.13.5, one run):** items 1-5 worked (two tabs answered one after the other; the second tab showed a popup with the first tab's response, probably Open WebUI's own notification, not investigated). One first prompt of a session stalled for minutes, with no
error in Open WebUI's log and nothing waiting in lsched; it did not recur. Tip: if Open WebUI also has an OpenAI-type connection that is not in use
(its log showed `GET /openai/models/0` returning 500), switch it off under Connections.

For each, "works" or what went wrong, and anything that looks slow. The daemon log (`daemon-long1.log` or the terminal where it runs)
helps if something fails.
