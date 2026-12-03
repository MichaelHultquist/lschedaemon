"""Three example agents that talk to Ollama (directly or through the lsched proxy) the way real ones do.

  chat     an interactive user: asks a question every `every_s` seconds and waits for the answer.   class: interactive
  router   a small, fast model that labels a message (called by other software, latency matters).    class: service
  batch    a worker that grinds through a list of long jobs back to back (summaries, tagging, ...).  class: background

Usage:  python3 agents.py KIND --name NAME --model MODEL --class CLASS [--base-url URL] [--duration S] ...
Normally started for you by run_agents.py. Replace the prompts with your own to approximate your real agents.
"""
import argparse
import itertools
import random
import time

from agent_common import generate, log_line

CHAT_QUESTIONS = [
    "Explain the difference between a mutex and a semaphore in a few sentences.",
    "What are three good ways to structure a Python project with several command line tools?",
    "Give me a short plan for learning SQL in two weeks.",
    "Why would a database query be fast on a small table and slow on a large one?",
    "Suggest names for a home server that runs local language models.",
    "Explain what a hash chain is and why it detects tampering.",
    "How do I decide between a queue and a thread pool for background work?",
    "Summarise how DNS resolution works.",
]
ROUTER_MESSAGES = [
    "My invoice is wrong, please fix it", "How do I reset my password?", "The app crashes when I open settings",
    "I would like to cancel my subscription", "Do you ship to Canada?", "Great product, thank you!",
]
BATCH_TOPICS = [
    "the history of the printing press", "how container orchestration schedules workloads", "the economics of renewable energy",
    "the causes and effects of the Dust Bowl", "how vaccines are developed and tested", "the design of long-distance railways",
    "how search engines rank pages", "the life cycle of a star", "the rise of open-source software",
]


def run(a):
    end = time.time() + a.duration
    rnd = random.Random(a.seed)
    n = 0
    time.sleep(a.start_delay)
    if a.kind == "batch":
        topics = itertools.cycle(BATCH_TOPICS)
    while time.time() < end:
        if a.kind == "chat":
            prompt = rnd.choice(CHAT_QUESTIONS)
        elif a.kind == "router":
            prompt = ("Classify the message as one of: billing, account, bug, cancel, shipping, praise. "
                      "Answer with the label only.\nMessage: " + rnd.choice(ROUTER_MESSAGES))
        else:
            prompt = f"Write a detailed, well organised summary of {next(topics)}, about {a.num_predict // 2} words."
        r = generate(a.base_url, a.model, prompt, a.cls, a.name, a.num_ctx, a.num_predict, a.keep_alive)
        n += 1
        log_line(a.log_dir, a.name, {"kind": a.kind, "cls": a.cls, "model": a.model, "n": n,
                                     **{k: (round(v, 3) if isinstance(v, float) else v)
                                        for k, v in r.items() if k != "text"}})
        if a.kind != "batch":                      # chat / router: a think-time between calls; batch goes straight on
            time.sleep(max(0.0, a.every_s * rnd.uniform(0.8, 1.2)))
        elif a.every_s:
            time.sleep(a.every_s)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("kind", choices=["chat", "router", "batch"])
    p.add_argument("--name", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--class", dest="cls", required=True, choices=["interactive", "service", "background"])
    p.add_argument("--base-url", default="http://127.0.0.1:11435")
    p.add_argument("--num-ctx", type=int, default=4096, help="must equal lsched's preload/calibration value")
    p.add_argument("--num-predict", type=int, default=128)
    p.add_argument("--every-s", type=float, default=30.0)
    p.add_argument("--duration", type=float, default=300.0)
    p.add_argument("--start-delay", type=float, default=0.0)
    p.add_argument("--keep-alive", default=None, help='e.g. "5m"; overrides the server default, as many real agents do')
    p.add_argument("--log-dir", default="agent_logs")
    p.add_argument("--seed", type=int, default=1)
    run(p.parse_args())
