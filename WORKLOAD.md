# Multi-agent workload test: with and without lsched

Question: when several agents share one GPU, does lsched make the interactive one answer sooner, and what
does that cost the batch work? The same four agents run twice against the same Ollama server:

* **U (unmanaged)**: the driver starts each agent directly at its scheduled time. Ollama alone decides what
  to load, queue or evict. This is what you have today.
* **M (lsched)**: the driver submits the same agents to an lsched daemon (interactive / service / background
  classes, declared model sizes, preemption of the background job, shared-weight accounting, reconcile). When
  preempted, the batch agents abort the request in flight and redo that item later.
* **D (lsched, drain)**: as M, but the batch agents finish the current item before yielding and report how long
  that will take (item-boundary yield + yield hint), so nothing is redone and the daemon allows the time the
  item needs. Run it with `--arms U,M,D` (3 arms x 2 reps is about an hour; arms run forward then reversed).

The agents are the same file (`examples/workload_agent.py`) in both arms; the only difference is who starts
them and whether anything can preempt them.

## The workflow (4 agents, 3 models)

| agent | class | model | what it does | when |
|---|---|---|---|---|
| summarizer | background | `mistral-nemo` (~7 GB) | 30 synthetic incident notes -> 3-bullet summaries | t = 0 |
| reviewer | background | `qwen2.5:14b` (~9 GB) | critiques every summary (1-5 + one sentence); starts when the summarizer is done (a real data dependency: it reads `summaries.jsonl`) | after summarizer |
| router | service | `llama3.2:1b` (~1.3 GB) | classifies 4 short support messages per job | 14 jobs, one every 20 s from t = 10 s |
| chat | interactive | `qwen2.5:14b` | answers one user question | 8 questions, one every 40 s from t = 20 s |

Why it creates contention on a 16 GB card: nemo (~7 GB) + the 14B (~9 GB) + the 1B do not fit together. While
the summarizer holds nemo, every chat question needs the 14B loaded, so the GPU has to be rearranged. Once the
reviewer runs, the chat shares the 14B's weights (no conflict). So the test covers both a contended phase
(first ~2-3 min) and an uncontended one. The driver prints whether the models you chose actually contend.

## Models to pull (about 17.5 GB of disk)

```
ollama pull mistral-nemo
ollama pull qwen2.5:14b
ollama pull llama3.2:1b
```
Substitute others with `--batch-model --review-model --chat-model --router-model`. For contention, the batch
model and the chat model together must exceed your VRAM. The driver warns when they do not.

## Steps

1. **Fresh folder.** Extract the zip into a new empty folder (stale copies cost us two runs earlier).
2. **Quiet machine.** Close other GPU users (browsers with hardware acceleration, games, other Ollama clients).
   Plug in the laptop, and let the GPU cool first (idle at the lowest temperature you see in `nvidia-smi`).
3. **Dry run** (seconds, no GPU needed; checks the harness only, its numbers mean nothing):
   `python3 workload_test.py --dry-run`
4. **Control run first (recommended, ~15 min):** models that all fit together, so lsched has nothing to fix.
   It should show NO meaningful difference and so measures lsched's own overhead:
   ```
   python3 workload_test.py --reps 2 --batch-model qwen2.5:1.5b --review-model qwen2.5:1.5b \
       --chat-model llama3.2:1b --router-model llama3.2:1b --cooldown-s 45
   ```
   (pull `qwen2.5:1.5b` if you do not have it.)
5. **The real test (~35-45 min, 4 runs in U,M,M,U order, 90 s cooldown between):**
   `python3 workload_test.py`
   For more confidence use `--reps 4` (about 80 min). Do not use the computer meanwhile.
6. **Read the summary** at the end of the output (it is also saved in `workload_results/<time>/results.json`;
   each run's raw agent events and logs are kept next to it).

Flags worth knowing: `--docs` (batch length), `--chat-every`, `--chat-n`, `--arms U` or `--arms M` (one arm
only), `--cooldown-s`, `--num-ctx`.

## What to look at

* **Interactive:** chat time-to-first-token (median, p90, worst) and answers completed. This is measured from the
  moment the driver launched/submitted the agent, so queue time counts against it in both arms.
* **Cost to batch:** when the summarizer and the whole pipeline finished, and the whole workload's makespan.
* **Overall throughput** (generated tokens / makespan) and how much work was done (the arms must generate about
  the same number of tokens; the driver warns if not).
* **What happened underneath:** Ollama model loads, max models co-resident, minimum share of any model on the
  GPU (a CPU spill shows up here), and for M the preempts / requeues / evictions lsched performed.
* **Contended chat questions:** "chat TTFT while the summarizer ran" counts only questions that arrived before the
  summarizer finished. Use it rather than the all-questions median: an arm in which the summarizer runs longer has
  more contended questions, which makes its plain median look worse (this misled the first real run).
* **Router tail:** the worst and p90 router job. In the first real run the unmanaged arm had 12-15 s waits that
  lsched avoided; the median hides this.
* **Batch yields (M and D):** how many times the summarizer stopped, whether mid-item or at a boundary, and how
  long it was away from the GPU until its next token (and until its process restarted). This shows what a
  preemption actually costs. Each managed run also saves `audit.json` (lsched's audit log) next to its events.
* **Failures:** any agent that did not finish. A failure in one arm invalidates that comparison.

## How to interpret, and what this cannot tell you

* The driver prints each difference next to the rep-to-rep spread. A difference inside that spread is not
  evidence. With 2 reps per arm you can usually only see large effects; use more reps for small ones.
* Expect a trade: lsched should cut chat time-to-first-token during the contended phase and make the summarizer
  and pipeline finish later (preemption plus model reloads; earlier tests measured +20-40% for the preempted job).
* **GPU temperature changes the speed** (this laptop loses ~25% under sustained load). The ABBA order and the
  cooldown reduce that bias; the per-run temperature and any THROTTLE flag are printed so you can see it.
* One machine, one model family, synthetic documents, a fixed arrival pattern. It shows what happens for this
  mix, not for any workload. Real agents with tool calls and longer contexts may behave differently.
* The unmanaged arm uses Ollama's defaults (no tuning of OLLAMA_MAX_LOADED_MODELS or OLLAMA_NUM_PARALLEL).
  If you normally tune those, run both arms with your settings and say so; it changes the baseline.

## Model-affinity comparison (independent batch jobs)

    python3 workload_test.py --independent --arms N,M --reps 2 --out workload_results_affinity

`--independent` makes the reviewer start at t=0 on canned summaries instead of waiting for the summarizer,
so two batch jobs on different models (nemo, 14B) compete while the 14B chat runs. N = lsched with
affinity off, M = lsched with affinity on. Look at: model loads, summarizer/pipeline finish, contended chat
TTFT. Add U to compare with unmanaged Ollama. Use an absolute or plain relative `--out`; both work.

## Sizing and oversubscription tests

Measured on the 16 GB laptop (see README): at `--num-ctx 4096` the three models need ~17.6 GB, at 2048 ~16.9 GB
(+~450 MB overhead). nemo + 14B fit together at 2048 (~15.8 GB) but not at 4096, and no context size fits the
router as well. Two tests follow from that.

**1. Router on the CPU** (nemo + 14B stay resident; the 1B router uses no VRAM):

    python3 workload_test.py --num-ctx 2048 --router-cpu --arms U,M --reps 2 --out workload_results_cpu_router

`--router-cpu` starts the router with `num_gpu 0`; in lsched it is declared with RAM and no model. Expect no
contention, so U and M may be close; the router's own latency (CPU, probably 1-3 s) is the price. If the startup
lines show a "landed on the GPU" warning, Ollama ignored `num_gpu 0` and the result is not valid.

**2. Oversubscribed** (a third model, `qwen2.5:7b`, as a background tagger; `ollama pull qwen2.5:7b` first):

    python3 workload_test.py --heavy --arms U,N,M,D --reps 2 --out workload_results_heavy

An independent tagger (7B; 120 items, one sentence each, so it runs for minutes - the first version wrote one word per item and finished in 10 s, which left the card oversubscribed only at the start) competes with the summarizer (nemo) and reviewer/chat (14B), so more models are wanted
than fit even at a small context. Add `--num-ctx 2048` to see whether trimming still leaves contention. The table
gains a "tagger finished at" row; check that all batch work finishes in every arm.

**3. Pause the tagger during a chat question** (arm P; needs `--heavy`):

    python3 workload_test.py --heavy --arms U,M,P --reps 2 --out workload_results_pause

P is M plus `pause_coresident`: while a chat question runs, the tagger is frozen (SIGSTOP) and thawed afterwards. The question it
answers: is the 9-19 s first-token time of the chat questions that arrive while the tagger runs caused by the tagger competing
for the GPU? If yes, P's "chat TTFT, questions in first N s (tagger ran)" row falls toward the ~4-7 s of a cold 14B load alone and the
tagger finishes later (the price). If P looks like M, the cause is elsewhere. The per-run line shows how many times the tagger was
frozen and for how long in total. `--arms U,M,P` takes about 75 minutes with 2 reps.

Result of that run (2 reps): chat questions in the tagger window 16.2 s to first token for P against 22.8 s for M, at the price of a
later tagger (213 s against 128 s) and pipeline (393 s against 358 s). See README, "Pausing co-resident jobs".

**4. Conflicting model pairs** (default since v16; both load orders since v15)

The automatic probe loads every model pair in both orders. It found that the 14B + 7B pair is not kept together when the 7B is
loaded first. Since v16 lsched then refuses just that pair (`Ledger.conflicts`) instead of shrinking the whole card by a global reserve.

**Directed conflicts (v17).** The audits of the v16.1 `M` and `D` runs showed the cost of refusing the pair in both orders: the 7B
tagger sat idle for about 92 s while the 14B reviewer ran, although 14B + 7B + router fit in VRAM (about 15.5 of 16.4 GB). The
probe now tries both orders in full and records each failing order separately; lsched refuses only that one ("will not load
qwen2.5:14b while qwen2.5:7b is resident"). A 7B may start beside a 14B that is already loaded. Whether the server really keeps both in
that order is what the probe measured earlier on this laptop (14B first keeps the 7B); confirm it with the probe lines of your next
run. With `--probe-one-order` the other order is unknown, so the pair stays refused in both orders. For this laptop both should schedule the same way (the only
conflicting pair is the one the reserve was sized for), but v15's measured numbers are for the reserve version; rerun the heavy
workload once to confirm. `--legacy-reserve` restores the reserve; `--probe-one-order` the old one-order probe. Measured result of the
reserve version: README, "Probe order blind spot".

## Start-up preload (v17.3)

`--preload` loads the chat and router models (big one first) before the clock starts, in every arm: arm U with plain loads, the lsched
arms with `Daemon.preload` (pinned in the ledger). It answers "what does a start-up preload buy?": the first chat and the first router
call should no longer pay a cold load (9-25 s and 14-15 s in the v17.2 runs). The loads are not part of the timed run but are counted in
"Ollama model loads". Suggested run, same workload as the 7B-summarizer test:

    python3 workload_test.py --heavy --arms M,U --batch-model qwen2.5:7b --preload --reps 2 --out workload_results_preload

Compare the first chat's time to first token, `router-0`, and the model-load count with the earlier run without `--preload`.
