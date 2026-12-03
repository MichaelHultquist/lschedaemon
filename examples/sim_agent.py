#!/usr/bin/env python3
"""A fake agent that behaves like a well-mannered long-running job.

It simulates: a cold/warm model load, steady progress, token use, optional
memory ballast, optional VRAM over-use, optional stall, periodic checkpoints,
and a clean checkpoint-and-exit when the scheduler asks for its resources back.
"""
import argparse
import sys
import time

from lsched.client import Agent

p = argparse.ArgumentParser()
p.add_argument("--steps", type=int, default=10)
p.add_argument("--step-s", type=float, default=0.5)
p.add_argument("--tokens-per-step", type=int, default=10)
p.add_argument("--tool-calls-per-step", type=int, default=0)
p.add_argument("--alloc-mb", type=int, default=0, help="touch this much RAM")
p.add_argument("--vram-report", type=float, default=None, help="report this VRAM use")
p.add_argument("--load-s", type=float, default=1.0, help="simulated cold model load time")
p.add_argument("--stall-after", type=int, default=None, help="stop making progress after N steps")
p.add_argument("--ckpt-every", type=int, default=4)
p.add_argument("--slow-after", type=int, default=None, help="from this step on, each step takes --slow-factor x longer")
p.add_argument("--slow-factor", type=float, default=2.0)
p.add_argument("--drain", action="store_true",
               help="on SIGUSR1 finish the current step, checkpoint after it, then exit 75 (instead of stopping at once)")
p.add_argument("--hint", action="store_true", help="with --drain: report yield_in_s (time left in the current step)")
p.add_argument("--drift", type=float, default=0.0, help="each step takes (1+drift)x longer than the previous one (gradual throttling)")
args = p.parse_args()

a = Agent()
state = a.load_checkpoint() or {}
step = state.get("step", 0)
a.tokens = state.get("tokens", 0)          # budgets are cumulative across requeues
a.tool_calls = state.get("tool_calls", 0)
tag = f"[job {a.job_id} attempt {a.requeues + 1}]"
print(f"{tag} start step={step}/{args.steps} model_warm={a.model_warm}", flush=True)

if not a.model_warm:
    print(f"{tag} cold model load ({args.load_s}s)", flush=True)
    a.sleep(args.load_s)

ballast = bytearray(args.alloc_mb * 1024 * 1024)
for i in range(0, len(ballast), 4096):      # touch pages so they count as RSS
    ballast[i] = 1

a.heartbeat(progress=step / args.steps, vram_mb=args.vram_report)


def checkpoint():
    a.save_checkpoint({"step": step, "tokens": a.tokens, "tool_calls": a.tool_calls})


while step < args.steps:
    delay = args.step_s * (args.slow_factor if args.slow_after is not None and step >= args.slow_after else 1.0)
    delay *= (1.0 + args.drift) ** step
    if args.drain:
        if a.preempt_requested:                              # asked between steps: nothing in flight
            checkpoint()
            print(f"{tag} yielded at the step boundary {step}; checkpoint saved", flush=True)
            sys.exit(a.EXIT_PREEMPTED)
        if args.hint:
            a.heartbeat(yield_in_s=delay)
        time.sleep(delay)                                    # the step always runs to its end
    elif a.sleep(delay):                    # woken early => preemption requested
        checkpoint()
        print(f"{tag} preempted at step {step}; checkpoint saved", flush=True)
        sys.exit(a.EXIT_PREEMPTED)
    if args.stall_after is not None and step >= args.stall_after:
        a.heartbeat(note="stalled")         # alive and heartbeating, but going nowhere
        continue
    step += 1
    a.add_tokens(args.tokens_per_step)
    a.add_tool_calls(args.tool_calls_per_step)
    a.heartbeat(progress=step / args.steps, vram_mb=args.vram_report)
    if step % args.ckpt_every == 0:
        checkpoint()
    if args.drain and a.preempt_requested and step < args.steps:
        checkpoint()
        print(f"{tag} yielded after step {step} (drained); checkpoint saved", flush=True)
        sys.exit(a.EXIT_PREEMPTED)

print(f"{tag} done", flush=True)
