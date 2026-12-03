"""CPU-only models, the tagger role and the --heavy / --router-cpu options of the workload test (fake Ollama)."""
import json
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

import fake_ollama
from lsched.adapters.ollama import OllamaAdapter

MB = {"big:14b": 9000, "mid:7b": 5000, "tiny:1b": 1300}


class CpuOnlyModelTests(unittest.TestCase):
    def setUp(self):
        self.srv, self.url = fake_ollama.start(models=MB, capacity_mb=10000)
        self.ad = OllamaAdapter(self.url)

    def tearDown(self):
        self.srv.shutdown()

    def test_a_cpu_only_model_takes_no_vram_and_is_not_reported_to_the_ledger(self):
        self.ad.load("big:14b")
        self.ad.load("tiny:1b", options={"num_gpu": 0})
        ps = {m["name"]: m for m in self.ad.ps()}
        self.assertEqual(ps["tiny:1b"]["size_vram"], 0)
        self.assertGreater(ps["tiny:1b"]["size"], 0)                      # it still takes RAM
        self.assertEqual(set(self.ad.loaded_mb()), {"big:14b"})           # the ledger tracks the GPU only
        self.assertIn("big:14b", {m["name"] for m in self.ad.ps()})       # and the big model was not evicted for it

    def test_a_gpu_model_does_not_evict_a_cpu_only_one(self):
        self.ad.load("tiny:1b", options={"num_gpu": 0})
        self.ad.load("big:14b")
        self.ad.load("mid:7b")                                            # 9000 + 5000 > 10000: the big one goes
        names = {m["name"] for m in self.ad.ps()}
        self.assertEqual(names, {"tiny:1b", "mid:7b"})

    def test_unloading_forgets_the_cpu_flag(self):
        self.ad.load("tiny:1b", options={"num_gpu": 0})
        self.ad.unload("tiny:1b")
        self.ad.load("tiny:1b")
        self.assertGreater({m["name"]: m for m in self.ad.ps()}["tiny:1b"]["size_vram"], 0)

    def run_agent(self, role, model, *extra):
        with tempfile.TemporaryDirectory() as d:
            r = subprocess.run([sys.executable, str(ROOT / "examples" / "workload_agent.py"), "--role", role,
                                "--model", model, "--label", role, "--workdir", d, "--n", "3", "--num-predict", "4",
                                "--url", self.url, *extra], capture_output=True, text=True, timeout=60,
                               cwd=d, env={"PYTHONPATH": str(ROOT), "PATH": "/usr/bin:/bin", "LSCHED_DIR": d})
            out = Path(d)
            return r, out, {p.name: p.read_text() for p in out.iterdir() if p.is_file()}

    def test_tagger_role_processes_every_item_into_its_own_file(self):
        r, _, files = self.run_agent("tagger", "mid:7b")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        rows = [json.loads(l) for l in files["tagger.jsonl"].splitlines()]
        self.assertEqual([x["idx"] for x in rows], [0, 1, 2])
        self.assertNotIn("summaries.jsonl", files)

    def test_cpu_flag_runs_the_model_without_vram(self):
        r, _, _ = self.run_agent("router", "tiny:1b", "--cpu")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        ps = {m["name"]: m for m in self.ad.ps()}
        self.assertEqual(ps["tiny:1b"]["size_vram"], 0)

    def test_without_the_flag_the_same_agent_uses_the_gpu(self):
        r, _, _ = self.run_agent("router", "tiny:1b")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertGreater({m["name"]: m for m in self.ad.ps()}["tiny:1b"]["size_vram"], 0)


class WorkloadDriverOptionTests(unittest.TestCase):
    def run_driver(self, *args):
        with tempfile.TemporaryDirectory() as d:
            return subprocess.run([sys.executable, str(ROOT / "workload_test.py"), "--dry-run", "--reps", "1",
                                   "--cooldown-s", "1", "--out", d, *args], capture_output=True, text=True,
                                  timeout=300, cwd=str(ROOT))

    def test_heavy_and_cpu_router_run_end_to_end_in_both_kinds_of_arm(self):
        r = self.run_driver("--heavy", "--router-cpu", "--arms", "U,M")
        out = r.stdout
        self.assertEqual(r.returncode, 0, out + r.stderr)
        self.assertIn("CPU only", out)
        self.assertIn("plus a background tagger", out)
        self.assertIn("items)", out)
        self.assertNotIn("WARNING: the tagger produced only", out)
        self.assertIn("tagger finished at", out)
        self.assertNotIn("min GPU share 0%", out)                          # a deliberate CPU model is not a GPU fault
        self.assertIn("agents failed 0", out)
        self.assertNotIn("FAILED agents", out)

    def test_pause_arm_freezes_the_tagger_and_reports_it(self):
        r = self.run_driver("--heavy", "--arms", "M,P")
        out = r.stdout
        self.assertEqual(r.returncode, 0, out + r.stderr)
        self.assertIn("P lsched+pause tagger", out)
        self.assertIn("chat TTFT, questions in first", out)                # the fair, fixed-window chat metric
        self.assertIn("chat TTFT while the tagger ran", out)
        m = re.search(r"P: agents failed 0, .*pauses (\d+), frozen", out)
        self.assertIsNotNone(m, out)
        self.assertGreaterEqual(int(m.group(1)), 1, out)                   # the tagger really was frozen during a chat question
        self.assertNotIn("FAILED agents", out)

    def test_pause_arm_without_heavy_says_it_equals_m(self):
        r = self.run_driver("--arms", "M,P")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("arm P only differs from M", r.stdout)

    def test_unknown_arm_is_refused(self):
        r = self.run_driver("--arms", "U,Z")
        self.assertEqual(r.returncode, 1)
        self.assertIn("U, M, D, N and/or P", r.stdout)

    def test_the_probe_loads_each_pair_in_both_orders_by_default(self):
        r = self.run_driver("--heavy", "--arms", "M")
        out = r.stdout
        self.assertEqual(r.returncode, 0, out + r.stderr)
        self.assertIn("each pair loaded in both orders", out)
        self.assertIn("kept together in both load orders", out)
        self.assertNotIn("one order only", out)

    def test_probe_one_order_restores_the_v13_probe(self):
        r = self.run_driver("--heavy", "--arms", "M", "--probe-one-order")
        out = r.stdout
        self.assertEqual(r.returncode, 0, out + r.stderr)
        self.assertIn("one order only", out)
        self.assertNotIn("both load orders", out)

    def test_arm_r_no_longer_exists(self):
        r = self.run_driver("--arms", "M,R")
        self.assertEqual(r.returncode, 1)

    def test_default_scenario_is_unchanged(self):
        r = self.run_driver("--arms", "M")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertNotIn("tagger", r.stdout)
        self.assertNotIn("CPU only", r.stdout)


if __name__ == "__main__":
    unittest.main()


class CoResidencyProbeTests(unittest.TestCase):
    """smoke_common.probe_reserve against a fake server whose real capacity is below the sizes' nominal fit."""

    def probe(self, capacity, sizes, total=16384, overhead=150, newcomer_limit=None, both_orders=True):
        import smoke_common
        srv, url = fake_ollama.start(models=sizes, capacity_mb=capacity, newcomer_limit_mb=newcomer_limit)
        try:
            ad = OllamaAdapter(url)
            return smoke_common.probe_reserve(ad, total, {m: mb for m, mb in sizes.items()}, list(sizes), 2048,
                                              overhead_mb=overhead, settle=0, both_orders=both_orders)
        finally:
            srv.shutdown()

    def test_models_that_really_fit_need_no_reserve(self):
        reserve, lines = self.probe(16384, {"a": 8000, "b": 6000})
        self.assertEqual(reserve, 0)
        self.assertIn("kept together", lines[0])

    def test_server_that_evicts_although_the_sizes_fit_needs_a_reserve_that_makes_the_ledger_agree(self):
        # sizes + 2*150 overhead = 15100 of 16384 looks fine, but this server only holds 14500 of model weights
        reserve, lines = self.probe(14500, {"a": 8000, "b": 6800})
        self.assertIn("NOT kept together", lines[0])
        from lsched.inventory import from_sim
        from lsched.ledger import Ledger
        from lsched.spec import JobSpec
        L = Ledger(from_sim("cpus=4,ram=16000,vram=16384"), 150, vram_reserve_mb=reserve)
        sa = JobSpec(name="a", command=["true"], model="a", model_vram_mb=8000, ram_mb=1)
        sb = JobSpec(name="b", command=["true"], model="b", model_vram_mb=6800, ram_mb=1)
        L.commit(1, sa, L.plan(sa), 0.0)
        self.assertIsNone(L.plan(sb))                  # the ledger now refuses the pair the server would thrash on
        L0 = Ledger(from_sim("cpus=4,ram=16000,vram=16384"), 150)
        L0.commit(1, sa, L0.plan(sa), 0.0)
        self.assertIsNotNone(L0.plan(sb))              # ... which it accepted without the reserve

    def test_pair_that_cannot_fit_anyway_is_reported_and_needs_no_reserve(self):
        reserve, lines = self.probe(16384, {"a": 9000, "b": 9000})
        self.assertEqual(reserve, 0)
        self.assertIn("cannot be resident together anyway", lines[0])

    def test_a_pair_that_only_thrashes_in_one_load_order_is_found_by_the_default_probe_but_not_the_one_order_probe(self):
        # the real server on this laptop: the 14B loaded first keeps the 7B, a resident 7B is evicted by the 14B
        sizes, limit = {"big": 9000, "small": 4500}, 13000          # list order = big first, as the one-order probe loads it
        reserve, lines = self.probe(16384, sizes, newcomer_limit=limit, both_orders=False)
        self.assertEqual(reserve, 0)
        self.assertIn("kept together", lines[0])
        self.assertNotIn("NOT kept", lines[0])                      # the blind spot of the default probe, on record
        import smoke_common
        srv, url = fake_ollama.start(models=sizes, capacity_mb=16384, newcomer_limit_mb=limit)
        try:
            reserve, lines = smoke_common.probe_reserve(OllamaAdapter(url), 16384, dict(sizes), list(sizes), 2048,
                                                        overhead_mb=150, settle=0, both_orders=True)
        finally:
            srv.shutdown()
        self.assertEqual(reserve, 16384 - (9000 + 4500 + 300) + 64)
        self.assertIn("NOT when small is loaded first", lines[0])
        self.assertIn("the other order is allowed", lines[0])

    def test_models_that_fit_in_both_orders_still_pass_with_both_orders(self):
        import smoke_common
        srv, url = fake_ollama.start(models={"a": 8000, "b": 6000}, capacity_mb=16384)
        try:
            reserve, lines = smoke_common.probe_reserve(OllamaAdapter(url), 16384, {"a": 8000, "b": 6000}, ["a", "b"], 2048,
                                                        overhead_mb=150, settle=0, both_orders=True)
        finally:
            srv.shutdown()
        self.assertEqual(reserve, 0)
        self.assertIn("kept together in both load orders", lines[0])

    def test_the_largest_shortfall_wins(self):
        # holds 10800: a+b (11000) does not stay together, a+c (10500) and b+c (9500) do
        reserve, lines = self.probe(10800, {"a": 6000, "b": 5000, "c": 4500})
        self.assertEqual(reserve, 16384 - (6000 + 5000 + 300) + 64)
        self.assertEqual(sum("NOT kept" in ln for ln in lines), 1)
