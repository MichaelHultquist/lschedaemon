"""The request-level proxy against the fake Ollama server (real HTTP, real threads)."""
import http.client
import json
import socket
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

import fake_ollama
from lsched.adapters.ollama import OllamaAdapter
from lsched.daemon import Daemon
from lsched.inventory import from_sim
from lsched.policy import Config
from lsched.spec import JobSpec

SIZES = {"big:14b": 9000, "mid:7b": 4500, "tiny:1b": 1300}
AGENT = str(ROOT / "examples" / "sim_agent.py")


def agent(*args):
    return [sys.executable, AGENT, *map(str, args)]


class ProxyBase(unittest.TestCase):
    VRAM = 16384
    HOLD = 0.0

    def setUp(self):
        self._load_s = fake_ollama.LOAD_S
        fake_ollama.LOAD_S = 0.05
        self.srv, self.url = fake_ollama.start(models=SIZES, capacity_mb=16384,
                                               tok_by_model={"mid:7b": 0.05, "big:14b": 0.02, "tiny:1b": 0.01})
        self.tmp = tempfile.TemporaryDirectory()
        self.home = Path(self.tmp.name)
        from_sim(f"cpus=4,ram=4000,vram={self.VRAM}").save(self.home / "inventory.json")
        self.d = Daemon(self.home, Config(tick_s=0.1, model_ttl_s=600, reconcile_every_s=None),
                        adapter=OllamaAdapter(self.url))
        self.d.set_conflicts([("big:14b", "mid:7b")])
        self.px = self.d.start_proxy(self.url, port=0, sizes=SIZES, hold_s=self.HOLD)
        self.gate = self.d.proxy
        self.results = {}
        self.threads = []

    def tearDown(self):
        self.d.shutdown()
        self.srv.shutdown()
        self.tmp.cleanup()
        fake_ollama.LOAD_S = self._load_s

    # -- client side ---------------------------------------------------------------------------------------
    def post(self, model, cls="service", n=3, opts=None, path="/api/generate", headers=None):
        body = json.dumps({"model": model, "prompt": "hello there", "stream": True,
                           "options": {"num_predict": n, **(opts or {})}})
        conn = http.client.HTTPConnection("127.0.0.1", self.px.port, timeout=30)
        h = {"X-Lsched-Class": cls, **(headers or {})}
        conn.request("POST", path, body, h)
        r = conn.getresponse()
        data = r.read()
        out = {"status": r.status, "end": time.time(), "wait": float(r.getheader("X-Lsched-Wait") or -1),
               "cold": r.getheader("X-Lsched-Cold"), "lines": [json.loads(x) for x in data.decode().splitlines() if x.strip()]}
        conn.close()
        return out

    def spawn(self, key, *a, **kw):
        def run():
            self.results[key] = self.post(*a, **kw)
        t = threading.Thread(target=run, daemon=True)
        t.start()
        self.threads.append(t)

    def join(self, timeout=30):
        for t in self.threads:
            t.join(timeout)

    def get(self, path):
        conn = http.client.HTTPConnection("127.0.0.1", self.px.port, timeout=10)
        conn.request("GET", path)
        r = conn.getresponse()
        return r.status, r.read()


class ProxyBasicsTests(ProxyBase):
    def test_a_streamed_answer_comes_through_with_the_scheduling_headers(self):
        r = self.post("big:14b", "interactive", n=4)
        self.assertEqual(r["status"], 200)
        self.assertEqual(sum(1 for x in r["lines"] if not x.get("done")), 4)
        self.assertTrue(r["lines"][-1]["done"])
        self.assertEqual(r["cold"], "1")                              # first use of the model: a load
        self.assertEqual(self.post("big:14b", "interactive")["cold"], "0")

    def test_other_endpoints_pass_through(self):
        code, body = self.get("/api/tags")
        self.assertEqual(code, 200)
        self.assertEqual({m["name"] for m in json.loads(body)["models"]}, set(SIZES))

    def test_a_bad_class_is_refused(self):
        r = self.post("tiny:1b", "vip")
        self.assertEqual(r["status"], 400)

    def test_the_class_can_come_from_a_client_name(self):
        self.gate.class_map = {"my-chat-app": "interactive"}
        self.post("tiny:1b", cls="", headers={"X-Lsched-Class": "", "User-Agent": "My-Chat-App/1.0"})
        self.assertIn("interactive", {c for c, _ in self.gate.waits})

    def test_status_and_metrics(self):
        self.post("tiny:1b")
        code, body = self.get("/lsched/status")
        st = json.loads(body)
        self.assertEqual(code, 200)
        self.assertEqual(st["counts"]["admitted"], 1)
        self.assertIn("service", st["wait_stats"])
        code, body = self.get("/lsched/metrics")
        self.assertIn(b"lsched_proxy_admitted_total 1", body)
        self.assertIn(b"lsched_gpu_total_mb", body)

    def test_cpu_only_requests_are_not_accounted(self):
        r = self.post("tiny:1b", opts={"num_gpu": 0})
        self.assertEqual(r["status"], 200)
        self.assertEqual(self.gate.counts["passthrough"], 1)
        self.assertEqual(self.gate.counts["admitted"], 0)

    def test_a_size_missing_from_the_calibration_is_estimated_from_the_file_size(self):
        self.gate.sizes.clear()
        self.assertEqual(self.gate.size_of("big:14b"), (9500, True))

    def test_a_model_larger_than_the_card_is_passed_through_not_queued_forever(self):
        self.gate.sizes["big:14b"] = 20000
        self.assertEqual(self.post("big:14b")["status"], 200)
        self.assertEqual(self.gate.counts["passthrough"], 1)


class ProxyAdmissionTests(ProxyBase):
    def test_models_that_share_the_card_run_at_the_same_time(self):
        self.spawn("bg", "mid:7b", "background", n=30)               # 1.5 s
        time.sleep(0.3)
        self.spawn("ia", "tiny:1b", "interactive", n=3)
        self.join()
        self.assertLess(self.results["ia"]["wait"], 0.3)
        self.assertLess(self.results["ia"]["end"], self.results["bg"]["end"])

    def test_a_conflicting_request_waits_for_the_one_in_flight_and_goes_before_the_queued_one(self):
        self.spawn("bg1", "mid:7b", "background", n=30)             # 1.5 s in flight
        time.sleep(0.4)
        self.spawn("ia", "big:14b", "interactive", n=3)
        time.sleep(0.1)
        self.spawn("bg2", "mid:7b", "background", n=3)              # warm, but must not overtake the blocked chat
        self.join()
        r = self.results
        self.assertGreater(r["ia"]["wait"], 0.6)                    # it let the request in flight finish ...
        self.assertLess(r["ia"]["wait"], 3.0)                       # ... and no longer
        self.assertLess(r["ia"]["end"], r["bg2"]["end"])            # the later background request went after it
        self.assertLess(r["bg1"]["end"], r["ia"]["end"])            # nothing was cut off mid-stream
        self.assertTrue(r["bg1"]["lines"][-1]["done"])
        admits = [d for e, _, d in self.events("REQ_ADMIT") if d["class"] == "interactive"]
        self.assertEqual(admits[0]["evicted"], ["mid:7b"])

    def test_overlapping_background_requests_cannot_starve_a_chat_that_needs_their_room(self):
        # Two batch agents on two models that keep each other's gaps covered: the chat's big model needs both
        # of them out, and without calibration nothing marks them as conflicting. It must not wait for the
        # starvation bound (120 s); it gets in as soon as the requests in flight finish.
        self.d.ledger.conflicts.clear()
        self.gate.sizes.update({"mid:7b": 6000, "tiny:1b": 6000, "big:14b": 11000})
        stop = []

        def batch(model, n):
            while not stop:
                self.post(model, "background", n=n)
        ts = [threading.Thread(target=batch, args=a, daemon=True) for a in (("mid:7b", 30), ("tiny:1b", 110))]
        for t in ts:
            t.start()
            time.sleep(0.5)
        time.sleep(0.5)
        r = self.post("big:14b", "interactive", n=3)
        stop.append(1)
        for t in ts:
            t.join(15)
        self.assertEqual(r["status"], 200)
        self.assertLess(r["wait"], 4.0)

    def test_the_evicted_model_is_not_re_admitted_until_the_evicting_request_has_started_answering(self):
        # as on the laptop: the 14B must come up while two batch agents on the evicted 7B keep asking for it
        import fake_ollama
        fake_ollama.LOAD_S = 1.0
        self.d.ledger.conflicts.clear()
        self.d.set_conflicts([("big:14b", "mid:7b", "big:14b")])        # loading big next to a resident mid is refused
        self.gate.sizes.update({"mid:7b": 4500, "big:14b": 9000})
        self.post("mid:7b", "background", n=2)                          # mid resident and idle
        self.spawn("chat", "big:14b", "interactive", n=3)               # evicts mid, then loads for ~1 s
        time.sleep(0.25)
        t0 = time.time()
        r = self.post("mid:7b", "background", n=2)                      # the batch agent asks again at once
        self.assertGreater(r["wait"], 0.5)                              # held until the chat model answered
        self.join()
        self.assertEqual(self.results["chat"]["status"], 200)

    def _size_only_conflict(self, hold, max_wait):
        # as on a machine whose pair is only incompatible by size: nothing in ledger.conflicts
        self.d.ledger.conflicts.clear()
        self.gate.sizes.update({"mid:7b": 9000, "big:14b": 9000})
        self.gate.hold_s, self.gate.max_wait_s = hold, max_wait

    def test_a_held_batch_request_does_not_block_the_chat_that_keeps_it_held(self):
        self._size_only_conflict(hold=6.0, max_wait=100.0)
        self.post("big:14b", "interactive", n=3)
        self.spawn("bg", "mid:7b", "background", n=3)                # held: it would evict the chat model
        time.sleep(0.4)
        r = self.post("big:14b", "interactive", n=3)                 # warm: must go straight in
        self.assertLess(r["wait"], 0.5)
        self.assertEqual(r["cold"], "0")

    def test_the_hold_gives_way_to_the_starvation_bound(self):
        self._size_only_conflict(hold=8.0, max_wait=1.0)
        self.post("big:14b", "interactive", n=3)
        self.spawn("bg", "mid:7b", "background", n=3)
        self.join()
        self.assertGreater(self.results["bg"]["wait"], 0.8)
        self.assertLess(self.results["bg"]["wait"], 4.0)             # not the full 8 s hold

    def events(self, name):
        return [(r["event"], r["job_id"], json.loads(r["detail"])) for r in self.d.store.audit_rows() if r["event"] == name]

    def test_the_hold_keeps_a_recently_used_chat_model_from_being_evicted_for_background_work(self):
        self.gate.hold_s = 1.2
        self.post("big:14b", "interactive", n=3)
        r = self.post("mid:7b", "background", n=3)
        self.assertGreater(r["wait"], 0.8)
        self.assertLess(r["wait"], 3.0)

    def test_without_the_hold_it_is_evicted_at_once(self):
        self.gate.hold_s = 0.0
        self.post("big:14b", "interactive", n=3)
        self.assertLess(self.post("mid:7b", "background", n=3)["wait"], 0.5)

    def test_a_higher_class_is_never_held_by_a_lower_class_model(self):
        self.gate.hold_s = 5.0
        self.post("mid:7b", "background", n=3)
        self.assertLess(self.post("big:14b", "interactive", n=3)["wait"], 0.5)

    def test_a_request_that_waited_too_long_is_served_first(self):
        from lsched.proxy import Request
        old = Request(-1, "background", "mid:7b", 4500, time.time() - 500, False)
        new = Request(-2, "interactive", "big:14b", 9000, time.time(), False)
        self.assertGreater(self.gate._prio(old, time.time()), self.gate._prio(new, time.time()))

    def test_a_client_that_leaves_the_queue_is_forgotten(self):
        self.spawn("bg", "mid:7b", "background", n=40)              # 2 s: the chat below has to wait
        time.sleep(0.3)
        s = socket.create_connection(("127.0.0.1", self.px.port))
        body = json.dumps({"model": "big:14b", "prompt": "x", "options": {"num_predict": 3}}).encode()
        s.sendall(b"POST /api/generate HTTP/1.1\r\nHost: x\r\nX-Lsched-Class: interactive\r\nContent-Length: "
                  + str(len(body)).encode() + b"\r\n\r\n" + body)
        time.sleep(0.5)
        self.assertEqual(len(self.gate.waiting), 1)
        s.close()
        end = time.time() + 5
        while self.gate.waiting and time.time() < end:
            time.sleep(0.1)
        self.assertEqual(self.gate.waiting, [])
        self.assertEqual(self.gate.counts["abandoned"], 1)
        self.join()

    def test_a_client_that_leaves_mid_stream_releases_the_model(self):
        conn = http.client.HTTPConnection("127.0.0.1", self.px.port, timeout=10)
        conn.request("POST", "/api/generate", json.dumps({"model": "big:14b", "prompt": "hi", "stream": True,
                                                         "options": {"num_predict": 300}}), {"X-Lsched-Class": "interactive"})
        resp = conn.getresponse()
        resp.fp.readline()
        self.assertEqual(len(self.gate.inflight), 1)
        resp.close()
        conn.close()
        end = time.time() + 5
        while self.gate.inflight and time.time() < end:
            time.sleep(0.1)
        self.assertEqual(self.gate.inflight, {})
        self.assertEqual(self.d.ledger.models[0]["big:14b"]["refs"], 0)

    def test_a_request_queued_too_long_gets_a_retry_later(self):
        self.gate.max_queue_s = 0.5
        self.spawn("bg", "mid:7b", "background", n=40)
        time.sleep(0.3)
        r = self.post("big:14b", "interactive", n=3)
        self.assertEqual(r["status"], 503)
        self.assertEqual(self.gate.counts["timeouts"], 1)
        self.join()


class ProxyJobInteractionTests(ProxyBase):
    def test_a_preemptible_background_job_holding_a_conflicting_model_is_asked_to_yield(self):
        stop = threading.Event()

        def ticker():
            while not stop.is_set():
                self.d.tick()
                time.sleep(0.1)
        bg = self.d.store.submit(JobSpec(
            name="bg", command=agent("--steps", 40, "--step-s", 0.1, "--load-s", 0.1, "--ckpt-every", 100),
            cls="background", model="mid:7b", model_vram_mb=4500, vram_mb=100))
        t = threading.Thread(target=ticker, daemon=True)
        t.start()
        try:
            end = time.time() + 10
            while self.d.store.get(bg).progress < 0.1 and time.time() < end:
                time.sleep(0.1)
            r = self.post("big:14b", "interactive", n=3)
            self.assertEqual(r["status"], 200)
            self.assertLess(r["wait"], 8.0)
            pre = [json.loads(x["detail"]) for x in self.d.store.audit_rows() if x["event"] == "PREEMPT" and x["job_id"] == bg]
            self.assertTrue(pre and str(pre[0]["for_job"]).startswith("request:interactive"), pre)
            end = time.time() + 30
            while self.d.store.get(bg).state != "COMPLETED" and time.time() < end:
                time.sleep(0.2)
            self.assertEqual(self.d.store.get(bg).state, "COMPLETED")        # it went back to work afterwards
        finally:
            stop.set()
            t.join(5)

    def test_a_non_preemptible_job_is_waited_for_not_killed(self):
        stop = threading.Event()

        def ticker():
            while not stop.is_set():
                self.d.tick()
                time.sleep(0.1)
        job = self.d.store.submit(JobSpec(
            name="svc", command=agent("--steps", 15, "--step-s", 0.1, "--load-s", 0.1),
            cls="service", model="mid:7b", model_vram_mb=4500, vram_mb=100))
        t = threading.Thread(target=ticker, daemon=True)
        t.start()
        try:
            end = time.time() + 10
            while self.d.store.get(job).state != "RUNNING" and time.time() < end:
                time.sleep(0.1)
            r = self.post("big:14b", "service", n=3)                          # same class: no preemption
            self.assertEqual(r["status"], 200)
            self.assertEqual(self.d.store.get(job).state, "COMPLETED")
            self.assertEqual([x for x in self.d.store.audit_rows() if x["event"] == "PREEMPT"], [])
        finally:
            stop.set()
            t.join(5)


if __name__ == "__main__":
    unittest.main()
