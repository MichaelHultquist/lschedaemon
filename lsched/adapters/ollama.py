"""Ollama adapter (stdlib only).

Gives the scheduler three things it cannot get from nvidia-smi under WSL2/WDDM:
  * unload(model)  - make "evicted from the ledger" mean "really out of VRAM"
  * ps()           - per-model VRAM as reported by Ollama itself (size_vram)
  * token counts   - via the generate response (used by examples/ollama_agent.py)
"""
from __future__ import annotations

import json
import os
import subprocess
import urllib.error
import urllib.request
from typing import Optional


class OllamaError(Exception):
    pass


class OllamaAdapter:
    def __init__(self, base_url: str = "http://localhost:11434", timeout: float = 10.0):
        if "://" not in base_url:
            base_url = "http://" + base_url
        self.base = base_url.rstrip("/")
        self.timeout = timeout

    # -- plumbing --------------------------------------------------------
    def _call(self, path: str, payload: Optional[dict] = None, timeout: Optional[float] = None) -> dict:
        data = None if payload is None else json.dumps(payload).encode()
        req = urllib.request.Request(
            self.base + path, data=data, headers={"Content-Type": "application/json"},
            method="GET" if payload is None else "POST")
        try:
            with urllib.request.urlopen(req, timeout=timeout or self.timeout) as r:
                body = r.read().decode()
        except (urllib.error.URLError, OSError) as e:
            raise OllamaError(f"{path}: {e}") from e
        lines = [json.loads(l) for l in body.splitlines() if l.strip()]
        return lines[-1] if lines else {}

    # -- queries -----------------------------------------------------------
    def version(self) -> str:
        return self._call("/api/version").get("version", "?")

    def tags(self) -> list:
        """Installed models: [{'name', 'size' (bytes), ...}]"""
        return self._call("/api/tags").get("models", [])

    def ps(self) -> list:
        """Models currently loaded: [{'name', 'size', 'size_vram', ...}] (bytes)"""
        return self._call("/api/ps").get("models", [])

    def loaded_mb(self) -> dict:
        """{model: VRAM MB}. A model running entirely on the CPU (size_vram 0, e.g. started with num_gpu 0) uses no
        VRAM, so it is left out: the ledger tracks the GPU, and a phantom entry would be charged the per-model overhead."""
        return {m["name"]: round(m.get("size_vram", 0) / 1048576) for m in self.ps() if m.get("size_vram", 0) > 0}

    def partial_offload(self, threshold: float = 0.95) -> dict:
        """{model: percent_on_gpu} for loaded models that spilled onto the CPU.
        This is a performance cliff (often 5-10x slower), so it is worth surfacing."""
        out = {}
        for m in self.ps():
            size, vram = m.get("size", 0), m.get("size_vram", 0)
            if size and vram < size * threshold:
                out[m["name"]] = round(100.0 * vram / size)
        return out

    # -- control -----------------------------------------------------------
    def unload(self, model: str) -> None:
        self._call("/api/generate", {"model": model, "keep_alive": 0, "stream": False}, timeout=30)

    def load(self, model: str, num_ctx: Optional[int] = None, keep_alive="5m",
             timeout: float = 300, options: Optional[dict] = None) -> dict:
        body = {"model": model, "keep_alive": keep_alive, "stream": False}
        opts = dict(options or {})
        if num_ctx:
            opts["num_ctx"] = num_ctx
        if opts:
            body["options"] = opts
        return self._call("/api/generate", body, timeout=timeout)

    def generate(self, model: str, prompt: str, num_predict: int = 16, num_ctx: Optional[int] = None,
                 keep_alive: str = "5m", timeout: float = 300) -> dict:
        opts = {"num_predict": num_predict, "temperature": 0}
        if num_ctx:
            opts["num_ctx"] = num_ctx
        return self._call("/api/generate", {"model": model, "prompt": prompt, "stream": False,
                                            "keep_alive": keep_alive, "options": opts}, timeout=timeout)

    def open_stream(self, model: str, prompt: str, options: dict, keep_alive: str = "5m",
                    timeout: float = 600):
        """Return an open HTTP response yielding one JSON object per line."""
        body = json.dumps({"model": model, "prompt": prompt, "stream": True,
                           "keep_alive": keep_alive, "options": options}).encode()
        req = urllib.request.Request(self.base + "/api/generate", data=body,
                                     headers={"Content-Type": "application/json"}, method="POST")
        try:
            return urllib.request.urlopen(req, timeout=timeout)
        except (urllib.error.URLError, OSError) as e:
            raise OllamaError(f"/api/generate: {e}") from e

    # -- discovery -----------------------------------------------------------
    @staticmethod
    def candidates() -> list:
        out = []
        env = os.environ.get("OLLAMA_HOST")
        if env:
            out.append(env if "://" in env else "http://" + env)
        out += ["http://localhost:11434", "http://127.0.0.1:11434"]
        try:   # WSL2 (NAT mode): the Windows host is the default gateway / DNS server
            r = subprocess.run(["ip", "route", "show", "default"], capture_output=True, text=True, timeout=3)
            parts = r.stdout.split()
            if "via" in parts:
                out.append(f"http://{parts[parts.index('via') + 1]}:11434")
        except (OSError, subprocess.SubprocessError):
            pass
        try:
            for line in open("/etc/resolv.conf"):
                if line.startswith("nameserver"):
                    out.append(f"http://{line.split()[1]}:11434")
        except OSError:
            pass
        out.append("http://host.docker.internal:11434")
        seen, uniq = set(), []
        for c in out:
            if c not in seen:
                seen.add(c)
                uniq.append(c)
        return uniq

    @classmethod
    def discover(cls, extra: Optional[list] = None) -> tuple:
        """Return (adapter or None, [(url, error-or-version), ...])."""
        tried = []
        for url in (extra or []) + cls.candidates():
            a = cls(url, timeout=3)
            try:
                tried.append((url, "ok " + a.version()))
                a.timeout = 10.0
                return a, tried
            except OllamaError as e:
                tried[-1:] = [(url, str(e)[:90])]
        return None, tried
