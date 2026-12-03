"""Run the fake Ollama as its own process (so a test can stop and start it): python3 fake_ollama_main.py PORT PIDFILE"""
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fake_ollama

port, pidfile = int(sys.argv[1]), sys.argv[2]
models = json.loads(os.environ.get("FAKE_MODELS", '{"big": 9000, "mid": 4500, "small": 1300}'))
srv, url = fake_ollama.start(models=models, capacity_mb=16384, port=port)
open(pidfile, "w").write(str(os.getpid()))
while True:
    time.sleep(3600)
