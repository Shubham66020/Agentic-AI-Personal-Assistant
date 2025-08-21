import requests
import subprocess
import time

def test_health():
    # Start server
    proc = subprocess.Popen(["uvicorn", "src.app.main:app", "--port", "8001"])
    try:
        time.sleep(2)
        r = requests.get("http://localhost:8001/v1/health", timeout=10)
        assert r.status_code == 200
        assert r.json().get("status") == "ok"
    finally:
        proc.terminate()