import subprocess
import time
import urllib.request
import json
import sys

def main():
    print("Starting uvicorn server in subprocess...")
    proc = subprocess.Popen(
        [sys.executable, "-u", "run.py"],
        cwd=r"c:\Users\BHUVANA SRI\OneDrive\Desktop\Hcl_ai_hackathon\enterprise-doc-qa",
    )

    try:
        # Wait up to 15 seconds for server to come up
        for attempt in range(15):
            time.sleep(1)
            try:
                with urllib.request.urlopen("http://127.0.0.1:8000/health", timeout=2) as resp:
                    if resp.status == 200:
                        data = json.loads(resp.read().decode())
                        print(f"   [SUCCESS] Connected on attempt {attempt+1}! Health data: {data}")
                        break
            except Exception:
                pass
        else:
            raise RuntimeError("Server failed to respond within 15 seconds")

        # Test 2: GET / (Web UI)
        print("2. Probing GET http://127.0.0.1:8000/ (Web UI) ...")
        with urllib.request.urlopen("http://127.0.0.1:8000/", timeout=5) as resp:
            html = resp.read().decode()
            print(f"   [SUCCESS] Web UI loaded (HTTP {resp.status}): {len(html)} bytes.")
            assert "Enterprise Doc Q&A Assistant" in html

        # Test 3: POST /ask
        print("3. Probing POST http://127.0.0.1:8000/ask ...")
        req = urllib.request.Request(
            "http://127.0.0.1:8000/ask",
            data=json.dumps({"question": "What is the refund policy?"}).encode(),
            headers={"Content-Type": "application/json"}
        )
        with urllib.request.urlopen(req, timeout=5) as resp:
            res_data = json.loads(resp.read().decode())
            print(f"   [SUCCESS] /ask answered (HTTP {resp.status}): confidence={res_data.get('confidence')}, citations={len(res_data.get('citations', []))}")

        print("\n>>> ALL SMOKE TESTS PASSED! SERVER IS 100% OPERATIONAL. <<<")

    finally:
        print("Terminating server subprocess...")
        proc.terminate()
        try:
            proc.wait(timeout=3)
        except Exception:
            proc.kill()
        print("Server shutdown cleanly.")

if __name__ == "__main__":
    main()
