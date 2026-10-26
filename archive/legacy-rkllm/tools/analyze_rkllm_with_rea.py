"""Keep one REA/Ghidra session open and save queued native-analysis evidence.

Write requests/<label>.json with {"tool": "analyze_function", "arguments":
{"procedure": "rknn_llm_build"}}. Create STOP in that directory to export
Evidence and close the session. This runner uses only Python's standard library.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import queue
import subprocess
import threading
import time


class MCPClient:
    def __init__(self, executable, env, output):
        self.stderr = (output / "server-stderr.log").open("x")
        self.events = (output / "server-events.jsonl").open("x")
        self.process = subprocess.Popen(
            [str(executable), "mcp"], stdin=subprocess.PIPE,
            stdout=subprocess.PIPE, stderr=self.stderr, text=True,
            encoding="utf-8", env=env, start_new_session=True,
        )
        self.messages = queue.Queue()
        self.next_id = 0
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self):
        try:
            for line in self.process.stdout:
                self.messages.put(json.loads(line))
        except Exception as exc:
            self.messages.put(exc)
        finally:
            self.messages.put(EOFError("REA server closed stdout"))

    def send(self, message):
        self.process.stdin.write(json.dumps(message) + "\n")
        self.process.stdin.flush()

    def request(self, method, params, timeout=1200):
        self.next_id += 1
        request_id = self.next_id
        self.send({"jsonrpc": "2.0", "id": request_id,
                   "method": method, "params": params})
        deadline = time.monotonic() + timeout
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(f"REA {method} exceeded {timeout}s")
            try:
                message = self.messages.get(timeout=min(remaining, 30))
            except queue.Empty:
                print(json.dumps({"waiting": method, "request_id": request_id}), flush=True)
                continue
            if isinstance(message, Exception):
                raise message
            if message.get("id") == request_id and "method" not in message:
                if "error" in message:
                    raise RuntimeError(json.dumps(message["error"]))
                return message
            if "method" in message and "id" in message:
                if message["method"] == "roots/list":
                    self.send({"jsonrpc": "2.0", "id": message["id"],
                               "result": {"roots": []}})
                else:
                    self.send({"jsonrpc": "2.0", "id": message["id"],
                               "error": {"code": -32601, "message": "Method not supported"}})
            self.events.write(json.dumps(message) + "\n")
            self.events.flush()

    def stop(self):
        if self.process.poll() is None:
            self.process.stdin.close()
            try:
                self.process.wait(timeout=20)
            except subprocess.TimeoutExpired:
                self.process.terminate()
                try:
                    self.process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    self.process.kill()
                    self.process.wait()
        self.stderr.close()
        self.events.close()


def save(path, data):
    with path.open("x") as stream:
        json.dump(data, stream, ensure_ascii=False, indent=2)
        stream.write("\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rea", type=Path, required=True)
    parser.add_argument("--ghidra", type=Path, required=True)
    parser.add_argument("--target", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--requests", type=Path, required=True)
    parser.add_argument("--idle-timeout", type=float, default=1800)
    args = parser.parse_args()
    target = args.target.resolve(strict=True)
    output = args.output.resolve()
    requests = args.requests.resolve()
    output.mkdir(parents=True, exist_ok=True)
    requests.mkdir(parents=True, exist_ok=True)
    save(output / "identity.json", {
        "target": str(target), "target_sha256": hashlib.sha256(target.read_bytes()).hexdigest(),
        "rea": str(args.rea.resolve(strict=True)),
        "ghidra": str(args.ghidra.resolve(strict=True)),
        "started_at": datetime.now(timezone.utc).isoformat(),
        "target_executed": False,
    })
    env = dict(os.environ, GHIDRA_INSTALL_DIR=str(args.ghidra.resolve()))
    client = MCPClient(args.rea.resolve(), env, output)
    opened = False
    try:
        save(output / "initialize.json", client.request("initialize", {
            "protocolVersion": "2024-11-05", "capabilities": {},
            "clientInfo": {"name": "rkllm-native-research", "version": "0.1"},
        }))
        client.send({"jsonrpc": "2.0", "method": "notifications/initialized"})
        tools = client.request("tools/list", {})
        save(output / "tools.json", tools)
        names = {tool["name"] for tool in tools["result"]["tools"]}
        result = client.request("tools/call", {"name": "open_binary", "arguments": {
            "path": str(target), "provider_id": "ghidra",
        }})
        save(output / "open.json", result)
        if result["result"].get("isError"):
            raise RuntimeError("open_binary failed; see open.json")
        opened = True
        done = set()
        active_at = time.monotonic()
        print(json.dumps({"session_open": str(target)}), flush=True)
        while True:
            for path in sorted(requests.glob("*.json")):
                if path.name in done:
                    continue
                job = json.loads(path.read_text())
                if job["tool"] not in names:
                    raise ValueError(f"Tool not advertised: {job['tool']}")
                save(output / (path.stem + ".request.json"), job)
                print(json.dumps({"running": path.stem, "tool": job["tool"]}), flush=True)
                start = time.monotonic()
                result = client.request("tools/call", {
                    "name": job["tool"], "arguments": job.get("arguments", {}),
                })
                save(output / (path.stem + ".json"), result)
                done.add(path.name)
                active_at = time.monotonic()
                print(json.dumps({"completed": path.stem,
                                  "seconds": round(active_at - start, 3),
                                  "isError": result["result"].get("isError", False)}), flush=True)
            if (requests / "STOP").exists() or time.monotonic() - active_at > args.idle_timeout:
                break
            time.sleep(0.25)
    finally:
        cleanup_errors = []
        try:
            if opened:
                for label, tool, arguments in [
                    ("evidence-export", "export_evidence_bundle", {"path": str(output / "evidence.json")}),
                    ("close", "close_binary", {"snapshot_path": str(output / "snapshot.json")}),
                ]:
                    try:
                        result = client.request(
                            "tools/call", {"name": tool, "arguments": arguments})
                        save(output / (label + ".json"), result)
                        if result["result"].get("isError"):
                            raise RuntimeError(f"{tool} returned an error; see {label}.json")
                    except Exception as exc:
                        cleanup_errors.append({"operation": label, "error": str(exc)})
                        print(json.dumps({"cleanup_error": label, "error": str(exc)}), flush=True)
        finally:
            client.stop()
        print(json.dumps({"server_stopped": client.process.poll() is not None,
                          "close_attempted": opened,
                          "cleanup_errors": cleanup_errors}), flush=True)


if __name__ == "__main__":
    main()
