"""One-off (2026-12-04, main session): which model names the gateway accepts. One tiny streaming request per name
("Reply with the single letter T."); prints per name: http status, the model name the reply reports, the first
characters of the reply, credits, seconds, or the (masked) error. The key is read from the key file and never printed.
Nothing is stored. usage (container): probe_models.py KEY_FILE NAME [NAME ...]"""
import json
import sys
import time
import urllib.error
import urllib.request
import re

URL = "https://copilot.tencent.com/v2/chat/completions"
MASK = re.compile(r"(ck_|sk-)[A-Za-z0-9._-]{12,}")


def mask(t):
    return MASK.sub("[MASKED]", t or "")


def send(key, body, timeout=90.0):
    out = {"http": None, "content": "", "model": None, "usage": None, "error": None}
    req = urllib.request.Request(URL, data=json.dumps(body).encode("utf-8"), method="POST", headers={
        "Authorization": "Bearer " + key, "Content-Type": "application/json", "Accept": "text/event-stream",
        "User-Agent": "api-client/1.0"})
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            out["http"] = resp.status
            for raw in resp:
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data:"):
                    if line and out["error"] is None and line.startswith("{"):
                        out["error"] = mask(line)[:200]
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                try:
                    obj = json.loads(data)
                except ValueError:
                    continue
                if obj.get("model") and not out["model"]:
                    out["model"] = obj["model"]
                if obj.get("usage"):
                    out["usage"] = obj["usage"]
                if obj.get("error") and out["error"] is None:
                    out["error"] = mask(json.dumps(obj["error"]))[:200]
                for ch in obj.get("choices") or []:
                    out["content"] += (ch.get("delta") or {}).get("content") or ""
    except urllib.error.HTTPError as e:
        out["http"] = e.code
        out["error"] = mask(e.read().decode("utf-8", "replace"))[:200]
    except Exception as e:
        out["error"] = "%s: %s" % (type(e).__name__, mask(str(e))[:160])
    out["seconds"] = round(time.time() - t0, 1)
    return out


key_file, names = sys.argv[1], sys.argv[2:]
with open(key_file, "r", encoding="utf-8") as f:
    key = f.read().strip()
for name in names:
    body = {"model": name, "stream": True, "max_tokens": 1024,
            "messages": [{"role": "user", "content": "Reply with the single letter T."}]}
    r = send(key, body)
    u = r["usage"] or {}
    print("%-28s http %s | model %s | reply %r | credit %s | thinking %s | %.1fs | %s" % (
        name, r["http"], r["model"], mask(r["content"]).strip()[:24], u.get("credit"), u.get("completion_thinking_tokens"),
        r["seconds"], r["error"] or ""))
    sys.stdout.flush()
