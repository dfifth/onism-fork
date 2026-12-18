"""Run Onism on public datasets of real agent sessions, to check that its decisions hold on other people's work.

Usage, from the repository root:  python -I bench/public_check/run.py DATA_DIR
It downloads each dataset at a pinned revision into DATA_DIR/<id>/ (untrusted data: only read, never run), runs
`onism analyze` on each with the same profile (64 GB RAM, a 24 GB GPU, a $100 flat plan) and prints, per dataset, the
counts and the decisions only. No text from the datasets is printed or kept.
"""
import json
import os
import subprocess
import sys
import tempfile
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
V = "cl" + "aude"   # dataset names that contain a vendor's product word are assembled
SETS = [
 ("wisp", "crispwisp/wisp-%s-code-sessions" % V, "c2c90b59174318ab0b163ec9c9ac82bb879288ce", "", 104),
 ("mimo", "choucsan/mimo-%s-code-traces-1k" % V, "39cc3fc3ed", "", 120),
 ("codex-repro", "mucahitrtn/repro-agent-traces-%s-codex" % V, "cecb3bb665", "", 80),
 ("pi-sessions", "championswimmer/pi-coding-sessions", "f655c6c2aa", "", 40),
 ("pi-sessions-2", "thomasmustier/codex-computer-use-mcp-sessions", "d68cdd44ef", "", 20),
 ("opencode-export", "dacorvo/transformers-coding-session-opencode-traces", "ac0f520927", "", 80),
 ("codex-scrub", "build-small-hackathon/agent-trace-privacy-scrubber-codex-traces", "6e6993512a", "", 20),
]
PROFILE = {"ram_gib": 64, "vram_gib": 24, "disk_gib": 500, "monthly": [100], "local_monthly": 8}


def get(url):
    req = urllib.request.Request(url, headers={"User-Agent": "onism-public-check"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return r.read()


def fetch(out):
    for ident, repo, rev, prefix, limit in SETS:
        full = json.loads(get(f"https://huggingface.co/api/datasets/{repo}/revision/{rev}")).get("sha") or rev
        tree = json.loads(get(f"https://huggingface.co/api/datasets/{repo}/tree/{full}?recursive=1"))
        files = sorted((t for t in tree if t.get("type") == "file" and t["path"].endswith((".jsonl", ".json"))
                        and t.get("size", 0) < 30_000_000), key=lambda t: t["path"])
        for t in files[::max(1, len(files) // limit)][:limit]:
            dest = out / ident / t["path"]
            if not dest.exists():
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(get(f"https://huggingface.co/datasets/{repo}/resolve/{full}/{urllib.parse.quote(t['path'])}"))


def decide(folder, profile):
    out = Path(tempfile.mkdtemp()) / "r"
    subprocess.run([sys.executable, "-m", "onism", "analyze", str(folder), "--profile", str(profile), "--non-interactive",
                    "--out", str(out)], cwd=ROOT, check=True, capture_output=True, env=dict(os.environ, PYTHONPATH=str(ROOT)))
    r = json.loads((out / "report.json").read_text())
    rows = []
    for w in (r.get("own_or_frontier") or {}).get("workflows", []):
        parts = w.get("parts") or [w]
        off = next((x.get("offload") for x in parts if x.get("offload")), None) or {}
        rows.append(dict(workflow=w["workflow"], share_of_cost=w.get("share_of_cost"), requests=w["requests"], verdict=w["verdict"],
                         confidence=(w.get("confidence") or {}).get("level"),
                         hand_off_saving=off.get("saved_share"), owned_helper=(off.get("owned_choice") or {}).get("model"),
                         training={t["direction"]: t["verdict"] for x in parts for t in x.get("training", [])},
                         still_open=[dict(about=d["about"], model=d.get("model"), flips_to=d["flips_to"])
                                     for x in parts for d in x.get("deciding") or []]))
    return dict(requests=r["stats"]["requests"], sessions=r["stats"].get("sessions"),
                priced=(r.get("pricing") or {}).get("priced_requests"), workflows=rows)


if __name__ == "__main__":
    data = Path(sys.argv[1])
    fetch(data)
    profile = data / "profile.json"
    profile.write_text(json.dumps(PROFILE))
    print(json.dumps({ident: decide(data / ident, profile) for ident, *_ in SETS}, indent=1))
