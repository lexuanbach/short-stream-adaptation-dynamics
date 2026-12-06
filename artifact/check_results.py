"""Read-only verifier for the authoritative result directories listed in AUTHORITATIVE.json."""
import json
import sys
from pathlib import Path

from dynabench.cli import verify

root = Path(__file__).resolve().parent
listing = json.loads((root / "AUTHORITATIVE.json").read_text())
ok = True
for entry in listing["directories"]:
    report = verify(root / entry)
    ok = ok and report["ok"]
    print(json.dumps({"directory": entry, "ok": report["ok"], "checks": len(report["checks"])}))
sys.exit(0 if ok else 1)
