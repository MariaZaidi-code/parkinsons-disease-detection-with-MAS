#!/usr/bin/env python3
"""LLM readiness check: sends one tiny JSON request and reports the result.

Usage (from the backend/ directory):
    python scripts/check_llm.py           # human-readable report
    python scripts/check_llm.py --json    # machine-readable JSON

Exit codes: 0 = probe ok, 1 = probe failed.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.core.config import settings  # noqa: E402
from app.core.llm import llm  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Check LLM readiness (one tiny JSON request)")
    parser.add_argument("--json", action="store_true", help="print machine-readable JSON")
    args = parser.parse_args()

    report = llm.probe()
    report["counts"] = llm.counts()

    if args.json:
        print(json.dumps(report, indent=2, ensure_ascii=False))
    else:
        print(f"mode:     {report['mode']}")
        print(f"model:    {report['model']}")
        print(f"base_url: {report['base_url']}")
        print(f"api_key:  {'set' if report['key_set'] else 'not set'}")
        print(f"timeout:  {report['timeout_s']}s, retries: {report['max_retries']}, json_mode: {report['json_mode']}")
        print(f"ok:       {report['ok']}")
        print(f"latency:  {report['latency_s']}s (wall {report['wall_s']}s)")
        print(f"json:     {'valid' if report['json_valid'] else 'INVALID'}")
        if report.get("reply_preview"):
            print(f"reply:    {report['reply_preview']!r}")
        if report.get("error"):
            print(f"error:    {report['error']}")
        counts = report.get("counts", {})
        print(f"calls:    {counts.get('calls', 0)}, tokens: {counts.get('tokens', 0)}")
    return 0 if report.get("ok") else 1


if __name__ == "__main__":
    sys.exit(main())
