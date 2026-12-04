"""CLI: Analyze failure categories for an evaluated run or checkpoint.

Example:
    python -m coding_rl.analyze_failures --run runs/ppo/best
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from evaluation.evaluator import analyze_failures


def _find_report(run_arg: str, split: str) -> Path:
    p = Path(run_arg)
    if p.is_file():
        return p
    if p.is_dir() and (p / f"eval_{split}.json").exists():
        return p / f"eval_{split}.json"
    safe = run_arg.replace("/", "_")
    return Path("runs/eval") / f"{safe}__{split}.json"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Analyze failure distribution of an evaluation run.")
    parser.add_argument("--run", required=True, help="Path to eval JSON or run/checkpoint name")
    parser.add_argument("--split", default="test")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)

    report_path = _find_report(args.run, args.split)
    if not report_path.exists():
        raise FileNotFoundError(f"Evaluation report not found: {report_path}")

    report = json.loads(report_path.read_text(encoding="utf-8"))
    analysis = analyze_failures(report)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(analysis, indent=2) + "\n", encoding="utf-8")

    print(json.dumps(analysis, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
