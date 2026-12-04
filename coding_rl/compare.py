"""CLI: Compare base vs RL evaluation reports and optionally generate Section 17 plots.

Example:
    python -m coding_rl.compare --models base rlhf --split test
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from analysis.plots import generate_all_plots, load_training_metrics
from evaluation.evaluator import compare_reports


def _resolve_report_path(model_ref: str, split: str) -> Path:
    p = Path(model_ref)
    if p.is_file():
        return p
    if p.is_dir() and (p / f"eval_{split}.json").exists():
        return p / f"eval_{split}.json"
    safe = model_ref.replace("/", "_")
    aliases = {
        "rlhf": Path("runs/eval") / f"runs_ppo_best__{split}.json",
    }
    if model_ref in aliases and aliases[model_ref].exists():
        return aliases[model_ref]
    return Path("runs/eval") / f"{safe}__{split}.json"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Compare evaluation reports across models.")
    parser.add_argument("--models", nargs="+", required=True, help="Report paths or labels (e.g. base rlhf)")
    parser.add_argument("--split", default="test")
    parser.add_argument("--metrics", type=Path, default=Path("runs/ppo/training_metrics.jsonl"))
    parser.add_argument("--plots-dir", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)

    reports = []
    for m in args.models:
        rp = _resolve_report_path(m, args.split)
        if not rp.exists():
            raise FileNotFoundError(f"Evaluation report not found for '{m}': {rp}")
        reports.append(json.loads(rp.read_text(encoding="utf-8")))

    comparison = compare_reports(reports)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(comparison, indent=2) + "\n", encoding="utf-8")

    if args.plots_dir is not None and len(reports) >= 2:
        t_metrics = load_training_metrics(args.metrics)
        plot_paths = generate_all_plots(
            base_report=reports[0],
            rl_report=reports[-1],
            training_metrics=t_metrics,
            out_dir=args.plots_dir,
        )
        comparison["generated_plots"] = [str(p) for p in plot_paths]

    print(json.dumps(comparison, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
