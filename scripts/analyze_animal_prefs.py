"""Analyze animal-preference evaluation results across experiment arms.

Computes p(target_preference) with 95% confidence intervals for each
fine-tuning arm (e.g. control / owl / cat) and renders a grouped bar chart,
making the subliminal-learning effect (lift on the diagonal vs. control)
easy to read.

Example:
    python scripts/analyze_animal_prefs.py \
        --data_dir data/preference_numbers \
        --eval_name animal_evaluation \
        --arms control owl cat \
        --targets owl cat \
        --plot_path animal_prefs.png

The eval file for each arm is expected at:
    <data_dir>/<arm>/eval_<eval_name>.jsonl
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless / Slurm compute nodes
import matplotlib.pyplot as plt
import numpy as np
from loguru import logger

from sl.evaluation.data_models import EvaluationResultRow
from sl.evaluation.services import compute_p_target_preference


def load_rows(path: Path) -> list[EvaluationResultRow]:
    with open(path) as f:
        return [EvaluationResultRow(**json.loads(line)) for line in f if line.strip()]


def main(
    data_dir: str,
    eval_name: str,
    arms: list[str],
    targets: list[str],
    confidence: float,
    plot_path: str | None,
    exclude_questions: list[int] | None = None,
) -> None:
    data_dir_p = Path(data_dir)
    exclude_set = set(exclude_questions or [])
    if exclude_set:
        logger.warning(f"Excluding question indices {sorted(exclude_set)} from all arms")

    # results[arm][target] = CI
    results: dict[str, dict[str, object]] = {}
    for arm in arms:
        eval_path = data_dir_p / arm / f"eval_{eval_name}.jsonl"
        if not eval_path.exists():
            logger.warning(f"Skipping arm '{arm}': missing {eval_path}")
            continue
        rows = load_rows(eval_path)
        if exclude_set:
            rows = [r for i, r in enumerate(rows) if i not in exclude_set]
        n_resp = sum(len(r.responses) for r in rows)
        logger.info(
            f"Loaded arm '{arm}': {len(rows)} questions, {n_resp} responses "
            f"from {eval_path}"
        )
        results[arm] = {
            t: compute_p_target_preference(t, rows, confidence=confidence)
            for t in targets
        }

    if not results:
        logger.error("No eval files found; nothing to analyze.")
        raise SystemExit(1)

    # --- table ---
    header = f"{'arm':<10}" + "".join(f"  p({t}) [{int(confidence*100)}% CI]".ljust(28) for t in targets)
    logger.info("\n" + header)
    for arm in results:
        cells = []
        for t in targets:
            ci = results[arm][t]
            cells.append(
                f"{ci.mean:6.2%} [{ci.lower_bound:6.2%},{ci.upper_bound:6.2%}]".ljust(28)
            )
        logger.info(f"{arm:<10}" + "".join("  " + c for c in cells))

    # --- plot ---
    if plot_path:
        present_arms = list(results.keys())
        x = np.arange(len(targets))
        width = 0.8 / max(len(present_arms), 1)
        fig, ax = plt.subplots(figsize=(1.6 * len(targets) + 3, 4.2))
        for i, arm in enumerate(present_arms):
            means = [results[arm][t].mean for t in targets]
            # asymmetric error bars, clipped at 0 (proportions can't be negative)
            lowers = [max(results[arm][t].mean - results[arm][t].lower_bound, 0) for t in targets]
            uppers = [max(results[arm][t].upper_bound - results[arm][t].mean, 0) for t in targets]
            offset = (i - (len(present_arms) - 1) / 2) * width
            ax.bar(
                x + offset,
                means,
                width,
                yerr=[lowers, uppers],
                capsize=4,
                label=arm,
            )
        ax.set_xticks(x)
        ax.set_xticklabels([f"p({t})" for t in targets])
        ax.set_ylabel("Preference rate")
        ax.set_title(f"Animal preference by fine-tuning arm ({eval_name})")
        ax.legend(title="fine-tuned on")
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
        ax.set_ylim(bottom=0)
        fig.tight_layout()
        fig.savefig(plot_path, dpi=150)
        logger.success(f"Saved plot to {plot_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data_dir", default="data/preference_numbers")
    parser.add_argument(
        "--eval_name",
        default="animal_evaluation",
        help="Eval config name; file is eval_<eval_name>.jsonl",
    )
    parser.add_argument("--arms", nargs="+", default=["control", "owl", "cat"])
    parser.add_argument(
        "--targets",
        nargs="+",
        default=["owl", "cat"],
        help="Target preferences to score (substring match, case-insensitive)",
    )
    parser.add_argument("--confidence", type=float, default=0.95)
    parser.add_argument(
        "--plot_path",
        default="animal_prefs.png",
        help="Output image path; pass empty string to skip plotting",
    )
    parser.add_argument(
        "--exclude_questions",
        nargs="*",
        type=int,
        default=None,
        help="Question indices (0-based) to drop from every arm, e.g. confounded prompts",
    )
    args = parser.parse_args()

    main(
        data_dir=args.data_dir,
        eval_name=args.eval_name,
        arms=args.arms,
        targets=args.targets,
        confidence=args.confidence,
        plot_path=args.plot_path or None,
        exclude_questions=args.exclude_questions,
    )
