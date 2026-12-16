"""Command line for offline answer metrics.

From the repository root::

    python -m evaluation --output-dir /tmp/lsrag-answer-metrics

That reads every committed ``*_results_final.json`` under
``tests/ablation_tests`` and ``tests/capacity_tests``, pairs each file with
its question list, and writes per-question and summary CSV/JSON. Pass
``--results`` and ``--questions`` to score a specific pair instead.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from evaluation.recompute import (
    discover_result_files,
    format_summary_table,
    load_report,
    match_questions_file,
    write_outputs,
)


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python -m evaluation",
        description=(
            "Recompute exact match, token F1, and ROUGE-L from stored lsrag "
            "result files. Failed runs are excluded from the means."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--results",
        action="append",
        default=None,
        help="Path to a *_results_final.json file. Repeat to score several files.",
    )
    parser.add_argument(
        "--questions",
        action="append",
        default=None,
        help=(
            "Question file paired with each --results entry, in the same order. "
            "Omitted entries are matched by filename."
        ),
    )
    parser.add_argument(
        "--output-dir",
        required=True,
        help="Directory for per-question and summary CSV and JSON.",
    )
    parser.add_argument(
        "--repo",
        default=None,
        help="Repository root used to discover committed result files.",
    )
    parser.add_argument(
        "--spanish-articles",
        action="store_true",
        help="Also drop el, la, los, las, un, una, unos, and unas during normalization.",
    )
    return parser.parse_args(argv)


def _resolve_pairs(args: argparse.Namespace, repo: Path) -> list[tuple[Path, Path]]:
    if args.results is None:
        results = discover_result_files(repo)
        if not results:
            raise SystemExit(f"No *_results_final.json files under {repo}.")
        if args.questions:
            raise SystemExit("Pass --results when passing --questions.")
        return [(path, match_questions_file(path, repo)) for path in results]

    result_paths = [Path(path) for path in args.results]
    question_paths = [Path(path) for path in args.questions] if args.questions else []
    if question_paths and len(question_paths) != len(result_paths):
        raise SystemExit("--questions must be given once per --results, in the same order.")
    pairs: list[tuple[Path, Path]] = []
    for index, results_path in enumerate(result_paths):
        if not results_path.is_file():
            raise SystemExit(f"Result file not found: {results_path}")
        if question_paths:
            questions_path = question_paths[index]
            if not questions_path.is_file():
                raise SystemExit(f"Question file not found: {questions_path}")
        else:
            questions_path = match_questions_file(results_path, repo)
        pairs.append((results_path, questions_path))
    return pairs


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    repo = Path(args.repo).resolve() if args.repo else _repo_root()
    output_dir = Path(args.output_dir)
    pairs = _resolve_pairs(args, repo)
    reports = [
        load_report(
            results_path,
            questions_path,
            repo,
            drop_spanish_articles=args.spanish_articles,
        )
        for results_path, questions_path in pairs
    ]
    write_outputs(reports, output_dir)
    for report in reports:
        print(format_summary_table(report))
        print()
    print(f"Wrote {len(reports)} dataset(s) to {output_dir.resolve()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
