"""Load stored lsrag results and write exact-match, token F1, and ROUGE-L.

Failed runs (answer empty or starting with ``ERROR:``) are counted and then
left out of every mean. They are never inserted as zeros.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Iterable, Sequence

from evaluation.answer_metrics import (
    METRIC_KEYS,
    empty_metrics,
    failure_reason,
    has_references_block,
    is_failed_answer,
    mean_metrics,
    score_answer,
)

SUMMARY_FIELDS = (
    "dataset",
    "group",
    "scope",
    "category",
    "system",
    "n_total",
    "n_failed",
    "n_error",
    "n_empty",
    "n_scored",
    "fail_rate",
    "references_block_rate",
    *METRIC_KEYS,
)

ROW_FIELDS = (
    "question_index",
    "query",
    "category",
    "reference",
    "system",
    "failed",
    "failure_reason",
    "had_references_block",
    *METRIC_KEYS,
)


# General sets before corporate, ablation before capacity. Any other final
# result file under those directories is appended after this list.
_PREFERRED_RESULTS = (
    "tests/ablation_tests/evaluation_questions_results_final.json",
    "tests/ablation_tests/evaluation_questions_corporate_results_final.json",
    "tests/capacity_tests/capacity_evaluation_questions_results_final.json",
    "tests/capacity_tests/capacity_evaluation_questions_corporate_results_final.json",
)


def discover_result_files(repo: Path) -> list[Path]:
    """Final result files under the ablation and capacity test directories."""
    found = [repo / relative for relative in _PREFERRED_RESULTS]
    found = [path for path in found if path.is_file()]
    known = {path.resolve() for path in found}
    roots = (
        repo / "tests" / "ablation_tests",
        repo / "tests" / "capacity_tests",
    )
    extra: list[Path] = []
    for root in roots:
        if not root.is_dir():
            continue
        for path in sorted(root.glob("*_results_final.json")):
            if path.resolve() not in known:
                extra.append(path)
    return found + extra


def match_questions_file(results_path: Path, repo: Path) -> Path:
    """Question file that pairs with a ``*_results_final.json`` path.

    Capacity results live next to the runner but were produced from the
    ablation question files, so those are checked after the sibling path.
    """
    name = results_path.name
    if name.startswith("capacity_"):
        name = name[len("capacity_") :]
    suffix = "_results_final.json"
    if not name.endswith(suffix):
        raise FileNotFoundError(
            f"{results_path} is not a *_results_final.json file; pass --questions."
        )
    question_name = name[: -len(suffix)] + ".json"
    candidates = (
        results_path.parent / question_name,
        repo / "tests" / "ablation_tests" / question_name,
    )
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    looked = ", ".join(str(path) for path in candidates)
    raise FileNotFoundError(f"No question file for {results_path}. Looked in {looked}.")


def _display_path(path: Path, repo: Path) -> str:
    resolved = path.resolve()
    try:
        return resolved.relative_to(repo.resolve()).as_posix()
    except ValueError:
        return resolved.as_posix()


def _load_json(path: Path):
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def _reference_text(reference) -> str:
    if isinstance(reference, str):
        return reference
    if isinstance(reference, list):
        return " || ".join("" if item is None else str(item) for item in reference)
    return "" if reference is None else str(reference)


def _detect_group(detail: dict) -> str:
    has_variants = "variants" in detail
    has_models = "models" in detail
    if has_variants and has_models:
        raise ValueError("A result row cannot contain both 'variants' and 'models'.")
    if has_variants:
        return "variants"
    if has_models:
        return "models"
    raise ValueError("A result row must contain 'variants' or 'models'.")


def _align_questions(details: list[dict], questions: list[dict]) -> tuple[list[dict], int]:
    """Return one question object per detail row, and a mismatch count.

    The same query order uses the question file entry in that position.
    Otherwise the question file is indexed by query. A result row with no
    question falls back to the reference and category stored on the result.
    """
    if not isinstance(questions, list):
        raise ValueError("The question file must be a JSON list.")
    for index, question in enumerate(questions):
        if not isinstance(question, dict) or "query" not in question or "reference" not in question:
            raise ValueError(
                f"Question {index} must be an object with 'query' and 'reference'."
            )
    detail_queries = [row.get("query") for row in details]
    question_queries = [question["query"] for question in questions]
    if detail_queries == question_queries:
        mismatches = sum(
            1
            for row, question in zip(details, questions)
            if row.get("reference") != question["reference"]
            or row.get("category") != question.get("category")
        )
        return list(questions), mismatches

    by_query: dict[str, dict] = {}
    for question in questions:
        by_query.setdefault(question["query"], question)
    aligned: list[dict] = []
    mismatches = 0
    for row in details:
        question = by_query.get(row.get("query"))
        if question is None:
            mismatches += 1
            aligned.append(
                {
                    "query": row.get("query", ""),
                    "reference": row.get("reference", ""),
                    "category": row.get("category", "unknown"),
                }
            )
            continue
        if row.get("reference") != question["reference"] or row.get("category") != question.get(
            "category"
        ):
            mismatches += 1
        aligned.append(question)
    return aligned, mismatches


def _system_order(details: list[dict], group: str) -> list[str]:
    order: list[str] = []
    for row in details:
        for name in row.get(group, {}):
            if name not in order:
                order.append(name)
    return order


def _category_order(questions: Sequence[dict]) -> list[str]:
    order: list[str] = []
    for question in questions:
        category = question.get("category") or "unknown"
        if category not in order:
            order.append(category)
    return order


def build_report(
    details: list[dict],
    questions: list[dict],
    *,
    dataset: str,
    results_file: str,
    questions_file: str,
    drop_spanish_articles: bool = False,
) -> dict:
    """Score every system answer. Failed answers keep null metrics."""
    if not details:
        raise ValueError(f"{results_file} has no detail rows.")
    group = _detect_group(details[0])
    for row in details:
        if _detect_group(row) != group:
            raise ValueError(f"{results_file} mixes 'variants' and 'models' rows.")
    aligned, mismatches = _align_questions(details, questions)
    systems = _system_order(details, group)
    categories = _category_order(aligned)

    rows: list[dict] = []
    for index, (detail, question) in enumerate(zip(details, aligned)):
        reference = question["reference"]
        category = question.get("category") or "unknown"
        query = question.get("query", detail.get("query", ""))
        answers = detail.get(group, {})
        for system in systems:
            entry = answers.get(system) or {}
            answer = entry.get("answer", "")
            if answer is None:
                answer = ""
            failed = is_failed_answer(answer)
            if failed:
                metrics = empty_metrics()
            else:
                metrics = score_answer(
                    answer,
                    reference,
                    drop_spanish_articles=drop_spanish_articles,
                )
            row = {
                "question_index": index,
                "query": query,
                "category": category,
                "reference": reference,
                "system": system,
                "failed": failed,
                "failure_reason": failure_reason(answer),
                "had_references_block": has_references_block(answer),
            }
            row.update(metrics)
            rows.append(row)

    summary = _summarize(rows, systems, categories)
    return {
        "dataset": dataset,
        "results_file": results_file,
        "questions_file": questions_file,
        "group": group,
        "drop_spanish_articles": drop_spanish_articles,
        "n_questions": len(details),
        "reference_mismatches": mismatches,
        "rows": rows,
        "summary": summary,
    }


def _bucket_stats(rows: Iterable[dict]) -> dict:
    items = list(rows)
    n_total = len(items)
    n_error = sum(1 for row in items if row["failure_reason"] == "error")
    n_empty = sum(1 for row in items if row["failure_reason"] == "empty")
    scored = [row for row in items if not row["failed"]]
    n_scored = len(scored)
    n_with_refs = sum(1 for row in scored if row["had_references_block"])
    stats = {
        "n_total": n_total,
        "n_failed": n_error + n_empty,
        "n_error": n_error,
        "n_empty": n_empty,
        "n_scored": n_scored,
        "fail_rate": (n_error + n_empty) / n_total if n_total else None,
        "references_block_rate": n_with_refs / n_scored if n_scored else None,
    }
    stats.update(mean_metrics(scored))
    return stats


def _summarize(rows: Sequence[dict], systems: Sequence[str], categories: Sequence[str]) -> dict:
    overall = {
        system: _bucket_stats(row for row in rows if row["system"] == system)
        for system in systems
    }
    by_category = {}
    for category in categories:
        by_category[category] = {
            system: _bucket_stats(
                row for row in rows if row["system"] == system and row["category"] == category
            )
            for system in systems
        }
    return {"overall": overall, "by_category": by_category}


def load_report(results_path: Path, questions_path: Path, repo: Path, *, drop_spanish_articles: bool) -> dict:
    results = _load_json(results_path)
    questions = _load_json(questions_path)
    if not isinstance(results, dict) or not isinstance(results.get("details"), list):
        raise ValueError(f"{results_path} must be an object with a 'details' list.")
    if not isinstance(questions, list):
        raise ValueError(f"{questions_path} must be a JSON list.")
    return build_report(
        results["details"],
        questions,
        dataset=results_path.stem,
        results_file=_display_path(results_path, repo),
        questions_file=_display_path(questions_path, repo),
        drop_spanish_articles=drop_spanish_articles,
    )


def _csv_value(value):
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        return f"{value:.6f}"
    if isinstance(value, list):
        return _reference_text(value)
    return value


def _summary_records(report: dict) -> list[dict]:
    records = []
    summary = report["summary"]
    base = {
        "dataset": report["dataset"],
        "group": report["group"],
    }

    def add(scope: str, category: str, system: str, stats: dict) -> None:
        record = {**base, "scope": scope, "category": category, "system": system}
        record.update(stats)
        records.append(record)

    for system, stats in summary["overall"].items():
        add("overall", "", system, stats)
    for category, systems in summary["by_category"].items():
        for system, stats in systems.items():
            add("category", category, system, stats)
    return records


def _write_csv(path: Path, fieldnames: Sequence[str], records: Sequence[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(fieldnames=list(fieldnames), f=handle, extrasaction="ignore")
        writer.writeheader()
        for record in records:
            writer.writerow({key: _csv_value(record.get(key)) for key in fieldnames})


def _write_json(path: Path, payload) -> None:
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)
        handle.write("\n")


def write_dataset_outputs(report: dict, output_dir: Path) -> None:
    """Write per-question and summary CSV/JSON for one result file."""
    output_dir.mkdir(parents=True, exist_ok=True)
    per_question = {key: report[key] for key in (
        "dataset",
        "results_file",
        "questions_file",
        "group",
        "drop_spanish_articles",
        "n_questions",
        "reference_mismatches",
    )}
    per_question["rows"] = report["rows"]
    _write_json(output_dir / "per_question.json", per_question)
    _write_csv(output_dir / "per_question.csv", ROW_FIELDS, report["rows"])

    summary = {key: report[key] for key in (
        "dataset",
        "results_file",
        "questions_file",
        "group",
        "drop_spanish_articles",
        "n_questions",
        "reference_mismatches",
    )}
    summary.update(report["summary"])
    _write_json(output_dir / "summary.json", summary)
    _write_csv(output_dir / "summary.csv", SUMMARY_FIELDS, _summary_records(report))


def write_combined_summary(reports: Sequence[dict], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "datasets": [
            {
                "dataset": report["dataset"],
                "results_file": report["results_file"],
                "questions_file": report["questions_file"],
                "group": report["group"],
                "drop_spanish_articles": report["drop_spanish_articles"],
                "n_questions": report["n_questions"],
                "reference_mismatches": report["reference_mismatches"],
                "overall": report["summary"]["overall"],
                "by_category": report["summary"]["by_category"],
            }
            for report in reports
        ]
    }
    _write_json(output_dir / "combined_summary.json", payload)
    records: list[dict] = []
    for report in reports:
        records.extend(_summary_records(report))
    _write_csv(output_dir / "combined_summary.csv", SUMMARY_FIELDS, records)


def _format_stat(value, digits: int) -> str:
    if value is None:
        return "n/a"
    return f"{value:.{digits}f}"


def format_summary_table(report: dict) -> str:
    """Plain-text table of overall and per-category means."""
    lines = [
        (
            f"{report['dataset']}  group={report['group']}  "
            f"n_questions={report['n_questions']}  "
            f"spanish_articles={str(report['drop_spanish_articles']).lower()}  "
            f"reference_mismatches={report['reference_mismatches']}"
        ),
        f"  results: {report['results_file']}",
        f"  questions: {report['questions_file']}",
    ]
    header = (
        f"{'system':<12} {'n':>4} {'fail':>4} {'fail_rate':>9} "
        f"{'EM':>7} {'EM_strip':>8} {'F1':>7} {'F1_strip':>8} "
        f"{'RL':>7} {'RL_strip':>8} {'words':>8} {'words_strip':>10}"
    )

    def section(title: str, stats_by_system: dict) -> None:
        lines.append(title)
        lines.append(header)
        for system, stats in stats_by_system.items():
            lines.append(
                f"{system:<12} {stats['n_total']:>4} {stats['n_failed']:>4} "
                f"{_format_stat(stats['fail_rate'], 4):>9} "
                f"{_format_stat(stats['exact_match_raw'], 4):>7} "
                f"{_format_stat(stats['exact_match_stripped'], 4):>8} "
                f"{_format_stat(stats['token_f1_raw'], 4):>7} "
                f"{_format_stat(stats['token_f1_stripped'], 4):>8} "
                f"{_format_stat(stats['rouge_l_raw'], 4):>7} "
                f"{_format_stat(stats['rouge_l_stripped'], 4):>8} "
                f"{_format_stat(stats['words_raw'], 1):>8} "
                f"{_format_stat(stats['words_stripped'], 1):>10}"
            )

    section("overall", report["summary"]["overall"])
    for category, stats in report["summary"]["by_category"].items():
        section(f"category {category}", stats)
    return "\n".join(lines)


def write_outputs(reports: Sequence[dict], output_dir: Path) -> None:
    """Write one subdirectory per dataset, plus a combined summary."""
    output_dir.mkdir(parents=True, exist_ok=True)
    for report in reports:
        write_dataset_outputs(report, output_dir / report["dataset"])
    write_combined_summary(reports, output_dir)
