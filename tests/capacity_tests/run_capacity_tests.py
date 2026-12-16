import argparse
import asyncio
import os
import sys

_TESTS_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
_PROJECT_ROOT = os.path.abspath(os.path.join(_TESTS_DIR, ".."))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from tests.benchmark_harness import (
    CAPACITY_MODEL_NAMES,
    assert_answer_caches_isolated,
    build_run_manifest,
    capacity_configs,
    chunk_settings_from_defaults,
    load_benchmark_env,
    load_questions,
    open_lightrag_service,
    prepare_import_paths,
    question_jobs,
    repo_root,
    result_paths,
    run_arm_evaluation,
    write_final_results,
    write_run_manifest,
    run_fingerprint,
)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="LSRAG capacity benchmarks (cache-free)")
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Evaluate only the first N questions (for example 5)",
    )
    parser.add_argument(
        "--questions",
        action="append",
        default=None,
        help="Question file to run instead of the default general and corporate sets. Repeatable.",
    )
    parser.add_argument(
        "--corporate",
        action="store_true",
        help="Force the corporate index when --questions is a file whose name does not say corporate",
    )
    parser.add_argument(
        "--models",
        default=None,
        help="Comma-separated capacity arms to run (reduced,base,improved). Default: all",
    )
    parser.add_argument(
        "--mode",
        default=None,
        help="LightRAG query mode. Default: hybrid, matching backend/main.py",
    )
    parser.add_argument("--seed", type=int, default=None, help="Ollama seed. Default: 42")
    parser.add_argument(
        "--model-name",
        action="append",
        default=None,
        help="Override one arm's model as arm=name (for example base=phi3:mini). Repeatable.",
    )
    return parser.parse_args(argv)


def _model_keys(raw):
    if not raw:
        return list(CAPACITY_MODEL_NAMES)
    keys = [part.strip() for part in raw.split(",") if part.strip()]
    unknown = [key for key in keys if key not in CAPACITY_MODEL_NAMES]
    if unknown:
        raise SystemExit(
            f"Unknown --models {unknown}. Choose from {list(CAPACITY_MODEL_NAMES)}"
        )
    return keys


def _model_name_overrides(pairs):
    overrides = {}
    for pair in pairs or []:
        if "=" not in pair:
            raise SystemExit(f"--model-name must look like arm=model, got {pair}")
        arm, name = pair.split("=", 1)
        arm = arm.strip()
        name = name.strip()
        if arm not in CAPACITY_MODEL_NAMES:
            raise SystemExit(f"Unknown arm in --model-name: {arm}")
        if not name:
            raise SystemExit(f"--model-name for {arm} is empty")
        overrides[arm] = name
    return overrides


async def run_capacity_file(question_path, corporate, args):
    project_root = repo_root()
    model_keys = _model_keys(args.models)
    configs = capacity_configs(
        project_root,
        corporate,
        model_keys=model_keys,
        mode=args.mode,
        seed=args.seed,
        model_names=_model_name_overrides(args.model_name),
    )
    assert_answer_caches_isolated(list(configs.values()))

    questions = load_questions(question_path, args.limit)
    paths = result_paths(os.path.dirname(__file__), question_path, "capacity", args.limit)
    mode = next(iter(configs.values()))["lightrag_mode"]
    seed = next(iter(configs.values()))["seed"]
    manifest = build_run_manifest(
        project_root,
        question_file=question_path,
        working_dir=next(iter(configs.values()))["working_dir"],
        models={key: cfg["llm_model"] for key, cfg in configs.items()},
        seed=seed,
        chunk_settings=chunk_settings_from_defaults(),
        enable_llm_cache=False,
        extra={
            "mode": mode,
            "top_k": next(iter(configs.values()))["top_k"],
            "limit": args.limit,
            "answer_cache_paths": {key: cfg["answer_cache_path"] for key, cfg in configs.items()},
            "corporate": corporate,
            "benchmark": "capacity",
        },
    )
    write_run_manifest(paths["manifest"], manifest)

    print(f"\n=====================================================")
    print(f" Starting Capacity Evaluation for {os.path.basename(question_path)}")
    print(f" mode={mode} limit={args.limit} cache=off")
    print(f"=====================================================")

    services = {}
    for key, cfg in configs.items():
        print(f"Initializing LightRAGService for {key} ({cfg['llm_model']})...")
        services[key] = await open_lightrag_service(cfg)

    print("Initializing RAGMetrics Service (requires OPENAI_API_KEY for GPT-4o-mini)...")
    from modules.metrics.rag_metrics import RAGMetrics

    metrics_service = RAGMetrics()

    async def search(arm, query):
        cfg = configs[arm]
        return await services[arm].search(query, num=cfg["top_k"], mode=cfg["lightrag_mode"])

    fingerprint = run_fingerprint(
        question_path,
        args.limit,
        list(configs),
        seed,
        mode,
        False,
    )
    results = await run_arm_evaluation(
        questions,
        list(configs),
        search,
        metrics_service,
        "models",
        paths["intermediate"],
        fingerprint,
    )
    write_final_results(paths["final"], results, list(configs), "models")
    print(f"\n[+] Capacity evaluation results saved to {paths['final']}")
    print(f"[+] Run manifest saved to {paths['manifest']}")


async def main():
    args = parse_args()
    print("=====================================================")
    print(" L S R A G   -   C A P A C I T Y   T E S T S")
    print("=====================================================\n")

    base_dir = os.path.dirname(__file__)
    ablation_dir = os.path.abspath(os.path.join(base_dir, "..", "ablation_tests"))
    jobs = question_jobs(
        args.questions,
        args.corporate,
        os.path.join(ablation_dir, "evaluation_questions.json"),
        os.path.join(ablation_dir, "evaluation_questions_corporate.json"),
    )
    for question_path, corporate in jobs:
        if not os.path.exists(question_path):
            print(f"File not found: {question_path}")
            continue
        await run_capacity_file(question_path, corporate, args)


if __name__ == "__main__":
    load_benchmark_env()
    prepare_import_paths(_PROJECT_ROOT)
    asyncio.run(main())
