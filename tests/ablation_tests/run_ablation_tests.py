import argparse
import asyncio
import os
import sys

_TESTS_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
_PROJECT_ROOT = os.path.abspath(os.path.join(_TESTS_DIR, ".."))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from tests.benchmark_harness import (
    ABLATION_VARIANTS,
    APP_DEFAULTS,
    ablation_lightrag_config,
    ablation_naive_config,
    assert_answer_caches_isolated,
    build_run_manifest,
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
    parser = argparse.ArgumentParser(description="LSRAG ablation benchmarks (cache-free)")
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
        "--model",
        default=None,
        help="LLM model. Default: phi3:mini, matching backend/main.py",
    )
    parser.add_argument("--seed", type=int, default=None, help="Ollama seed. Default: 42")
    return parser.parse_args(argv)


async def run_ablation_file(question_path, corporate, args):
    project_root = repo_root()
    llm_model = args.model or APP_DEFAULTS["llm_model"]
    light_config = ablation_lightrag_config(
        project_root,
        corporate,
        llm_model=llm_model,
        seed=args.seed,
    )
    naive_config = ablation_naive_config(
        project_root, corporate, llm_model, seed=args.seed
    )
    assert_answer_caches_isolated([light_config])

    questions = load_questions(question_path, args.limit)
    paths = result_paths(os.path.dirname(__file__), question_path, "ablation", args.limit)
    manifest = build_run_manifest(
        project_root,
        question_file=question_path,
        working_dir=light_config["working_dir"],
        models={variant: llm_model for variant in ABLATION_VARIANTS},
        seed=light_config["seed"],
        chunk_settings=chunk_settings_from_defaults(),
        enable_llm_cache=False,
        extra={
            "modes": list(ABLATION_VARIANTS),
            "top_k": light_config["top_k"],
            "limit": args.limit,
            "answer_cache_paths": {"lightrag": light_config["answer_cache_path"]},
            "naive_working_dir": naive_config["working_dir"],
            "corporate": corporate,
            "benchmark": "ablation",
        },
    )
    write_run_manifest(paths["manifest"], manifest)

    print(f"\n--- Starting evaluation for {os.path.basename(question_path)} ---")
    print(
        f"model={llm_model} chunk={light_config['chunk_size']}/{light_config['chunk_overlap']} "
        f"limit={args.limit} cache=off"
    )

    print("Initializing LightRAG Service...")
    rag_service = await open_lightrag_service(light_config)
    print("Initializing NaiveRAG Service...")
    from modules.naive_retriever.naive_retriever import NaiveRAGService

    naive_service = NaiveRAGService(naive_config)

    print("Initializing RAGMetrics Service (requires OPENAI_API_KEY for GPT-4o-mini)...")
    from modules.metrics.rag_metrics import RAGMetrics

    metrics_service = RAGMetrics()

    async def search(variant, query):
        if variant == "naive":
            return await naive_service.search(query, num=light_config["top_k"])
        return await rag_service.search(query, num=light_config["top_k"], mode=variant)

    fingerprint = run_fingerprint(
        question_path,
        args.limit,
        list(ABLATION_VARIANTS),
        light_config["seed"],
        ",".join(ABLATION_VARIANTS),
        False,
    )
    results = await run_arm_evaluation(
        questions,
        list(ABLATION_VARIANTS),
        search,
        metrics_service,
        "variants",
        paths["intermediate"],
        fingerprint,
    )
    write_final_results(paths["final"], results, list(ABLATION_VARIANTS), "variants")
    print(f"\nFinal results saved to {paths['final']}")
    print(f"Run manifest saved to {paths['manifest']}")


async def main():
    args = parse_args()
    print("=========================================")
    print(" L S R A G  -  A B L A T I O N   T E S T S")
    print("=========================================\n")
    print("WARNING: This script requires OPENAI_API_KEY environment variable to be set.")
    print("Answer cache is disabled. Progress is saved automatically.\n")

    base_dir = os.path.dirname(__file__)
    jobs = question_jobs(
        args.questions,
        args.corporate,
        os.path.join(base_dir, "evaluation_questions.json"),
        os.path.join(base_dir, "evaluation_questions_corporate.json"),
    )
    for question_path, corporate in jobs:
        if not os.path.exists(question_path):
            print(f"File not found: {question_path}")
            continue
        await run_ablation_file(question_path, corporate, args)


if __name__ == "__main__":
    load_benchmark_env()
    prepare_import_paths(_PROJECT_ROOT)
    asyncio.run(main())
