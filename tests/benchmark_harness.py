"""Shared settings and result handling for the capacity and ablation harnesses.

Benchmarks reuse the existing LightRAG working directory (graph + vectors).
They never read or write that directory's LLM response cache: ``enable_llm_cache``
is off, and each model gets its own answer-cache file outside the index.
"""

import importlib.metadata
import json
import os
import re
import subprocess
import sys
import time
from datetime import datetime, timezone

# Matches backend/main.py unless a script passes an explicit override.
APP_DEFAULTS = {
    "llm_model": "phi3:mini",
    "embed_model": "mxbai-embed-large",
    "embed_dim": 1024,
    "chunk_size": 300,
    "chunk_overlap": 50,
    "naive_chunk_size": 200,
    "naive_chunk_overlap": 50,
    "top_k": 5,
    "mode": "hybrid",
    "seed": 42,
    "timeout": 1200,
    "max_async": 1,
    "enable_llm_cache": False,
}

CAPACITY_MODEL_NAMES = {
    "reduced": "qwen2:1.5b",
    "base": APP_DEFAULTS["llm_model"],
    "improved": "phi4-mini:3.8b",
}

ABLATION_VARIANTS = ["naive", "local", "global", "mix"]

METRIC_KEYS = ("faithfulness", "recall", "relevancy", "ndcg")
AVERAGE_KEYS = ("response_time_seconds",) + METRIC_KEYS

REQUIRED_MANIFEST_FIELDS = (
    "git_commit",
    "lightrag_hku_version",
    "ragas_version",
    "ollama_python_version",
    "enable_llm_cache",
    "models",
    "chunk_settings",
    "working_dir",
    "seed",
    "timestamp",
    "question_file",
)

_CHUNK_ID_KEYS = ("chunk_id", "id", "__id__", "chunkId")
_DOC_ID_KEYS = ("doc_id", "full_doc_id", "document_id", "docId")


def repo_root():
    return os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def prepare_import_paths(root=None):
    root = root or repo_root()
    for path in (
        os.path.join(root, "backend", "src"),
        os.path.join(root, "backend"),
        root,
    ):
        if path not in sys.path:
            sys.path.insert(0, path)


def load_benchmark_env():
    """Load the ablation .env (OpenAI key) and default Ollama to localhost."""
    try:
        from dotenv import load_dotenv
    except ImportError:
        load_dotenv = None
    if load_dotenv is not None:
        load_dotenv(os.path.join(os.path.dirname(__file__), "ablation_tests", ".env"))
    os.environ.setdefault("OLLAMA_HOST", "http://localhost:11434")


def lightrag_index_dir(project_root, corporate):
    name = "corporate_lightrag_cache" if corporate else "lightrag_cache"
    return os.path.join(project_root, "data", name)


def naive_index_dir(project_root, corporate):
    name = "corporate_naive_data" if corporate else "naive_data"
    return os.path.join(project_root, "data", name)


def _slug(value):
    return re.sub(r"[^A-Za-z0-9._-]+", "_", str(value))


def answer_cache_file(project_root, scope, arm):
    """Per-arm LLM answer cache, outside the graph/vector index directory."""
    return os.path.join(
        project_root,
        "data",
        "benchmark_answer_cache",
        _slug(scope),
        _slug(arm),
        "kv_store_llm_response_cache.json",
    )


def _scope(corporate):
    return "corporate" if corporate else "general"


def _base_lightrag_config(project_root, corporate, arm, llm_model, mode=None, seed=None):
    return {
        "working_dir": lightrag_index_dir(project_root, corporate),
        "llm_model": llm_model,
        "embed_model": APP_DEFAULTS["embed_model"],
        "embed_dim": APP_DEFAULTS["embed_dim"],
        "chunk_size": APP_DEFAULTS["chunk_size"],
        "chunk_overlap": APP_DEFAULTS["chunk_overlap"],
        "timeout": APP_DEFAULTS["timeout"],
        "max_async": APP_DEFAULTS["max_async"],
        "lightrag_mode": mode or APP_DEFAULTS["mode"],
        "enable_llm_cache": False,
        "seed": APP_DEFAULTS["seed"] if seed is None else seed,
        "top_k": APP_DEFAULTS["top_k"],
        "answer_cache_path": answer_cache_file(project_root, _scope(corporate), arm),
    }


def capacity_configs(project_root, corporate, model_keys=None, mode=None, seed=None, model_names=None):
    names = dict(CAPACITY_MODEL_NAMES)
    if model_names:
        names.update(model_names)
    keys = list(names) if model_keys is None else list(model_keys)
    unknown = [key for key in keys if key not in names]
    if unknown:
        raise ValueError(f"Unknown capacity model keys: {unknown}")
    return {
        key: _base_lightrag_config(
            project_root,
            corporate,
            arm=key,
            llm_model=names[key],
            mode=mode,
            seed=seed,
        )
        for key in keys
    }


def ablation_lightrag_config(project_root, corporate, llm_model=None, seed=None):
    model = llm_model or APP_DEFAULTS["llm_model"]
    return _base_lightrag_config(
        project_root,
        corporate,
        arm=f"ablation-{model}",
        llm_model=model,
        mode=APP_DEFAULTS["mode"],
        seed=seed,
    )


def ablation_naive_config(project_root, corporate, llm_model, seed=None):
    return {
        "working_dir": naive_index_dir(project_root, corporate),
        "llm_model": llm_model,
        "embed_model": APP_DEFAULTS["embed_model"],
        "embed_dim": APP_DEFAULTS["embed_dim"],
        "chunk_size": APP_DEFAULTS["naive_chunk_size"],
        "chunk_overlap": APP_DEFAULTS["naive_chunk_overlap"],
        "enable_llm_cache": False,
        "seed": APP_DEFAULTS["seed"] if seed is None else seed,
    }


def chunk_settings_from_defaults():
    return {
        "lightrag": {
            "chunk_size": APP_DEFAULTS["chunk_size"],
            "chunk_overlap": APP_DEFAULTS["chunk_overlap"],
        },
        "naive": {
            "chunk_size": APP_DEFAULTS["naive_chunk_size"],
            "chunk_overlap": APP_DEFAULTS["naive_chunk_overlap"],
        },
    }


def _inside(child, parent):
    child_path = os.path.abspath(child)
    parent_path = os.path.abspath(parent)
    return child_path == parent_path or child_path.startswith(parent_path + os.sep)


def assert_answer_caches_isolated(configs):
    """Fail if any benchmark arm would read or share the LLM answer cache."""
    paths = []
    for cfg in configs:
        if cfg.get("enable_llm_cache") is not False:
            raise RuntimeError(
                f"Benchmark config for {cfg.get('llm_model')} enables the LLM response cache"
            )
        path = cfg.get("answer_cache_path")
        if not path:
            raise RuntimeError("Benchmark config is missing answer_cache_path")
        index_dir = cfg.get("working_dir")
        if index_dir and _inside(path, index_dir):
            raise RuntimeError(
                "Answer cache path sits inside the index working dir and would "
                "share the graph cache file"
            )
        paths.append(os.path.abspath(path))
    if len(paths) != len(set(paths)):
        raise RuntimeError("Two benchmark arms share an answer cache path")


def isolate_answer_cache(rag, cache_file):
    """Detach LightRAG's LLM response cache from the shared index file.

    Graph and vector storages stay on ``rag.working_dir``. The original cache
    mapping is left intact on disk and in any shared store; this instance
    stops pointing at it. Returns True when the storage file path was moved.
    """
    rag.enable_llm_cache = False
    parent = os.path.dirname(cache_file)
    if parent:
        os.makedirs(parent, exist_ok=True)

    cache = getattr(rag, "llm_response_cache", None)
    if cache is None:
        setattr(rag, "benchmark_answer_cache_path", cache_file)
        return False

    global_config = getattr(cache, "global_config", None)
    if isinstance(global_config, dict):
        global_config["enable_llm_cache"] = False

    redirected = False
    for attr in ("_file_name", "file_name"):
        current = getattr(cache, attr, None)
        if not isinstance(current, str):
            continue
        try:
            setattr(cache, attr, cache_file)
        except (AttributeError, TypeError):
            continue
        if getattr(cache, attr, None) == cache_file:
            redirected = True

    if redirected:
        # Replace the reference. Do not clear the original dict: it may be the
        # process-wide cache that still backs the index file.
        for attr in ("_data", "data"):
            current = getattr(cache, attr, None)
            if isinstance(current, dict):
                try:
                    setattr(cache, attr, {})
                except (AttributeError, TypeError):
                    pass

    setattr(cache, "benchmark_answer_cache_path", cache_file)
    setattr(rag, "benchmark_answer_cache_path", cache_file)
    return redirected


async def open_lightrag_service(config, service_cls=None):
    """Construct LightRAG on the shared index, then disable its answer cache."""
    if service_cls is None:
        prepare_import_paths()
        from modules.light_retriever.light_retriever import LightRAGService

        service_cls = LightRAGService

    if config.get("enable_llm_cache") is not False:
        raise RuntimeError("Refusing to open a benchmark LightRAG with the answer cache on")

    service = service_cls(config)
    await service.rag.initialize_storages()
    isolate_answer_cache(service.rag, config["answer_cache_path"])

    if getattr(service.rag, "enable_llm_cache", True):
        raise RuntimeError("LightRAG answer cache stayed enabled after benchmark setup")
    cache = getattr(service.rag, "llm_response_cache", None)
    cache_config = getattr(cache, "global_config", None)
    if isinstance(cache_config, dict) and cache_config.get("enable_llm_cache", True):
        raise RuntimeError("LightRAG cache storage still has enable_llm_cache set")
    return service


def _first_present(payload, keys):
    for key in keys:
        value = payload.get(key)
        if value is not None and value != "":
            return value
    return None


def normalize_retrieved_contexts(chunks):
    """Stable evidence records: text, chunk id, and doc id when the row has one."""
    records = []
    for chunk in chunks or []:
        if isinstance(chunk, str):
            records.append(
                {"content": chunk, "chunk_id": None, "doc_id": None, "file_path": None}
            )
            continue
        if not isinstance(chunk, dict):
            continue
        content = chunk.get("content")
        if content is None:
            content = chunk.get("text") or ""
        file_path = chunk.get("file_path")
        records.append(
            {
                "content": content if isinstance(content, str) else str(content),
                "chunk_id": _first_present(chunk, _CHUNK_ID_KEYS),
                "doc_id": _first_present(chunk, _DOC_ID_KEYS),
                "file_path": file_path if isinstance(file_path, str) else None,
            }
        )
    return records


def extract_answer_and_contexts(search_results):
    if isinstance(search_results, list) and search_results:
        first = search_results[0] if isinstance(search_results[0], dict) else {}
        answer = first.get("contents", "")
        if answer is None:
            answer = ""
        elif not isinstance(answer, str):
            answer = str(answer)
        if "retrieved_chunks" in first:
            raw_chunks = first.get("retrieved_chunks") or []
        elif "retrieved_contexts" in first:
            raw_chunks = first.get("retrieved_contexts") or []
        else:
            raw_chunks = first.get("contexts") or []
        return answer, normalize_retrieved_contexts(raw_chunks)
    if search_results is None:
        return "", []
    return str(search_results), []


def _error_text(exc):
    return f"{type(exc).__name__}: {exc}"


async def evaluate_arm(search_coro, metrics_service, query, reference):
    """Run one model or mode.

    Search failures and Ragas failures both set ``error`` and leave ``metrics``
    empty so they stay out of the averages. A scoring failure keeps the raw
    model answer instead of replacing it with the exception text.

    Hook: deterministic answer metrics (modules.metrics.answer_metrics) can
    read ``answer`` and ``retrieved_contexts`` after this returns. Leave
    ``answer`` intact when scoring fails.
    """
    started = time.perf_counter()
    try:
        search_results = await search_coro
    except Exception as exc:
        return {
            "answer": None,
            "error": _error_text(exc),
            "error_type": "search",
            "response_time_seconds": time.perf_counter() - started,
            "retrieved_contexts": [],
            "metrics": None,
        }

    answer, retrieved = extract_answer_and_contexts(search_results)
    record = {
        "answer": answer,
        "error": None,
        "error_type": None,
        "response_time_seconds": time.perf_counter() - started,
        "retrieved_contexts": retrieved,
        "metrics": None,
    }
    if metrics_service is None:
        return record

    contexts = [item["content"] for item in retrieved if item.get("content")]
    try:
        record["metrics"] = await metrics_service.calculate_all_metrics(
            question=query,
            answer=answer,
            contexts=contexts,
            reference=reference,
        )
    except Exception as exc:
        record["error"] = _error_text(exc)
        record["error_type"] = "scoring"
        record["metrics"] = None
    return record


def _empty_sums():
    return {key: 0.0 for key in AVERAGE_KEYS}


def _row_failed(entry):
    if not isinstance(entry, dict):
        return True
    if entry.get("error") or entry.get("error_type"):
        return True
    if not isinstance(entry.get("metrics"), dict):
        return True
    return False


def aggregate_results(results, arms, arm_field):
    """Mean only successful rows. Errors are counted beside the averages, not as 0."""
    totals = {arm: _empty_sums() for arm in arms}
    scored = {arm: 0 for arm in arms}
    errors = {arm: 0 for arm in arms}
    seen = {arm: 0 for arm in arms}

    categories = []
    for row in results:
        category = row.get("category", "unknown")
        if category not in categories:
            categories.append(category)
    cat_totals = {cat: {arm: _empty_sums() for arm in arms} for cat in categories}
    cat_scored = {cat: {arm: 0 for arm in arms} for cat in categories}

    for row in results:
        category = row.get("category", "unknown")
        arm_rows = row.get(arm_field) or {}
        for arm in arms:
            seen[arm] += 1
            entry = arm_rows.get(arm)
            if _row_failed(entry):
                errors[arm] += 1
                continue
            metrics = entry["metrics"]
            scored[arm] += 1
            cat_scored[category][arm] += 1
            elapsed = float(entry.get("response_time_seconds") or 0.0)
            totals[arm]["response_time_seconds"] += elapsed
            cat_totals[category][arm]["response_time_seconds"] += elapsed
            for key in METRIC_KEYS:
                value = metrics.get(key)
                value = 0.0 if value is None else float(value)
                totals[arm][key] += value
                cat_totals[category][arm][key] += value

    averages = {}
    error_report = {}
    for arm in arms:
        if scored[arm] == 0:
            averages[arm] = {key: None for key in AVERAGE_KEYS}
        else:
            averages[arm] = {key: totals[arm][key] / scored[arm] for key in AVERAGE_KEYS}
        total = seen[arm]
        error_report[arm] = {
            "error_count": errors[arm],
            "scored_count": scored[arm],
            "total_count": total,
            "error_rate": (errors[arm] / total) if total else 0.0,
        }

    category_averages = {}
    for category in categories:
        category_averages[category] = {}
        for arm in arms:
            count = cat_scored[category][arm]
            if count == 0:
                category_averages[category][arm] = {key: None for key in AVERAGE_KEYS}
            else:
                category_averages[category][arm] = {
                    key: cat_totals[category][arm][key] / count for key in AVERAGE_KEYS
                }

    return {
        "global_averages": averages,
        "category_averages": category_averages,
        "errors": error_report,
    }


def load_questions(path, limit=None):
    with open(path, "r", encoding="utf-8") as handle:
        questions = json.load(handle)
    if not isinstance(questions, list):
        raise ValueError(f"Question file must be a list: {path}")
    if limit is not None:
        if limit < 0:
            raise ValueError("--limit must be >= 0")
        questions = questions[:limit]
    return questions


def question_jobs(question_paths, corporate_flag, default_general, default_corporate):
    if question_paths:
        jobs = []
        for path in question_paths:
            corporate = corporate_flag or ("corporate" in os.path.basename(path).lower())
            jobs.append((path, corporate))
        return jobs
    jobs = []
    if os.path.exists(default_general):
        jobs.append((default_general, False))
    else:
        print(f"File not found: {default_general}")
    if os.path.exists(default_corporate):
        jobs.append((default_corporate, True))
    else:
        print(f"File not found: {default_corporate}")
    return jobs


def result_paths(directory, question_path, prefix, limit):
    base = os.path.basename(question_path)
    if base.endswith(".json"):
        base = base[: -len(".json")]
    suffix = f"_limit{limit}" if limit is not None else ""
    stem = f"{prefix}_{base}{suffix}"
    return {
        "intermediate": os.path.join(directory, f"{stem}_results_intermediate.json"),
        "final": os.path.join(directory, f"{stem}_results_final.json"),
        "manifest": os.path.join(directory, f"{stem}_run_manifest.json"),
    }


def _distribution_version(dist_name):
    try:
        return importlib.metadata.version(dist_name)
    except importlib.metadata.PackageNotFoundError:
        return "not-installed"


def git_commit(project_root):
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=project_root,
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip() or "unknown"
    except (subprocess.CalledProcessError, FileNotFoundError, OSError):
        return "unknown"


def build_run_manifest(
    project_root,
    question_file,
    working_dir,
    models,
    seed,
    chunk_settings=None,
    enable_llm_cache=False,
    extra=None,
):
    manifest = {
        "git_commit": git_commit(project_root),
        "lightrag_hku_version": _distribution_version("lightrag-hku"),
        "ragas_version": _distribution_version("ragas"),
        "ollama_python_version": _distribution_version("ollama"),
        "enable_llm_cache": enable_llm_cache,
        "cache_setting": "disabled" if enable_llm_cache is False else "enabled",
        "models": models,
        "chunk_settings": chunk_settings or chunk_settings_from_defaults(),
        "working_dir": working_dir,
        "seed": seed,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "question_file": os.path.abspath(question_file),
    }
    if extra:
        manifest.update(extra)
    missing = [
        field
        for field in REQUIRED_MANIFEST_FIELDS
        if field not in manifest or manifest[field] is None
    ]
    if missing:
        raise RuntimeError(f"Run manifest is missing fields: {missing}")
    return manifest


def write_run_manifest(path, manifest):
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2, ensure_ascii=False)
    return path


def run_fingerprint(question_file, limit, arms, seed, mode, enable_llm_cache):
    return {
        "question_file": os.path.abspath(question_file),
        "limit": limit,
        "arms": list(arms),
        "seed": seed,
        "mode": mode,
        "enable_llm_cache": enable_llm_cache,
    }


def _load_intermediate(path, fingerprint):
    if not os.path.exists(path):
        return []
    with open(path, "r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if isinstance(payload, list):
        print(
            f"Ignoring {path}: it has no cache-free fingerprint, so this run starts clean."
        )
        return []
    if not isinstance(payload, dict) or payload.get("fingerprint") != fingerprint:
        print(f"Ignoring {path}: fingerprint does not match this run.")
        return []
    results = payload.get("results")
    if not isinstance(results, list):
        return []
    print(f"Resuming from {len(results)} previously evaluated questions.")
    return results


def _write_intermediate(path, fingerprint, results):
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(
            {"fingerprint": fingerprint, "results": results},
            handle,
            indent=2,
            ensure_ascii=False,
        )


async def run_arm_evaluation(
    questions,
    arms,
    search,
    metrics_service,
    arm_field,
    intermediate_path,
    fingerprint,
    verbose=True,
):
    """Evaluate each arm of each question.

    ``search`` is ``async (arm, query) -> search_results``.
    """
    results = _load_intermediate(intermediate_path, fingerprint)
    start_index = len(results)
    for index in range(start_index, len(questions)):
        question = questions[index]
        query = question["query"]
        reference = question["reference"]
        category = question.get("category", "unknown")
        if verbose:
            print(f"\n[{index + 1}/{len(questions)}] Query: {query}")
        row = {
            "query": query,
            "reference": reference,
            "category": category,
            arm_field: {},
        }
        for arm in arms:
            if verbose:
                print(f"  -> Running {arm}")
            row[arm_field][arm] = await evaluate_arm(
                search(arm, query),
                metrics_service,
                query,
                reference,
            )
            if verbose and row[arm_field][arm].get("error"):
                print(f"     Error ({row[arm_field][arm]['error_type']}): {row[arm_field][arm]['error']}")
        results.append(row)
        _write_intermediate(intermediate_path, fingerprint, results)
    return results


def write_final_results(path, results, arms, arm_field):
    summary = aggregate_results(results, arms, arm_field)
    payload = {
        "global_averages": summary["global_averages"],
        "category_averages": summary["category_averages"],
        "errors": summary["errors"],
        "details": results,
    }
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)
    return payload
