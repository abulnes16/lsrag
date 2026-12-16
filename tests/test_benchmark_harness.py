"""Cache-free benchmark harness tests. No Ollama, LightRAG, or network."""

import asyncio
import importlib.util
import json
import os
import sys
import types
from pathlib import Path

import pytest

from tests.benchmark_harness import (
    APP_DEFAULTS,
    REQUIRED_MANIFEST_FIELDS,
    ablation_lightrag_config,
    ablation_naive_config,
    aggregate_results,
    assert_answer_caches_isolated,
    build_run_manifest,
    capacity_configs,
    evaluate_arm,
    isolate_answer_cache,
    load_questions,
    normalize_retrieved_contexts,
    open_lightrag_service,
    repo_root,
    run_arm_evaluation,
    run_fingerprint,
    write_run_manifest,
)

ROOT = Path(repo_root())


def _question_file(tmp_path, count=3):
    questions = [
        {"query": f"q{i}", "reference": f"r{i}", "category": "cat"}
        for i in range(count)
    ]
    path = tmp_path / "questions.json"
    path.write_text(json.dumps(questions), encoding="utf-8")
    return path


def test_benchmark_config_disables_cache_and_reuses_one_index(tmp_path):
    configs = capacity_configs(str(tmp_path), corporate=False)
    assert set(configs) == {"reduced", "base", "improved"}
    index_dirs = {cfg["working_dir"] for cfg in configs.values()}
    cache_paths = [cfg["answer_cache_path"] for cfg in configs.values()]

    assert len(index_dirs) == 1
    assert list(index_dirs)[0].endswith(os.path.join("data", "lightrag_cache"))
    assert all(cfg["enable_llm_cache"] is False for cfg in configs.values())
    assert len(cache_paths) == len(set(os.path.abspath(path) for path in cache_paths))
    assert configs["base"]["llm_model"] == APP_DEFAULTS["llm_model"] == "phi3:mini"
    assert configs["base"]["chunk_size"] == 300
    assert configs["base"]["chunk_overlap"] == 50
    assert configs["base"]["lightrag_mode"] == "hybrid"
    assert configs["base"]["top_k"] == 5
    assert configs["base"]["seed"] == 42
    assert configs["reduced"]["llm_model"] != configs["base"]["llm_model"]
    assert_answer_caches_isolated(list(configs.values()))


def test_shared_cache_path_or_enabled_cache_is_rejected(tmp_path):
    configs = capacity_configs(str(tmp_path), corporate=False)
    shared = dict(configs["base"])
    other = dict(configs["reduced"])
    other["answer_cache_path"] = shared["answer_cache_path"]
    with pytest.raises(RuntimeError, match="share an answer cache"):
        assert_answer_caches_isolated([shared, other])

    enabled = dict(configs["base"])
    enabled["enable_llm_cache"] = True
    with pytest.raises(RuntimeError, match="enables the LLM response cache"):
        assert_answer_caches_isolated([enabled])

    inside = dict(configs["base"])
    inside["answer_cache_path"] = os.path.join(
        inside["working_dir"], "kv_store_llm_response_cache.json"
    )
    with pytest.raises(RuntimeError, match="index working dir"):
        assert_answer_caches_isolated([inside])


def test_ablation_config_matches_the_app(tmp_path):
    light = ablation_lightrag_config(str(tmp_path), corporate=True)
    naive = ablation_naive_config(str(tmp_path), corporate=True, llm_model=light["llm_model"])
    assert light["llm_model"] == "phi3:mini"
    assert light["chunk_size"] == 300
    assert light["chunk_overlap"] == 50
    assert light["enable_llm_cache"] is False
    assert light["working_dir"].endswith("corporate_lightrag_cache")
    assert naive["chunk_size"] == 200
    assert naive["chunk_overlap"] == 50
    assert naive["llm_model"] == "phi3:mini"
    assert naive["seed"] == 42
    assert naive["working_dir"].endswith("corporate_naive_data")
    assert_answer_caches_isolated([light])


def test_two_models_do_not_share_answers(tmp_path):
    configs = capacity_configs(str(tmp_path), corporate=False, model_keys=["reduced", "base"])
    store = {}
    writes = []

    async def search(arm, query):
        cfg = configs[arm]
        # Historical LightRAG query cache key: mode + query, not the model.
        key = (cfg["answer_cache_path"], cfg["lightrag_mode"], query)
        if cfg["enable_llm_cache"]:
            if key in store:
                return store[key]
        payload = [
            {
                "contents": f"{cfg['llm_model']}::{query}",
                "retrieved_chunks": [
                    {
                        "content": f"context for {query}",
                        "chunk_id": f"{arm}-chunk",
                        "doc_id": f"{arm}-doc",
                        "file_path": "notes.md",
                    }
                ],
            }
        ]
        if cfg["enable_llm_cache"]:
            store[key] = payload
            writes.append(cfg["answer_cache_path"])
        return payload

    class Metrics:
        async def calculate_all_metrics(self, question, answer, contexts, reference):
            return {"faithfulness": 1.0, "recall": 1.0, "relevancy": 1.0, "ndcg": 1.0}

    questions = [
        {"query": "same question", "reference": "ref", "category": "cat"},
    ]
    results = asyncio.run(
        run_arm_evaluation(
            questions,
            ["reduced", "base"],
            search,
            Metrics(),
            "models",
            str(tmp_path / "intermediate.json"),
            run_fingerprint("questions.json", None, ["reduced", "base"], 42, "hybrid", False),
            verbose=False,
        )
    )
    reduced = results[0]["models"]["reduced"]
    base = results[0]["models"]["base"]
    assert reduced["answer"] != base["answer"]
    assert reduced["answer"].startswith("qwen2:1.5b::")
    assert base["answer"].startswith("phi3:mini::")
    assert writes == []
    assert store == {}
    assert reduced["retrieved_contexts"] == [
        {
            "content": "context for same question",
            "chunk_id": "reduced-chunk",
            "doc_id": "reduced-doc",
            "file_path": "notes.md",
        }
    ]
    assert base["retrieved_contexts"][0]["chunk_id"] == "base-chunk"
    assert base["retrieved_contexts"][0]["doc_id"] == "base-doc"


def test_errors_are_not_averaged_as_zero():
    good = {
        "answer": "ok",
        "error": None,
        "error_type": None,
        "response_time_seconds": 10.0,
        "retrieved_contexts": [],
        "metrics": {"faithfulness": 1.0, "recall": 0.5, "relevancy": 0.25, "ndcg": 0.125},
    }
    # The old harness stored a failed row as answer "ERROR: ..." and metrics 0.
    failed = {
        "answer": "ERROR: boom",
        "error": "RuntimeError: boom",
        "error_type": "search",
        "response_time_seconds": 0.0,
        "retrieved_contexts": [],
        "metrics": {"faithfulness": 0.0, "recall": 0.0, "relevancy": 0.0, "ndcg": 0.0},
    }
    summary = aggregate_results(
        [
            {"category": "cat", "models": {"base": good}},
            {"category": "cat", "models": {"base": failed}},
        ],
        ["base"],
        "models",
    )
    assert summary["global_averages"]["base"]["faithfulness"] == 1.0
    assert summary["global_averages"]["base"]["recall"] == 0.5
    assert summary["global_averages"]["base"]["response_time_seconds"] == 10.0
    assert summary["category_averages"]["cat"]["base"]["faithfulness"] == 1.0
    assert summary["errors"]["base"]["error_count"] == 1
    assert summary["errors"]["base"]["scored_count"] == 1
    assert summary["errors"]["base"]["error_rate"] == 0.5


def test_scoring_failure_keeps_the_raw_answer_and_drops_the_row():
    async def search():
        return [
            {
                "contents": "the raw model answer",
                "retrieved_chunks": [
                    {"content": "evidence", "chunk_id": "c1", "full_doc_id": "doc-9"}
                ],
            }
        ]

    class RagasFailure:
        async def calculate_all_metrics(self, question, answer, contexts, reference):
            raise ValueError("response is missing")

    record = asyncio.run(
        evaluate_arm(search(), RagasFailure(), "empty?", "reference")
    )
    assert record["answer"] == "the raw model answer"
    assert "response is missing" in record["error"]
    assert record["error_type"] == "scoring"
    assert record["metrics"] is None
    assert not str(record["answer"]).startswith("ERROR")
    assert record["retrieved_contexts"][0]["chunk_id"] == "c1"
    assert record["retrieved_contexts"][0]["doc_id"] == "doc-9"

    summary = aggregate_results(
        [{"category": "cat", "models": {"base": record}}],
        ["base"],
        "models",
    )
    assert summary["global_averages"]["base"]["faithfulness"] is None
    assert summary["errors"]["base"]["error_count"] == 1
    assert summary["errors"]["base"]["error_rate"] == 1.0
    assert summary["errors"]["base"]["scored_count"] == 0


def test_search_failure_does_not_overwrite_a_missing_answer():
    async def search():
        raise RuntimeError("ollama down")

    record = asyncio.run(evaluate_arm(search(), None, "q", "ref"))
    assert record["answer"] is None
    assert record["error_type"] == "search"
    assert "ollama down" in record["error"]
    assert record["metrics"] is None


def test_normalize_keeps_chunk_and_doc_ids_when_present():
    records = normalize_retrieved_contexts(
        [
            {"content": "a", "chunk_id": "c1", "file_path": "a.md"},
            {"text": "b", "__id__": "c2", "document_id": "d2"},
            "plain",
        ]
    )
    assert records[0]["chunk_id"] == "c1"
    assert records[0]["doc_id"] is None
    assert records[0]["file_path"] == "a.md"
    assert records[1]["chunk_id"] == "c2"
    assert records[1]["doc_id"] == "d2"
    assert records[1]["content"] == "b"
    assert records[2] == {
        "content": "plain",
        "chunk_id": None,
        "doc_id": None,
        "file_path": None,
    }


def test_limit_slices_the_question_file(tmp_path):
    path = _question_file(tmp_path, count=5)
    assert len(load_questions(str(path), limit=5)) == 5
    assert len(load_questions(str(path), limit=2)) == 2
    assert load_questions(str(path), limit=2)[0]["query"] == "q0"
    with pytest.raises(ValueError):
        load_questions(str(path), limit=-1)


def test_manifest_has_required_fields(tmp_path):
    question = _question_file(tmp_path, count=1)
    manifest = build_run_manifest(
        project_root=str(ROOT),
        question_file=str(question),
        working_dir=str(tmp_path / "data" / "lightrag_cache"),
        models={"reduced": "qwen2:1.5b", "base": "phi3:mini"},
        seed=42,
        enable_llm_cache=False,
    )
    path = tmp_path / "capacity_questions_limit5_run_manifest.json"
    write_run_manifest(str(path), manifest)
    saved = json.loads(path.read_text(encoding="utf-8"))

    for field in REQUIRED_MANIFEST_FIELDS:
        assert field in saved, field
        assert saved[field] is not None, field
    assert saved["enable_llm_cache"] is False
    assert saved["cache_setting"] == "disabled"
    assert saved["models"]["base"] == "phi3:mini"
    assert saved["chunk_settings"]["lightrag"] == {"chunk_size": 300, "chunk_overlap": 50}
    assert saved["chunk_settings"]["naive"] == {"chunk_size": 200, "chunk_overlap": 50}
    assert saved["seed"] == 42
    assert saved["git_commit"]
    assert saved["lightrag_hku_version"]
    assert saved["ragas_version"]
    assert saved["ollama_python_version"]
    assert saved["timestamp"]
    assert saved["question_file"].endswith("questions.json")
    assert saved["working_dir"].endswith("lightrag_cache")


def test_isolate_answer_cache_detaches_models_without_wiping_the_index(tmp_path):
    shared = {"mix:query:abc": {"return": "cached answer"}}

    def make_rag():
        rag = types.SimpleNamespace(
            enable_llm_cache=True,
            working_dir=str(tmp_path / "lightrag_cache"),
            llm_response_cache=types.SimpleNamespace(
                global_config={"enable_llm_cache": True, "working_dir": str(tmp_path / "lightrag_cache")},
                _file_name=str(tmp_path / "lightrag_cache" / "kv_store_llm_response_cache.json"),
                _data=shared,
            ),
        )
        return rag

    first = make_rag()
    second = make_rag()
    first_path = str(tmp_path / "benchmark_answer_cache" / "reduced" / "kv_store_llm_response_cache.json")
    second_path = str(tmp_path / "benchmark_answer_cache" / "base" / "kv_store_llm_response_cache.json")
    assert isolate_answer_cache(first, first_path) is True
    assert isolate_answer_cache(second, second_path) is True

    assert first.enable_llm_cache is False
    assert second.enable_llm_cache is False
    assert first.llm_response_cache.global_config["enable_llm_cache"] is False
    assert first.llm_response_cache._file_name == first_path
    assert second.llm_response_cache._file_name == second_path
    assert first.llm_response_cache._data == {}
    assert second.llm_response_cache._data == {}
    assert first.llm_response_cache._data is not second.llm_response_cache._data
    assert shared == {"mix:query:abc": {"return": "cached answer"}}


def test_open_lightrag_service_initializes_storages_then_disables_cache(tmp_path):
    shared = {"cached": True}

    class FakeRag:
        def __init__(self):
            self.enable_llm_cache = True
            self.initialized = False
            self.working_dir = str(tmp_path / "index")
            self.llm_response_cache = types.SimpleNamespace(
                global_config={"enable_llm_cache": True},
                _file_name=str(tmp_path / "index" / "kv_store_llm_response_cache.json"),
                _data=shared,
            )

        async def initialize_storages(self):
            self.initialized = True

    class FakeService:
        def __init__(self, config):
            self.config = config
            self.rag = FakeRag()

    config = ablation_lightrag_config(str(tmp_path), corporate=False)
    service = asyncio.run(open_lightrag_service(config, service_cls=FakeService))
    assert service.rag.initialized is True
    assert service.rag.enable_llm_cache is False
    assert service.rag.llm_response_cache.global_config["enable_llm_cache"] is False
    assert service.rag.llm_response_cache._file_name == config["answer_cache_path"]
    assert shared == {"cached": True}


def test_scripts_open_lightrag_through_the_cache_free_helper():
    for relative in (
        "tests/ablation_tests/run_ablation_tests.py",
        "tests/capacity_tests/run_capacity_tests.py",
    ):
        text = (ROOT / relative).read_text(encoding="utf-8")
        assert "open_lightrag_service" in text
        assert "enable_llm_cache=False" in text
        assert "llama3.2:3b" not in text
        assert "chunk_size\": 1200" not in text and "chunk_size': 1200" not in text


def _load_light_retriever():
    src = ROOT / "backend" / "src"
    if str(src) not in sys.path:
        sys.path.insert(0, str(src))

    lightrag = types.ModuleType("lightrag")

    class QueryParam:
        def __init__(self, **kwargs):
            self.__dict__.update(kwargs)

    class LightRAG:
        def __init__(self, **kwargs):
            self.kwargs = kwargs
            self.enable_llm_cache = kwargs.get("enable_llm_cache", True)
            self.working_dir = kwargs["working_dir"]
            self.calls = []

        async def aquery(self, *args, **kwargs):
            self.calls.append(("aquery", args, kwargs))
            raise AssertionError("search must not make a second retrieval via aquery")

        async def aquery_llm(self, query, param=None, **kwargs):
            self.calls.append(("aquery_llm", query, param))
            return {
                "status": "success",
                "data": {
                    "chunks": [
                        {
                            "content": "chunk text",
                            "chunk_id": "chunk-1",
                            "full_doc_id": "doc-1",
                            "file_path": "notes.md",
                        }
                    ]
                },
                "llm_response": {"content": "model answer"},
            }

    lightrag.LightRAG = LightRAG
    lightrag.QueryParam = QueryParam

    ollama_mod = types.ModuleType("lightrag.llm.ollama")

    async def ollama_model_complete(*args, **kwargs):
        return "unused"

    def ollama_embed(*args, **kwargs):
        return []

    ollama_mod.ollama_model_complete = ollama_model_complete
    ollama_mod.ollama_embed = ollama_embed
    utils_mod = types.ModuleType("lightrag.utils")

    class EmbeddingFunc:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    utils_mod.EmbeddingFunc = EmbeddingFunc
    sys.modules["lightrag"] = lightrag
    sys.modules["lightrag.llm"] = types.ModuleType("lightrag.llm")
    sys.modules["lightrag.llm.ollama"] = ollama_mod
    sys.modules["lightrag.utils"] = utils_mod

    module_path = src / "modules" / "light_retriever" / "light_retriever.py"
    spec = importlib.util.spec_from_file_location("lightrag_service_under_test", module_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module._ollama_model_complete = ollama_model_complete
    return module


def test_lightrag_failure_payload_is_not_an_empty_answer():
    module = _load_light_retriever()
    with pytest.raises(RuntimeError, match="Query failed: boom"):
        module._answer_and_chunks(
            {
                "status": "failure",
                "message": "Query failed: boom",
                "data": {},
                "llm_response": {"content": None},
            }
        )
    answer, chunks = module._answer_and_chunks(
        {
            "status": "failure",
            "message": "Query returned no results",
            "data": {"chunks": []},
            "llm_response": {"content": "Sorry, no context."},
        }
    )
    assert answer == "Sorry, no context."
    assert chunks == []


def test_lightrag_search_uses_one_call_and_keeps_chunk_ids(tmp_path):
    module = _load_light_retriever()
    index = tmp_path / "lightrag_cache"
    service = module.LightRAGService(
        {
            "working_dir": str(index),
            "llm_model": "phi3:mini",
            "enable_llm_cache": False,
            "seed": 42,
            "lightrag_mode": "hybrid",
        }
    )
    assert service.rag.kwargs["enable_llm_cache"] is False
    assert service.rag.kwargs["working_dir"] == str(index)
    assert service.rag.kwargs["llm_model_func"] is not module._ollama_model_complete

    result = asyncio.run(service.search("What is ginkgo?", num=5, mode="mix"))
    assert [name for name, _, _ in service.rag.calls] == ["aquery_llm"]
    query, param = service.rag.calls[0][1], service.rag.calls[0][2]
    assert query == "What is ginkgo?"
    assert param.mode == "mix"
    assert param.top_k == 5
    assert param.chunk_top_k == 5
    assert result[0]["contents"] == "model answer"
    assert result[0]["contexts"] == ["chunk text"]
    assert result[0]["retrieved_chunks"][0]["chunk_id"] == "chunk-1"
    assert result[0]["retrieved_chunks"][0]["full_doc_id"] == "doc-1"

    app_service = module.LightRAGService({"working_dir": str(tmp_path / "app-index")})
    assert app_service.rag.kwargs["enable_llm_cache"] is True
    assert app_service.rag.kwargs["llm_model_func"] is module._ollama_model_complete
