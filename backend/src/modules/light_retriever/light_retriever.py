import os

from lightrag import LightRAG, QueryParam
from lightrag.llm.ollama import ollama_model_complete, ollama_embed
from lightrag.utils import EmbeddingFunc
from typing import List, Dict
from utils import get_lightrag_working_dir


def _with_ollama_seed(func, seed):
    """Forward a fixed Ollama seed without changing the app's default call."""

    async def wrapped(prompt, system_prompt=None, history_messages=None, **kwargs):
        if history_messages is None:
            history_messages = []
        options = dict(kwargs.get("options") or {})
        options.setdefault("seed", seed)
        kwargs["options"] = options
        return await func(
            prompt,
            system_prompt=system_prompt,
            history_messages=history_messages,
            **kwargs,
        )

    return wrapped


class LightRAGService:
    """
    Standalone Service for LightRAG using local Ollama models.
    """
    def __init__(self, config: dict):
        self.working_dir = config.get("working_dir", get_lightrag_working_dir())
        
        if not os.path.exists(self.working_dir):
            os.makedirs(self.working_dir)

        llm_model_func = ollama_model_complete
        if config.get("seed") is not None:
            llm_model_func = _with_ollama_seed(ollama_model_complete, config["seed"])

        # Benchmarks pass enable_llm_cache=False. The app omits it and keeps
        # LightRAG's default (cache on) so chat behavior stays the same.
        self.enable_llm_cache = config.get("enable_llm_cache", True)
            
        self.rag = LightRAG(
            working_dir=self.working_dir,
            llm_model_func=llm_model_func,
            llm_model_name=config.get("llm_model", "phi3:mini"), 
            embedding_func=EmbeddingFunc(
                embedding_dim=config.get("embed_dim", 1024),  
                max_token_size=8192,
                func=lambda texts: ollama_embed(texts, embed_model=config.get("embed_model", "mxbai-embed-large"))
            ),
            chunk_token_size=config.get("chunk_size", 300),
            chunk_overlap_token_size=config.get("chunk_overlap", 50),
            # CPU/Local GPU Optimization
            llm_model_max_async=config.get("max_async", 1),
            embedding_func_max_async=config.get("max_async", 1) * 2,
            addon_params={"timeout": config.get("timeout", 1200)},
            enable_llm_cache=self.enable_llm_cache,
        )
        
        self.query_mode = config.get("lightrag_mode", "mix")

    async def batch_search(self, query_list: List[str], num: int = 5, mode: str = None) -> List[List[Dict]]:
        batch_results = []
        for query in query_list:
            current_mode = mode or self.query_mode
            # One retrieval: aquery_llm returns the answer and the chunks from
            # the same kg/naive query. A second only_need_context pass would
            # retrieve again and could disagree with the answer's evidence.
            result = await self.rag.aquery_llm(
                query,
                param=QueryParam(mode=current_mode, top_k=num, chunk_top_k=num)
            )
            answer, chunks = _answer_and_chunks(result)
            contexts = [
                chunk["content"]
                for chunk in chunks
                if isinstance(chunk, dict) and chunk.get("content")
            ]

            batch_results.append([{
                "id": f"ollama_phi3mini_{self.query_mode}",
                "contents": answer,
                "contexts": contexts,
                "retrieved_chunks": chunks,
                "score": 1.0
            }])
            
        return batch_results

    async def search(self, query: str, num: int = 5, mode: str = None) -> List[Dict]:
        results = await self.batch_search([query], num, mode=mode)
        return results[0]


def _answer_and_chunks(result):
    """Split one aquery_llm payload into answer text and raw chunk dicts."""
    if not isinstance(result, dict):
        return "" if result is None else str(result), []

    llm_response = result.get("llm_response") or {}
    content = llm_response.get("content") if isinstance(llm_response, dict) else None
    # LightRAG <=1.4.16 catches query exceptions and returns status=failure
    # with an empty body. Raise so the harness can record a search error
    # instead of sending an empty string to Ragas. A canned no-results
    # answer still has content and is returned as the model answer.
    if result.get("status") == "failure" and not content:
        raise RuntimeError(result.get("message") or "LightRAG query failed")
    if content is None:
        answer = ""
    elif isinstance(content, str):
        answer = content
    else:
        answer = str(content)

    data = result.get("data") or {}
    chunks = data.get("chunks") if isinstance(data, dict) else None
    if not isinstance(chunks, list):
        chunks = []
    return answer, [chunk for chunk in chunks if isinstance(chunk, dict)]