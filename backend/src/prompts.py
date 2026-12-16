"""Shared answer prompts and Ollama options for a small local model.

Both NaiveRAG and LightRAG answer with the same short style. The numbers
below are the only generation settings either retriever should send to Ollama
for the final answer.

phi3:mini (Ollama's 4k tag) is a 3.8B model whose trained context is 4096
tokens. The published GGUF metadata also reports a RoPE-scaled
``context_length`` of 131072 with ``original_context_length`` 4096; staying
at 4096 matches the trained window and still fits the retrieval depth used
here (top 5 chunks of about 300 tokens, plus a short graph excerpt).

``num_predict`` is reserved inside that window. LightRAG counts tokens with
tiktoken, which does not match phi3's tokenizer, so ``prompt_overhead_tokens``
keeps the rendered prompt under ``num_ctx`` when those counts disagree.
"""

from __future__ import annotations

import re
from dataclasses import dataclass


ABSTAIN_EN = "I don't know based on the provided documents."
ABSTAIN_ES = "No lo sé a partir de los documentos proporcionados."

# Retrieval depth these budgets are sized for. LightRAG chunks are 300 tokens
# and NaiveRAG chunks are 200 words; top_k is 5 in both services.
CHUNK_TOKEN_BUDGET = 300
DEFAULT_TOP_K = 5


@dataclass(frozen=True)
class GenerationSettings:
    """Ollama chat options and the LightRAG token caps that must fit inside them."""

    temperature: int = 0
    seed: int = 42
    num_predict: int = 256
    num_ctx: int = 4096
    prompt_overhead_tokens: int = 512
    max_entity_tokens: int = 500
    max_relation_tokens: int = 500

    @property
    def max_prompt_tokens(self) -> int:
        """Budget for the rendered prompt plus the question, excluding the completion."""
        return self.num_ctx - self.num_predict - self.prompt_overhead_tokens

    def ollama_options(self) -> dict:
        return {
            "temperature": self.temperature,
            "seed": self.seed,
            "num_predict": self.num_predict,
            "num_ctx": self.num_ctx,
        }


GENERATION = GenerationSettings()

# Distinctive function words. A couple of Spanish markers must outnumber
# English ones; accented characters and opening punctuation decide immediately.
_ES_MARKERS = {
    "qué",
    "cómo",
    "cuál",
    "cuáles",
    "dónde",
    "cuándo",
    "quién",
    "quienes",
    "por",
    "del",
    "los",
    "las",
    "una",
    "unos",
    "unas",
    "es",
    "son",
    "está",
    "están",
    "para",
    "con",
    "sobre",
    "hay",
    "el",
    "la",
    "un",
    "de",
    "en",
    "que",
    "como",
    "donde",
    "cuando",
    "quien",
    "cual",
}
_EN_MARKERS = {
    "what",
    "how",
    "which",
    "where",
    "when",
    "who",
    "why",
    "the",
    "is",
    "are",
    "of",
    "to",
    "in",
    "on",
    "for",
    "and",
    "does",
    "do",
    "did",
    "was",
    "were",
    "should",
    "can",
    "with",
}


def detect_language(query: str) -> str:
    """Return ``es`` or ``en`` for the question's language."""
    if re.search(r"[áéíóúüñ¿¡]", query, re.IGNORECASE):
        return "es"
    tokens = re.findall(r"[a-záéíóúüñ]+", query.lower())
    spanish = sum(1 for token in tokens if token in _ES_MARKERS)
    english = sum(1 for token in tokens if token in _EN_MARKERS)
    if spanish >= 2 and spanish > english:
        return "es"
    return "en"


def build_answer_instructions(query: str) -> str:
    """Instructions shared by both retrievers. The question itself is not included."""
    if detect_language(query) == "es":
        return (
            "Responde usando solo el contexto de abajo.\n"
            "Da la respuesta primero, en 1 a 3 oraciones.\n"
            "Responde en español, el mismo idioma de la pregunta.\n"
            "Si el contexto no contiene la respuesta, responde exactamente con esta frase y nada más: "
            f"{ABSTAIN_ES}\n"
            "Cita en línea el nombre de archivo, el encabezado o el id de fragmento que aparece en el contexto. "
            "Usa solo identificadores que aparezcan ahí.\n"
            "No agregues una lista de fuentes al final."
        )
    return (
        "Answer using only the context below.\n"
        "Give the answer first, in 1 to 3 sentences.\n"
        "Answer in English, the same language as the question.\n"
        "If the context does not contain the answer, reply with exactly this sentence and nothing else: "
        f"{ABSTAIN_EN}\n"
        "Cite the file name, heading, or chunk id shown in the context inline. "
        "Use only identifiers that appear there.\n"
        "Do not add a separate list of sources at the end."
    )


def _heading_from_text(text: str) -> str | None:
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.startswith("#"):
            heading = stripped.lstrip("#").strip()
            return heading or None
        return None
    return None


def chunk_label(chunk: dict) -> str:
    """Real identifiers already attached to a retrieved chunk, joined for citation."""
    parts: list[str] = []
    for key in ("source", "file", "file_path", "heading"):
        value = chunk.get(key)
        if isinstance(value, str) and value.strip():
            parts.append(value.strip())
    heading = _heading_from_text(chunk.get("text") or "")
    if heading and heading not in parts:
        parts.append(heading)
    chunk_id = chunk.get("id") or chunk.get("__id__")
    if chunk_id is not None:
        ident = str(chunk_id).strip()
        if ident and ident not in parts:
            parts.append(ident)
    return " | ".join(parts)


def format_context_chunks(chunks: list[dict]) -> str:
    blocks: list[str] = []
    for chunk in chunks:
        text = (chunk.get("text") or "").strip()
        label = chunk_label(chunk)
        if label and text:
            blocks.append(f"[{label}]\n{text}")
        elif text:
            blocks.append(text)
        elif label:
            blocks.append(f"[{label}]")
    return "\n\n".join(blocks)


def build_naive_messages(chunks: list[dict], query: str) -> list[dict]:
    """System message holds instructions and context. The user message is only the question."""
    system = build_answer_instructions(query) + "\n\nContext:\n" + format_context_chunks(chunks)
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": query},
    ]


def lightrag_context_slot(mode: str | None) -> str:
    """Placeholder LightRAG fills. Naive mode uses ``content_data``; every KG mode uses ``context_data``."""
    if mode == "naive":
        return "{content_data}"
    return "{context_data}"


def build_lightrag_system_prompt(query: str, mode: str | None) -> str:
    """Answer template passed to ``aquery(..., system_prompt=)``.

    LightRAG formats this with ``response_type``, ``user_prompt``, and either
    ``context_data`` (local, global, hybrid, mix) or ``content_data`` (naive).
    The question is not in the template: LightRAG sends it once, as the user message.
    Entity-extraction prompts are not involved.
    """
    return (
        build_answer_instructions(query)
        + "\n\nContext:\n"
        + lightrag_context_slot(mode)
        + "\n"
    )


def lightrag_query_limits() -> dict:
    """Token caps so the context LightRAG packs fits in ``num_ctx`` beside ``num_predict``."""
    return {
        "max_total_tokens": GENERATION.max_prompt_tokens,
        "max_entity_tokens": GENERATION.max_entity_tokens,
        "max_relation_tokens": GENERATION.max_relation_tokens,
    }


def query_role_llm_kwargs() -> dict:
    """Kwargs for LightRAG's query role only. Extraction and keyword roles stay on their own defaults."""
    return {"options": GENERATION.ollama_options()}
