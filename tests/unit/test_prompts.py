"""Prompt construction for the small local model. No Ollama required."""

import os
import sys
import unittest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../../backend/src")))

from prompts import (  # noqa: E402
    ABSTAIN_EN,
    ABSTAIN_ES,
    CHUNK_TOKEN_BUDGET,
    DEFAULT_TOP_K,
    GENERATION,
    build_lightrag_system_prompt,
    build_naive_messages,
    detect_language,
    lightrag_query_limits,
    query_role_llm_kwargs,
)

QUERY_EN = "What cells or structures are found in the retina?"
QUERY_ES = "¿Qué células hay en la retina?"
CHUNK = {
    "id": "chunk-9f3a",
    "source": "retina-notes.md",
    "text": "# Photoreceptors\nPhotoreceptors are the cells found in the retina.",
}

# Strings the default LightRAG answer prompt shows as examples. A 3.8B model copies them.
FORBIDDEN = (
    "Document Title One",
    "Document Title Two",
    "Document Title Three",
    "Document Title",
    "[Document Chunk with reference_id]",
    "### References",
)


def _joined(messages):
    return "\n".join(message["content"] for message in messages)


class AnswerPromptTests(unittest.TestCase):
    def test_question_appears_once_in_naive_messages(self):
        messages = build_naive_messages([CHUNK], QUERY_EN)
        self.assertEqual([message["role"] for message in messages], ["system", "user"])
        self.assertEqual(messages[1]["content"], QUERY_EN)
        self.assertNotIn(QUERY_EN, messages[0]["content"])
        self.assertEqual(_joined(messages).count(QUERY_EN), 1)
        self.assertNotIn("Question:", messages[0]["content"])

    def test_lightrag_template_leaves_the_question_to_the_user_message(self):
        for mode in ("hybrid", "mix", "local", "global", "naive"):
            prompt = build_lightrag_system_prompt(QUERY_EN, mode)
            self.assertNotIn(QUERY_EN, prompt)

    def test_language_instruction_and_abstention(self):
        english = build_naive_messages([CHUNK], QUERY_EN)[0]["content"]
        self.assertIn("same language", english)
        self.assertIn("English", english)
        self.assertIn(ABSTAIN_EN, english)
        self.assertNotIn(ABSTAIN_ES, english)

        spanish = build_naive_messages([CHUNK], QUERY_ES)[0]["content"]
        self.assertIn("español", spanish)
        self.assertIn("mismo idioma", spanish)
        self.assertIn(ABSTAIN_ES, spanish)
        self.assertNotIn(ABSTAIN_EN, spanish)

        lightrag_es = build_lightrag_system_prompt(QUERY_ES, "hybrid")
        self.assertIn("español", lightrag_es)
        self.assertIn(ABSTAIN_ES, lightrag_es)

    def test_unaccented_spanish_is_detected(self):
        self.assertEqual(detect_language("Cual es la politica de revision de codigo?"), "es")
        self.assertEqual(detect_language(QUERY_EN), "en")
        self.assertEqual(detect_language(QUERY_ES), "es")

    def test_no_placeholder_example_text(self):
        blobs = [
            _joined(build_naive_messages([CHUNK], QUERY_EN)),
            _joined(build_naive_messages([CHUNK], QUERY_ES)),
            build_lightrag_system_prompt(QUERY_EN, "hybrid"),
            build_lightrag_system_prompt(QUERY_ES, "naive"),
        ]
        for blob in blobs:
            for fragment in FORBIDDEN:
                self.assertNotIn(fragment, blob)

    def test_naive_context_uses_real_chunk_identifiers(self):
        system = build_naive_messages([CHUNK], QUERY_EN)[0]["content"]
        self.assertIn("retina-notes.md", system)
        self.assertIn("chunk-9f3a", system)
        self.assertIn("Photoreceptors", system)
        self.assertIn("Photoreceptors are the cells found in the retina.", system)

    def test_lightrag_slots_match_the_installed_formatter(self):
        hybrid = build_lightrag_system_prompt(QUERY_EN, "hybrid")
        rendered = hybrid.format(
            response_type="Multiple Paragraphs",
            user_prompt="",
            context_data="CONTEXT_BODY",
        )
        self.assertIn("CONTEXT_BODY", rendered)
        self.assertNotIn("Multiple Paragraphs", rendered)
        self.assertNotIn(QUERY_EN, rendered)
        with self.assertRaises(KeyError):
            hybrid.format(response_type="", user_prompt="", content_data="nope")

        naive = build_lightrag_system_prompt(QUERY_EN, "naive")
        rendered_naive = naive.format(
            response_type="Multiple Paragraphs",
            user_prompt="",
            content_data="NAIVE_BODY",
        )
        self.assertIn("NAIVE_BODY", rendered_naive)
        with self.assertRaises(KeyError):
            naive.format(response_type="", user_prompt="", context_data="nope")

    def test_generation_options_are_bounded_and_shared(self):
        options = GENERATION.ollama_options()
        self.assertEqual(options["temperature"], 0)
        self.assertEqual(options["seed"], 42)
        self.assertEqual(options["num_predict"], 256)
        self.assertEqual(options["num_ctx"], 4096)
        self.assertGreaterEqual(
            options["num_ctx"],
            CHUNK_TOKEN_BUDGET * DEFAULT_TOP_K + options["num_predict"],
        )

        limits = lightrag_query_limits()
        self.assertEqual(limits["max_total_tokens"], GENERATION.max_prompt_tokens)
        self.assertLess(
            limits["max_entity_tokens"] + limits["max_relation_tokens"] + CHUNK_TOKEN_BUDGET * DEFAULT_TOP_K,
            limits["max_total_tokens"],
        )
        self.assertLessEqual(
            limits["max_total_tokens"] + GENERATION.num_predict + GENERATION.prompt_overhead_tokens,
            GENERATION.num_ctx,
        )
        self.assertEqual(query_role_llm_kwargs(), {"options": options})


if __name__ == "__main__":
    unittest.main()
