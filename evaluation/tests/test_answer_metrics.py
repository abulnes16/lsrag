"""Hand-checked cases for the offline answer metrics."""

from __future__ import annotations

import csv
import contextlib
import io
import json
import unittest
from pathlib import Path

from evaluation.answer_metrics import (
    exact_match,
    is_failed_answer,
    normalize_answer,
    rouge_l_f1,
    score_answer,
    strip_references_block,
    token_f1,
    word_count,
)
from evaluation.recompute import (
    build_report,
    discover_result_files,
    format_summary_table,
    match_questions_file,
    write_outputs,
)
from evaluation.__main__ import main

REPO = Path(__file__).resolve().parents[2]


class NormalizeTests(unittest.TestCase):
    def test_lowercase_punctuation_articles_and_whitespace(self):
        self.assertEqual(normalize_answer("Hello,   World!"), "hello world")
        self.assertEqual(normalize_answer("It's a test."), "its test")
        self.assertEqual(normalize_answer("the, cat"), "cat")
        self.assertEqual(normalize_answer("(the)"), "")
        self.assertEqual(normalize_answer("a\n\n  the   cat"), "cat")
        self.assertEqual(normalize_answer("THE"), "")
        self.assertEqual(normalize_answer("The Café,  please!"), "café please")

    def test_accents_are_kept_and_nfc_matches_nfd(self):
        nfd = "Cafe\u0301"
        self.assertEqual(normalize_answer(nfd), "café")
        self.assertEqual(normalize_answer(nfd), normalize_answer("café"))
        self.assertEqual(normalize_answer("El NIÑO"), "el niño")
        self.assertNotEqual(normalize_answer("niño"), "nino")
        # SQuAD punctuation is ASCII, so an en dash stays in the token.
        self.assertEqual(normalize_answer("1947–1991"), "1947–1991")

    def test_articles_are_whole_tokens_only(self):
        self.assertEqual(normalize_answer("theater"), "theater")
        self.assertEqual(normalize_answer("another"), "another")
        self.assertEqual(normalize_answer("a/an"), "aan")
        self.assertEqual(normalize_answer("well-known"), "wellknown")

    def test_spanish_articles_are_optional(self):
        text = "El gato y la casa"
        self.assertEqual(normalize_answer(text), "el gato y la casa")
        self.assertEqual(
            normalize_answer(text, drop_spanish_articles=True),
            "gato y casa",
        )
        self.assertEqual(normalize_answer("A una casa"), "una casa")
        self.assertEqual(normalize_answer("A una casa", drop_spanish_articles=True), "casa")
        self.assertEqual(
            normalize_answer("Los unos y las unas", drop_spanish_articles=True),
            "y",
        )
        self.assertEqual(normalize_answer("EL GATO", drop_spanish_articles=True), "gato")
        self.assertEqual(normalize_answer("Unas casas", drop_spanish_articles=True), "casas")
        # A prefix of an article is not an article. ``lo`` is not in the list.
        self.assertEqual(normalize_answer("ellos", drop_spanish_articles=True), "ellos")
        self.assertEqual(normalize_answer("unanimidad", drop_spanish_articles=True), "unanimidad")
        self.assertEqual(
            normalize_answer("lo importante", drop_spanish_articles=True),
            "lo importante",
        )


class ExactMatchAndF1Tests(unittest.TestCase):
    def test_exact_match_and_partial_overlap(self):
        self.assertEqual(
            exact_match("The cat sat on the mat.", "the cat sat on the mat"),
            1.0,
        )
        # pred: cat sat on mat (4). ref: cat is on mat (4). overlap 3.
        self.assertEqual(
            token_f1("The cat sat on the mat.", "The cat is on the mat."),
            0.75,
        )
        self.assertEqual(
            exact_match("The cat sat on the mat.", "The cat is on the mat."),
            0.0,
        )

    def test_bag_of_words_ignores_order_and_counts_duplicates(self):
        self.assertEqual(token_f1("dog cat", "cat dog"), 1.0)
        # pred cat,cat,dog (3) vs cat,cat (2): overlap 2, P=2/3, R=1, F1=0.8.
        self.assertEqual(token_f1("cat cat dog", "cat cat"), 0.8)

    def test_empty_strings_follow_squad(self):
        self.assertEqual(exact_match("", ""), 1.0)
        self.assertEqual(token_f1("", ""), 1.0)
        self.assertEqual(token_f1("", "hello"), 0.0)
        self.assertEqual(exact_match("the", "a"), 1.0)
        self.assertEqual(token_f1("the", "an"), 1.0)

    def test_max_over_references_not_the_first_or_the_mean(self):
        self.assertEqual(exact_match("Paris", ["London", "Paris"]), 1.0)
        self.assertEqual(exact_match("Paris", ["London", "Berlin"]), 0.0)
        # paris/is/pretty vs paris: overlap 1, P=1/3, R=1, F1=0.5.
        # The other reference has no overlap, so the max is 0.5 rather than 0.
        self.assertAlmostEqual(
            token_f1("Paris is pretty", ["Berlin", "Paris"]),
            0.5,
        )
        self.assertEqual(
            token_f1("paris", ["completely different words here now", "paris"]),
            1.0,
        )
        self.assertEqual(token_f1("paris", ["paris", "zzz"]), 1.0)
        self.assertEqual(token_f1("", ["something", ""]), 1.0)

    def test_nfc_reference_matches_nfd_prediction(self):
        self.assertEqual(exact_match("Cafe\u0301", "café"), 1.0)
        self.assertEqual(token_f1("Cafe\u0301", "café"), 1.0)

    def test_spanish_articles_change_f1(self):
        prediction = "El ozono se destruye"
        reference = "La destrucción del ozono"
        # Four tokens each, only "ozono" shared: P=R=1/4, F1=0.25.
        self.assertEqual(token_f1(prediction, reference), 0.25)
        # Articles removed: three tokens each, still one shared: F1=1/3.
        self.assertAlmostEqual(
            token_f1(prediction, reference, drop_spanish_articles=True),
            1 / 3,
        )


class RougeLTests(unittest.TestCase):
    def test_identical_and_partial_lcs(self):
        self.assertEqual(
            rouge_l_f1("the cat sat on the mat", "the cat sat on the mat"),
            1.0,
        )
        # LCS is "the cat on the mat" (5). Both sides have 6 tokens, so F1=5/6.
        self.assertAlmostEqual(
            rouge_l_f1("the cat sat on the mat", "the cat is on the mat"),
            5 / 6,
        )
        # Equal precision and recall of 3/4, so F1 is 0.75.
        self.assertEqual(rouge_l_f1("a b c d", "a x c d"), 0.75)

    def test_order_matters_and_empty_is_zero(self):
        # Token F1 of this pair is 1. LCS length is 1, so ROUGE-L F1 is 0.5.
        self.assertEqual(token_f1("dog cat", "cat dog"), 1.0)
        self.assertEqual(rouge_l_f1("dog cat", "cat dog"), 0.5)
        self.assertEqual(rouge_l_f1("", ""), 0.0)
        self.assertEqual(rouge_l_f1("", "hello"), 0.0)
        self.assertEqual(rouge_l_f1("", ["something", ""]), 0.0)

    def test_unicode_tokens_keep_accents_and_split_on_hyphen(self):
        self.assertEqual(rouge_l_f1("café", "cafe\u0301"), 1.0)
        self.assertEqual(rouge_l_f1("café", "cafe"), 0.0)
        self.assertEqual(rouge_l_f1("año", "a o"), 0.0)
        self.assertEqual(rouge_l_f1("well-known", "well known"), 1.0)
        self.assertEqual(rouge_l_f1("well-known", "wellknown"), 0.0)
        self.assertEqual(exact_match("well-known", "wellknown"), 1.0)
        self.assertEqual(exact_match("well-known", "well known"), 0.0)
        self.assertEqual(exact_match("a/an", "aan"), 1.0)
        self.assertEqual(rouge_l_f1("a/an", "aan"), 0.0)

    def test_max_over_references(self):
        # "the cat sat here" shares the subsequence cat,sat (2/4 recall).
        # Precision is 1, so F1 = 2/3. The other reference shares nothing.
        self.assertAlmostEqual(
            rouge_l_f1("cat sat", ["dog ran away", "the cat sat here"]),
            2 / 3,
        )


class StripReferencesTests(unittest.TestCase):
    def test_trailing_heading_levels_and_case(self):
        for heading in (
            "### References",
            "### References:",
            "#### References: (chunks)",
            "# References",
            "###### References",
            "### references:",
            "### REFERENCES",
            "###References",
            "###  References",
            "### References ###",
        ):
            text = f"The answer is yes.\n{heading}\n[1] something"
            self.assertEqual(strip_references_block(text), "The answer is yes.")

    def test_windows_newlines_and_absence_of_a_heading(self):
        self.assertEqual(strip_references_block("line1\r\nline2"), "line1\r\nline2")
        self.assertEqual(
            strip_references_block("Answer\r\n### References\r\n[1] x"),
            "Answer",
        )
        untouched = (
            "See the references in the paper for more.",
            "The ### references are inline not a heading",
            "**References:**\nfoo",
            "### Answers and References:\nfoo",
            "### Referenced documents\nfoo",
            "####### References\nnope",
            "- ### References\n[1] kept because the hashes are not a heading",
        )
        for text in untouched:
            self.assertEqual(strip_references_block(text), text)

    def test_block_only_answer_and_cut_from_the_first_heading(self):
        self.assertEqual(strip_references_block("### References\nonly refs"), "")
        text = "Keep this.\n### References\nDrop this.\n### References\nStill dropped."
        self.assertEqual(strip_references_block(text), "Keep this.")

    def test_raw_and_stripped_scores_diverge(self):
        prediction = "No idea.\n### References\nYes ginkgo is a natural stimulant."
        reference = "Yes, ginkgo is a natural stimulant."
        scores = score_answer(prediction, reference)
        # Raw SQuAD tokens keep "references" and drop the article "a":
        # 8 prediction tokens, 5 reference tokens, overlap 5, F1 = 10/13.
        self.assertAlmostEqual(scores["token_f1_raw"], 10 / 13)
        self.assertEqual(scores["token_f1_stripped"], 0.0)
        self.assertEqual(scores["exact_match_raw"], 0.0)
        self.assertEqual(scores["exact_match_stripped"], 0.0)
        # ROUGE keeps the article. LCS covers the 6 reference tokens out of 9.
        self.assertAlmostEqual(scores["rouge_l_raw"], 0.8)
        self.assertEqual(scores["rouge_l_stripped"], 0.0)
        self.assertEqual(scores["words_raw"], 10.0)
        self.assertEqual(scores["words_stripped"], 2.0)
        self.assertEqual(word_count(prediction), 10)
        self.assertEqual(word_count(strip_references_block(prediction)), 2)


class FailureExclusionTests(unittest.TestCase):
    def test_failure_predicate(self):
        self.assertTrue(is_failed_answer("ERROR: timeout"))
        self.assertTrue(is_failed_answer("  ERROR: boom"))
        self.assertTrue(is_failed_answer(""))
        self.assertTrue(is_failed_answer(" \n\t "))
        self.assertTrue(is_failed_answer(None))
        self.assertFalse(is_failed_answer("error: lowercase"))
        self.assertFalse(is_failed_answer("Not an ERROR: inside"))
        self.assertFalse(is_failed_answer("0"))
        self.assertFalse(is_failed_answer("### References\nYes"))

    def test_failed_rows_are_omitted_from_means_and_not_scored_zero(self):
        # "ERROR: yes" would score 2/3 against "yes" if it were included.
        self.assertAlmostEqual(token_f1("ERROR: yes", "yes"), 2 / 3)
        questions = [
            {"query": "q1", "reference": "yes", "category": "cat_a"},
            {"query": "q2", "reference": "yes", "category": "cat_a"},
            {"query": "q3", "reference": "yes", "category": "cat_a"},
            {"query": "q4", "reference": "yes", "category": "cat_b"},
        ]
        details = [
            {"query": "q1", "reference": "yes", "category": "cat_a",
             "variants": {"naive": {"answer": "yes"}}},
            {"query": "q2", "reference": "yes", "category": "cat_a",
             "variants": {"naive": {"answer": "ERROR: yes"}}},
            {"query": "q3", "reference": "yes", "category": "cat_a",
             "variants": {"naive": {"answer": "   "}}},
            {"query": "q4", "reference": "yes", "category": "cat_b",
             "variants": {"naive": {"answer": "no"}}},
        ]
        report = build_report(
            details,
            questions,
            dataset="sample",
            results_file="sample.json",
            questions_file="questions.json",
        )
        rows = report["rows"]
        self.assertIsNone(rows[1]["exact_match_raw"])
        self.assertIsNone(rows[1]["token_f1_raw"])
        self.assertIsNone(rows[2]["words_raw"])
        self.assertEqual(rows[1]["failure_reason"], "error")
        self.assertEqual(rows[2]["failure_reason"], "empty")
        self.assertFalse(rows[0]["failed"])
        self.assertEqual(rows[0]["exact_match_raw"], 1.0)

        overall = report["summary"]["overall"]["naive"]
        # Scored answers are "yes" (1) and "no" (0). Counting either failure as 0
        # would pull the mean from 0.5 down to 0.25.
        self.assertEqual(overall["n_total"], 4)
        self.assertEqual(overall["n_failed"], 2)
        self.assertEqual(overall["n_error"], 1)
        self.assertEqual(overall["n_empty"], 1)
        self.assertEqual(overall["n_scored"], 2)
        self.assertEqual(overall["fail_rate"], 0.5)
        self.assertEqual(overall["exact_match_raw"], 0.5)
        self.assertEqual(overall["exact_match_stripped"], 0.5)

        factual = report["summary"]["by_category"]["cat_a"]["naive"]
        self.assertEqual(factual["n_total"], 3)
        self.assertEqual(factual["n_failed"], 2)
        self.assertEqual(factual["fail_rate"], 2 / 3)
        self.assertEqual(factual["exact_match_raw"], 1.0)
        other = report["summary"]["by_category"]["cat_b"]["naive"]
        self.assertEqual(other["exact_match_raw"], 0.0)
        self.assertEqual(other["n_failed"], 0)

    def test_all_failed_means_are_null_not_zero(self):
        questions = [
            {"query": "q1", "reference": "yes", "category": "cat_a"},
            {"query": "q2", "reference": "yes", "category": "cat_a"},
        ]
        details = [
            {"query": "q1", "reference": "yes", "category": "cat_a",
             "variants": {"naive": {"answer": "ERROR: down"}}},
            {"query": "q2", "reference": "yes", "category": "cat_a",
             "variants": {"naive": {"answer": ""}}},
        ]
        report = build_report(
            details,
            questions,
            dataset="sample",
            results_file="sample.json",
            questions_file="questions.json",
        )
        stats = report["summary"]["overall"]["naive"]
        self.assertEqual(stats["n_scored"], 0)
        self.assertEqual(stats["fail_rate"], 1.0)
        self.assertIsNone(stats["exact_match_raw"])
        self.assertIsNone(stats["token_f1_stripped"])
        self.assertIsNone(stats["rouge_l_raw"])
        self.assertIsNone(stats["words_stripped"])
        self.assertIsNone(stats["references_block_rate"])
        text = format_summary_table(report)
        self.assertIn("n/a", text)

    def test_references_only_answer_is_scored_and_block_rate_ignores_failures(self):
        questions = [
            {"query": "q1", "reference": "Yes", "category": "cat_a"},
            {"query": "q2", "reference": "Yes", "category": "cat_a"},
        ]
        details = [
            {"query": "q1", "reference": "Yes", "category": "cat_a",
             "variants": {"naive": {"answer": "### References\nYes"}}},
            {"query": "q2", "reference": "Yes", "category": "cat_a",
             "variants": {"local": {"answer": "ERROR: boom\n### References\nYes"},
                          "naive": {"answer": "No.\n### References\nignored"}}},
        ]
        report = build_report(
            details,
            questions,
            dataset="sample",
            results_file="sample.json",
            questions_file="questions.json",
        )
        naive = report["summary"]["overall"]["naive"]
        # Both naive answers are scored. The references-only one has stripped F1 0.
        self.assertEqual(naive["n_failed"], 0)
        self.assertEqual(naive["n_scored"], 2)
        self.assertEqual(naive["references_block_rate"], 1.0)
        self.assertEqual(naive["token_f1_stripped"], 0.0)
        naive_raw = [
            row["token_f1_raw"] for row in report["rows"] if row["system"] == "naive"
        ]
        self.assertAlmostEqual(naive_raw[0], 2 / 3)
        local_rows = [row for row in report["rows"] if row["system"] == "local"]
        # q1 has no local answer, so it is an empty failure and is not scored.
        self.assertEqual(local_rows[0]["failure_reason"], "empty")
        self.assertFalse(local_rows[0]["had_references_block"])
        self.assertIsNone(local_rows[0]["token_f1_raw"])
        # q2's local answer quotes the reference inside an ERROR prefix and a
        # references block. The overlap is real, and it still must not be scored.
        self.assertEqual(local_rows[1]["failure_reason"], "error")
        self.assertTrue(local_rows[1]["had_references_block"])
        self.assertIsNone(local_rows[1]["token_f1_raw"])
        local = report["summary"]["overall"]["local"]
        self.assertEqual(local["n_failed"], 2)
        self.assertEqual(local["n_scored"], 0)
        self.assertIsNone(local["token_f1_raw"])
        self.assertIsNone(local["references_block_rate"])

    def test_question_file_reference_wins_and_spanish_flag_is_applied(self):
        questions = [{"query": "q1", "reference": "gato", "category": "from_questions"}]
        details = [{
            "query": "q1",
            "reference": "WRONG",
            "category": "from_results",
            "variants": {"naive": {"answer": "El gato"}},
        }]
        report = build_report(
            details,
            questions,
            dataset="sample",
            results_file="sample.json",
            questions_file="questions.json",
            drop_spanish_articles=True,
        )
        self.assertEqual(report["reference_mismatches"], 1)
        self.assertEqual(report["rows"][0]["category"], "from_questions")
        self.assertEqual(report["rows"][0]["reference"], "gato")
        self.assertEqual(report["rows"][0]["exact_match_raw"], 1.0)
        english = build_report(
            details,
            questions,
            dataset="sample",
            results_file="sample.json",
            questions_file="questions.json",
            drop_spanish_articles=False,
        )
        self.assertAlmostEqual(english["rows"][0]["token_f1_raw"], 2 / 3)

    def test_multi_reference_list_and_model_group(self):
        questions = [{
            "query": "q1",
            "reference": ["London", "Paris"],
            "category": "where",
        }]
        details = [{
            "query": "q1",
            "reference": ["London", "Paris"],
            "category": "where",
            "models": {
                "reduced": {"answer": "Paris"},
                "base": {"answer": "Berlin"},
            },
        }]
        report = build_report(
            details,
            questions,
            dataset="capacity",
            results_file="capacity.json",
            questions_file="questions.json",
        )
        self.assertEqual(report["group"], "models")
        by_system = {row["system"]: row for row in report["rows"]}
        self.assertEqual(by_system["reduced"]["exact_match_raw"], 1.0)
        self.assertEqual(by_system["base"]["exact_match_raw"], 0.0)
        self.assertEqual(report["summary"]["overall"]["reduced"]["rouge_l_raw"], 1.0)


class ReportOutputTests(unittest.TestCase):
    def test_cli_writes_csv_and_json_without_zeroing_failures(self):
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            questions = [
                {"query": "q1", "reference": "yes", "category": "cat_a"},
                {"query": "q2", "reference": ["no", "yes"], "category": "cat_b"},
            ]
            results = {
                "details": [
                    {"query": "q1", "reference": "yes", "category": "cat_a",
                     "variants": {"naive": {"answer": "yes"},
                                  "mix": {"answer": ""}}},
                    {"query": "q2", "reference": ["no", "yes"], "category": "cat_b",
                     "variants": {"naive": {"answer": "Maybe.\n### References\nyes"},
                                  "mix": {"answer": "ERROR: boom"}}},
                ]
            }
            questions_path = tmp_path / "questions.json"
            results_path = tmp_path / "sample_results_final.json"
            questions_path.write_text(json.dumps(questions), encoding="utf-8")
            results_path.write_text(json.dumps(results), encoding="utf-8")
            output_dir = tmp_path / "out"
            with contextlib.redirect_stdout(io.StringIO()):
                code = main([
                    "--results", str(results_path),
                    "--questions", str(questions_path),
                    "--output-dir", str(output_dir),
                    "--repo", str(tmp_path),
                ])
            self.assertEqual(code, 0)
            summary = json.loads(
                (output_dir / "sample_results_final" / "summary.json").read_text(encoding="utf-8")
            )
            self.assertEqual(summary["group"], "variants")
            self.assertFalse(summary["drop_spanish_articles"])
            self.assertEqual(summary["reference_mismatches"], 0)
            naive = summary["overall"]["naive"]
            mix = summary["overall"]["mix"]
            self.assertEqual(naive["n_failed"], 0)
            self.assertEqual(naive["n_scored"], 2)
            self.assertEqual(naive["exact_match_raw"], 0.5)
            self.assertEqual(mix["n_failed"], 2)
            self.assertEqual(mix["n_empty"], 1)
            self.assertEqual(mix["n_error"], 1)
            self.assertIsNone(mix["token_f1_stripped"])
            factual = summary["by_category"]["cat_a"]["naive"]
            self.assertEqual(factual["exact_match_raw"], 1.0)

            with (output_dir / "sample_results_final" / "per_question.csv").open(
                encoding="utf-8", newline=""
            ) as handle:
                table = list(csv.DictReader(handle))
            failed = [row for row in table if row["failed"] == "true"]
            self.assertEqual(len(failed), 2)
            for row in failed:
                self.assertEqual(row["exact_match_raw"], "")
                self.assertEqual(row["token_f1_raw"], "")
                self.assertEqual(row["rouge_l_stripped"], "")
                self.assertEqual(row["words_raw"], "")
            self.assertEqual(table[0]["exact_match_raw"], "1.000000")
            multi = [row for row in table if row["query"] == "q2" and row["system"] == "naive"][0]
            self.assertEqual(multi["reference"], "no || yes")

            combined = json.loads(
                (output_dir / "combined_summary.json").read_text(encoding="utf-8")
            )
            self.assertEqual(combined["datasets"][0]["overall"]["mix"]["fail_rate"], 1.0)
            self.assertTrue((output_dir / "combined_summary.csv").is_file())

    def test_discover_committed_files(self):
        found = discover_result_files(REPO)
        names = [path.name for path in found]
        self.assertEqual(
            names,
            [
                "evaluation_questions_results_final.json",
                "evaluation_questions_corporate_results_final.json",
                "capacity_evaluation_questions_results_final.json",
                "capacity_evaluation_questions_corporate_results_final.json",
            ],
        )
        questions = match_questions_file(found[2], REPO)
        self.assertEqual(questions.name, "evaluation_questions.json")
        corporate = match_questions_file(found[3], REPO)
        self.assertEqual(corporate.name, "evaluation_questions_corporate.json")

    def test_missing_result_file_exits(self):
        with self.assertRaises(SystemExit):
            main(["--output-dir", "unused", "--results", "missing.json"])


class WriteOutputsDirectTests(unittest.TestCase):
    def test_write_outputs_creates_expected_names(self):
        import tempfile

        questions = [{"query": "q", "reference": "yes", "category": "c"}]
        details = [{"query": "q", "reference": "yes", "category": "c",
                    "models": {"base": {"answer": "yes"}}}]
        report = build_report(
            details,
            questions,
            dataset="one",
            results_file="one.json",
            questions_file="q.json",
        )
        with tempfile.TemporaryDirectory() as tmp:
            write_outputs([report], Path(tmp))
            self.assertTrue((Path(tmp) / "one" / "per_question.json").is_file())
            self.assertTrue((Path(tmp) / "one" / "summary.csv").is_file())
            self.assertTrue((Path(tmp) / "combined_summary.json").is_file())


if __name__ == "__main__":
    unittest.main()
