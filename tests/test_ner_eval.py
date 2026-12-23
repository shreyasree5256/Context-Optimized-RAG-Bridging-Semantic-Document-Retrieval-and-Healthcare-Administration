import importlib.util
import json
import os
import unittest
from collections import Counter

import medical_highlighting as mh

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(HERE)
EVAL_SCRIPT = os.path.join(HERE, "eval", "eval_ner.py")


def load_eval_module():
    spec = importlib.util.spec_from_file_location("eval_ner", EVAL_SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


eval_ner = load_eval_module()


class GoldSetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = eval_ner.load_gold()

    def test_size_and_mix(self):
        self.assertGreaterEqual(len(self.rows), 60)
        sources = Counter(row["source"].split(":")[0] for row in self.rows)
        for source in ("hospital_doc", "patient_report", "general_health", "trap"):
            self.assertGreaterEqual(sources[source], 10, source)
        self.assertEqual(len({row["id"] for row in self.rows}), len(self.rows))

    def test_spans_are_valid_and_non_overlapping(self):
        for row in self.rows:
            spans = sorted(row["spans"])
            for start, end, label in spans:
                self.assertIn(label, mh.CATEGORIES, row["id"])
                self.assertEqual(row["text"][start:end].strip(), row["text"][start:end])
            for (_, end, _), (start, _, _) in zip(spans, spans[1:]):
                self.assertLessEqual(end, start, row["id"])

    def test_hospital_sentences_name_an_existing_document(self):
        for row in self.rows:
            if row["source"].startswith("hospital_doc:"):
                name = row["source"].split(":", 1)[1]
                self.assertTrue(
                    os.path.isfile(os.path.join(PROJECT_ROOT, "data", "documents", name)), name
                )

    def test_out_of_lexicon_terms_are_not_in_the_lexicons(self):
        lexicon = set()
        for _, terms, abbreviations in mh.LEXICONS:
            for term in terms:
                lexicon |= mh.term_variants(term)
            lexicon |= {abbreviation.lower() for abbreviation in abbreviations}
        ool_rows = [row for row in self.rows if row.get("subset") == "out_of_lexicon"]
        self.assertGreaterEqual(len(ool_rows), 10)
        for row in ool_rows:
            for term in row["ool_terms"]:
                self.assertIn(term, row["text"])
                self.assertNotIn(term.lower(), lexicon, f"{row['id']}: {term} leaked into a lexicon")


class MetricTests(unittest.TestCase):
    def test_resolve_entities_in_order(self):
        text = "ECG then ECG again"
        self.assertEqual(
            eval_ner.resolve_entities(text, [["ECG", "test"], ["ECG", "test"]]),
            [(0, 3, "test"), (9, 12, "test")],
        )
        with self.assertRaises(ValueError):
            eval_ner.resolve_entities(text, [["MRI", "test"]])

    def test_exact_and_relaxed_matching(self):
        gold = [(0, 10, "disease"), (20, 25, "drug")]
        predicted = [(0, 10, "disease"), (18, 25, "drug"), (30, 35, "test")]
        tp, fp, fn = eval_ner.match_counts(gold, predicted)
        self.assertEqual((tp["disease"], tp["drug"], fp["drug"], fp["test"], fn["drug"]), (1, 0, 1, 1, 1))
        tp, fp, fn = eval_ner.match_counts(gold, predicted, relaxed=True)
        self.assertEqual((tp["disease"], tp["drug"], fp["test"], sum(fn.values())), (1, 1, 1, 0))

    def test_relaxed_matching_is_one_to_one_and_label_aware(self):
        gold = [(0, 10, "disease")]
        predicted = [(0, 4, "disease"), (5, 10, "disease"), (0, 10, "symptom")]
        tp, fp, fn = eval_ner.match_counts(gold, predicted, relaxed=True)
        self.assertEqual((tp["disease"], fp["disease"], fp["symptom"], fn["disease"]), (1, 1, 1, 0))

    def test_score_micro_and_zero_division(self):
        rows = [{"id": "x", "spans": [(0, 3, "drug")]}]
        table = eval_ner.score(rows, {"x": [(0, 3, "drug"), (4, 6, "test")]}, categories=["drug", "test"])
        self.assertEqual(table["drug"]["f1"], 1.0)
        self.assertEqual(table["test"]["precision"], 0.0)
        self.assertEqual(table["test"]["recall"], 0.0)
        self.assertAlmostEqual(table["micro"]["precision"], 0.5)
        self.assertAlmostEqual(table["micro"]["recall"], 1.0)


@unittest.skipUnless(
    mh.trained_model_available(), "trained BC5CDR model is not available"
)
class EvaluationRunTests(unittest.TestCase):
    def test_trained_layer_improves_out_of_lexicon_recall(self):
        results = eval_ner.run()
        self.assertEqual(results["sentences"], len(eval_ner.load_gold()))
        baseline = results["systems"]["a_lexicon_regex_general"]["by_subset"]["out_of_lexicon"]
        layered = results["systems"]["b_full_layered"]["by_subset"]["out_of_lexicon"]
        for label in ("drug", "disease"):
            self.assertGreater(
                layered["relaxed"][label]["recall"], baseline["relaxed"][label]["recall"], label
            )
        json.dumps(results)  # serialisable for --json


if __name__ == "__main__":
    unittest.main()
