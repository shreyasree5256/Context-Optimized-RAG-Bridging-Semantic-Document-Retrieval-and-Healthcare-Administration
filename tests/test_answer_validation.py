import unittest

from langchain_core.documents import Document

import answer_validation as av
import rag_engine


FEES = "Cardiology OPD runs Monday to Saturday, 9 AM to 1 PM. Consultation fee: Rs. 600."
OVERVIEW = "Cardiology emergency care is available 24/7. Dr. Rao heads the department."


def check(summary, passages):
    return av.check_condensed_context(summary, passages)


class CondensedContextValidationTests(unittest.TestCase):
    passages = {"cardiology.pdf, p. 2": FEES, "Hospital_Overview.pdf, p. 1": OVERVIEW}

    def test_faithful_summary_passes(self):
        summary = (
            "- Cardiology OPD: Monday to Saturday, 9 AM to 1 PM [Source: cardiology.pdf, p. 2]\n"
            "- Consultation fee: Rs. 600 [Source: cardiology.pdf, page 2]\n"
            "- Emergency cardiac care is available 24/7; Dr. Rao heads it [Source: Hospital_Overview.pdf, p. 1]"
        )
        result = check(summary, self.passages)
        self.assertTrue(result.ok, result.reasons)

    def test_rs_60_does_not_match_rs_600(self):
        result = check("- Consultation fee: Rs. 60 [Source: cardiology.pdf, p. 2]", self.passages)
        self.assertFalse(result.ok)
        self.assertIn("value_money", result.reasons)

    def test_number_must_come_from_the_cited_passage(self):
        # 600 exists in the context, but not in the passage this line cites.
        result = check("- Consultation fee: Rs. 600 [Source: Hospital_Overview.pdf, p. 1]", self.passages)
        self.assertFalse(result.ok)

    def test_cross_number_digit_fragments_are_rejected(self):
        passages = {"a.pdf": "Room 12 is on floor 34. Helpline: 040-2345 6789."}
        self.assertFalse(check("- Room 1234 [Source: a.pdf]", passages).ok)
        self.assertFalse(check("- Dial 2345 [Source: a.pdf]", passages).ok)
        self.assertTrue(check("- Helpline 040 2345 6789 [Source: a.pdf]", passages).ok)

    def test_negation_flip_is_rejected_both_ways(self):
        negative = {"a.pdf": "The pharmacy is not available on Sunday."}
        positive = {"a.pdf": "The pharmacy is available on Sunday."}
        dropped = check("- The pharmacy is available on Sunday [Source: a.pdf]", negative)
        added = check("- The pharmacy is not available on Sunday [Source: a.pdf]", positive)
        self.assertFalse(dropped.ok)
        self.assertIn("negation_dropped", dropped.reasons)
        self.assertFalse(added.ok)
        self.assertIn("negation_added", added.reasons)
        self.assertTrue(check("- Pharmacy is not available on Sunday [Source: a.pdf]", negative).ok)

    def test_dropping_only_or_except_is_rejected(self):
        passages = {"a.pdf": "Visitors are allowed only between 4 PM and 6 PM, except in the ICU."}
        result = check("- Visitors are allowed between 4 PM and 6 PM [Source: a.pdf]", passages)
        self.assertFalse(result.ok)
        self.assertIn("negation_dropped", result.reasons)

    def test_uncited_bullet_and_unknown_citation_are_rejected(self):
        uncited = check(
            "- Consultation fee: Rs. 600 [Source: cardiology.pdf, p. 2]\n- Parking is free",
            self.passages,
        )
        self.assertFalse(uncited.ok)
        self.assertIn("uncited_line", uncited.reasons)
        unknown = check("- OPD 9 AM to 1 PM [Source: invented.pdf, p. 9]", self.passages)
        self.assertIn("unknown_citation", unknown.reasons)

    def test_units_must_match(self):
        passages = {"a.pdf": "Give 500 mg paracetamol."}
        self.assertTrue(check("- Give 500mg paracetamol [Source: a.pdf]", passages).ok)
        self.assertFalse(check("- Give 500 mcg paracetamol [Source: a.pdf]", passages).ok)

    def test_dates_and_times_are_normalised(self):
        passages = {"a.pdf": "Camp on 12 March 2026 from 9:00 AM."}
        self.assertTrue(check("- Camp on 2026-03-12 from 9 AM [Source: a.pdf]", passages).ok)
        self.assertFalse(check("- Camp on 2026-03-13 from 9 AM [Source: a.pdf]", passages).ok)
        self.assertFalse(check("- Camp on 12 March 2026 from 10 AM [Source: a.pdf]", passages).ok)

    def test_warning_words_must_be_kept(self):
        passages = {"a.pdf": "Patients must fast for 8 hours before the lipid test."}
        result = check("- Patients fast for 8 hours before the lipid test [Source: a.pdf]", passages)
        self.assertFalse(result.ok)
        self.assertIn("warning_omitted", result.reasons)

    def test_names_and_drug_terms_must_appear_in_the_cited_passage(self):
        self.assertFalse(check("- The department is led by Dr. Mehta [Source: Hospital_Overview.pdf, p. 1]",
                               self.passages).ok)
        passages = {"a.pdf": "Take aspirin after food."}
        result = check("- Take ibuprofen after food [Source: a.pdf]", passages)
        self.assertFalse(result.ok)
        self.assertIn("medical_term_missing", result.reasons)

    def test_no_relevant_context_is_rejected(self):
        self.assertFalse(check(av.NO_RELEVANT_CONTEXT, self.passages).ok)

    def test_rag_engine_wrapper_keeps_its_signature(self):
        raw = "[Source: a.pdf]\nConsultation fee: Rs. 600"
        self.assertTrue(rag_engine.validate_condensed_context("- Fee Rs. 600 [Source: a.pdf]", raw, {"a.pdf"}))
        self.assertFalse(rag_engine.validate_condensed_context("- Fee Rs. 60 [Source: a.pdf]", raw, {"a.pdf"}))


def doc(text, citation, **metadata):
    return Document(page_content=text, metadata={"citation": citation, **metadata})


class FinalAnswerValidationTests(unittest.TestCase):
    documents = [
        doc(FEES, "cardiology.pdf, p. 2", source_name="cardiology.pdf", dense_distance=0.3),
        doc(OVERVIEW, "Hospital_Overview.pdf, p. 1", source_name="Hospital_Overview.pdf", dense_distance=0.9),
        doc("Parking is free for patients.", "parking.pdf, p. 1", source_name="parking.pdf"),
    ]

    def test_unknown_labels_are_removed_and_only_cited_documents_returned(self):
        answer = (
            "The fee is Rs. 600 [Source: cardiology.pdf, page 2]. "
            "Dr. Rao heads cardiology [Source: Hospital_Overview.pdf, p. 1; invented.pdf]. "
            "Care is excellent [Source: brochure.pdf]."
        )
        result = av.validate_answer(answer, self.documents)
        self.assertNotIn("invented.pdf", result.answer)
        self.assertNotIn("brochure.pdf", result.answer)
        self.assertIn("[Source: Hospital_Overview.pdf, p. 1]", result.answer)
        self.assertIn("Care is excellent.", result.answer)
        self.assertEqual(sorted(result.unknown_labels), ["brochure.pdf", "invented.pdf"])
        self.assertEqual(
            [d.metadata["citation"] for d in result.cited_documents],
            ["cardiology.pdf, p. 2", "Hospital_Overview.pdf, p. 1"],
        )
        self.assertTrue(any("did not match" in w for w in result.warnings))

    def test_unsupported_value_is_flagged(self):
        result = av.validate_answer("The fee is Rs. 750 [Source: cardiology.pdf, p. 2].", self.documents)
        self.assertEqual(len(result.unsupported_claims), 1)
        self.assertIn("Rs. 750", result.unsupported_claims[0])

    def test_values_from_the_question_are_not_flagged(self):
        result = av.validate_answer(
            "The documents do not mention a Rs. 750 fee. The fee is Rs. 600 [Source: cardiology.pdf, p. 2].",
            self.documents, question="Is the fee Rs. 750?",
        )
        self.assertEqual(result.unsupported_claims, [])

    def test_uncited_answer_warns(self):
        result = av.validate_answer("The clinic is open.", self.documents)
        self.assertEqual(result.cited_documents, [])
        self.assertIn("The answer did not cite any retrieved document.", result.warnings)

    def test_extra_support_backs_patient_record_values(self):
        result = av.validate_answer("Your HbA1c was 7.2%.", [], extra_support="HbA1c: 7.2 %")
        self.assertEqual(result.unsupported_claims, [])


class EvidenceSummaryTests(unittest.TestCase):
    def test_strength_levels(self):
        docs = FinalAnswerValidationTests.documents
        strong = av.validate_answer(
            "Fee Rs. 600 [Source: cardiology.pdf, p. 2]. Dr. Rao [Source: Hospital_Overview.pdf, p. 1].", docs)
        self.assertEqual(av.evidence_summary(strong, basis="hospital_documents", max_distance=1.45)["strength"],
                         "strong")
        single = av.validate_answer("Fee Rs. 600 [Source: cardiology.pdf, p. 2].", docs)
        summary = av.evidence_summary(single, basis="hospital_documents", max_distance=1.45)
        self.assertEqual(summary["strength"], "moderate")
        self.assertEqual(summary["sources"], 1)
        self.assertEqual(summary["best_relevance"], round(1 - 0.3 / 1.45, 3))
        weak = av.validate_answer("Fee Rs. 750 [Source: parking.pdf, p. 1].", docs)
        self.assertEqual(av.evidence_summary(weak, basis="hospital_documents")["strength"], "weak")
        none = av.validate_answer("No citation here.", docs)
        self.assertEqual(av.evidence_summary(none, basis="hospital_documents")["strength"], "none")
        self.assertEqual(av.evidence_summary(None, basis="general_knowledge")["strength"], "none")


if __name__ == "__main__":
    unittest.main()
