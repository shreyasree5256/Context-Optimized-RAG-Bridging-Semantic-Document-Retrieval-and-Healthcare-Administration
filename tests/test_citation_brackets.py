"""Full-width / CJK citation brackets (seen from the Groq fallback model) are accepted."""
import unittest

from langchain_core.documents import Document

import answer_validation

DOC = Document(
    page_content="ICU visiting hours are 5:00 PM to 5:30 PM.",
    metadata={"citation": "Hospital_Overview.pdf, p. 7", "source_name": "Hospital_Overview.pdf",
              "page_number": 7, "doc_type": "hospital"},
)


class CitationBracketTests(unittest.TestCase):
    def test_lenticular_brackets_are_normalised(self):
        text = "ICU hours are 5:00 PM \u2013 5:30 PM\u3010Source: Hospital_Overview.pdf, p. 7\u3011."
        self.assertIn("[Source: Hospital_Overview.pdf, p. 7]",
                      answer_validation.normalise_citation_brackets(text))

    def test_fullwidth_square_brackets_are_normalised(self):
        text = "x \uFF3BSource: a.pdf, p. 1\uFF3D"
        self.assertEqual(answer_validation.normalise_citation_brackets(text), "x [Source: a.pdf, p. 1]")

    def test_other_bracketed_text_is_untouched(self):
        text = "\u3010Note\u3011 keep this"
        self.assertEqual(answer_validation.normalise_citation_brackets(text), text)

    def test_validate_answer_resolves_lenticular_citation(self):
        answer = "ICU visiting hours are 5:00 PM to 5:30 PM\u3010Source: Hospital_Overview.pdf, p. 7\u3011."
        check = answer_validation.validate_answer(answer, [DOC])
        self.assertEqual(check.cited_documents, [DOC])
        self.assertIn("[Source: Hospital_Overview.pdf, p. 7]", check.answer)
        self.assertNotIn("\u3010", check.answer)

    def test_unknown_lenticular_citation_is_removed(self):
        answer = "ICU visiting hours are 5:00 PM to 5:30 PM\u3010Source: invented.pdf, p. 9\u3011."
        check = answer_validation.validate_answer(answer, [DOC])
        self.assertNotIn("invented.pdf", check.answer)
        self.assertEqual(check.cited_documents, [])


if __name__ == "__main__":
    unittest.main()
