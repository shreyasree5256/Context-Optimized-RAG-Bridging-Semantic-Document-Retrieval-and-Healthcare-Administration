import html as html_lib
import logging
import os
import re
import sys
import unittest
from unittest.mock import patch

import bleach

import medical_highlighting as mh
from medical_highlighting import (
    ALLOWED_HIGHLIGHT_ATTRIBUTES,
    ALLOWED_HIGHLIGHT_CLASSES,
    BODY_PART,
    CATEGORIES,
    CATEGORY_TITLES,
    CONTACT,
    DATE_TIME,
    DISEASE,
    DOSAGE,
    DRUG,
    HIGHLIGHT_CLASSES,
    LOCATION,
    ORGANIZATION,
    PATIENT_ID,
    PERSON,
    PROCEDURE,
    SYMPTOM,
    TEST,
    MedicalHighlightingUnavailable,
    extract_entities,
    find_highlight_spans,
    highlight_html_text_nodes,
    highlight_medical_entities,
    is_allowed_highlight_attribute,
    render_highlights,
    term_variants,
)

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def mark(category, text):
    return (
        f'<mark class="{HIGHLIGHT_CLASSES[category]}" title="{CATEGORY_TITLES[category]}" '
        f'data-entity="{category}">{text}</mark>'
    )


def spacy_available():
    try:
        mh._load_general()
    except MedicalHighlightingUnavailable:
        return False
    return True


def general_model_available():
    return spacy_available() and mh._load_general()[2]


def trained_available():
    return spacy_available() and mh.trained_model_available()


def spans_for(text, fragment, category):
    start = text.index(fragment)
    return (start, start + len(fragment), category)


class preserved_model_state:
    """Swap model state for a test without forcing a 10 s reload afterwards."""

    def __enter__(self):
        self.saved = (mh._general_state, mh._trained_state, mh._trained_warning_logged)
        mh.clear_highlight_cache()
        return self

    def __exit__(self, *exc):
        mh._general_state, mh._trained_state, mh._trained_warning_logged = self.saved
        mh.clear_highlight_cache()
        return False


class CategoryTableTests(unittest.TestCase):
    def test_all_categories_have_class_and_title(self):
        self.assertEqual(
            set(CATEGORIES),
            {
                "drug", "disease", "symptom", "procedure", "test", "body_part", "dosage",
                "person", "organization", "location", "date_time", "patient_id", "contact",
            },
        )
        for category in CATEGORIES:
            self.assertEqual(
                HIGHLIGHT_CLASSES[category],
                f"medical-highlight medical-highlight--{category}",
            )
            self.assertTrue(CATEGORY_TITLES[category])
        self.assertEqual(ALLOWED_HIGHLIGHT_CLASSES, frozenset(HIGHLIGHT_CLASSES.values()))

    def test_patient_category_no_longer_exists(self):
        # Hospital phone numbers/hours used to be shown as "patient detail".
        self.assertNotIn("medical-highlight medical-highlight--patient", ALLOWED_HIGHLIGHT_CLASSES)
        self.assertNotIn("medical-highlight medical-highlight--other", ALLOWED_HIGHLIGHT_CLASSES)

    def test_attribute_allow_list(self):
        self.assertEqual(set(ALLOWED_HIGHLIGHT_ATTRIBUTES), {"class", "title", "data-entity"})
        self.assertTrue(is_allowed_highlight_attribute("mark", "class", HIGHLIGHT_CLASSES[DRUG]))
        self.assertTrue(is_allowed_highlight_attribute("mark", "title", CATEGORY_TITLES[TEST]))
        self.assertTrue(is_allowed_highlight_attribute("mark", "data-entity", BODY_PART))
        for name, value in (
            ("class", "medical-highlight"),
            ("class", "evil"),
            ("title", "anything else"),
            ("data-entity", "javascript:alert(1)"),
            ("style", "color:red"),
            ("onclick", "alert(1)"),
        ):
            self.assertFalse(is_allowed_highlight_attribute("mark", name, value), (name, value))
        self.assertFalse(is_allowed_highlight_attribute("a", "class", HIGHLIGHT_CLASSES[DRUG]))
        with self.assertRaises(TypeError):
            ALLOWED_HIGHLIGHT_ATTRIBUTES["style"] = frozenset({"x"})


class LexiconTests(unittest.TestCase):
    def all_variants(self, terms, abbreviations=()):
        variants = set()
        for term in terms:
            variants |= term_variants(term)
        return variants | {abbreviation.lower() for abbreviation in abbreviations}

    def test_lexicons_are_unique_and_disjoint(self):
        by_category = {}
        for category, terms, abbreviations in mh.LEXICONS:
            lowered = [term.lower() for term in terms]
            self.assertEqual(len(lowered), len(set(lowered)), category)
            by_category[category] = self.all_variants(terms, abbreviations)
        categories = list(by_category)
        for index, first in enumerate(categories):
            for second in categories[index + 1:]:
                self.assertEqual(
                    by_category[first] & by_category[second], set(), (first, second)
                )

    def test_lexicon_sizes_and_key_terms(self):
        self.assertGreaterEqual(len(mh.DRUG_TERMS), 150)
        self.assertGreaterEqual(len(mh.DISEASE_TERMS), 150)
        for terms in (mh.SYMPTOM_TERMS, mh.PROCEDURE_TERMS, mh.TEST_TERMS, mh.BODY_PART_TERMS):
            self.assertGreaterEqual(len(terms), 50)
        self.assertIn("chest pain", mh.SYMPTOM_TERMS)
        self.assertNotIn("chest pain", mh.DISEASE_TERMS)
        self.assertIn("fever", mh.SYMPTOM_TERMS)
        self.assertIn("tmt", mh.TEST_TERMS)
        self.assertIn("CT", mh.TEST_ABBREVIATIONS)
        self.assertIn("angioplasty", mh.PROCEDURE_TERMS)

    def test_term_variants(self):
        self.assertTrue({"beta blocker", "beta-blocker", "beta blockers", "beta-blockers"}
                        <= term_variants("beta blocker"))
        self.assertTrue({"type 2 diabetes", "type ii diabetes", "type-2 diabetes"}
                        <= term_variants("type 2 diabetes"))
        self.assertIn("parkinson’s disease", term_variants("parkinson's disease"))
        self.assertIn("allergies", term_variants("allergy"))
        self.assertIn("keyhole surgeries", term_variants("keyhole surgery"))
        self.assertNotIn("diabeteses", term_variants("diabetes"))


class RenderHighlightTests(unittest.TestCase):
    """Rendering is tested with hand-made spans, so spaCy is not needed."""

    def test_highlights_by_category_and_escapes_untrusted_response_html(self):
        response = "<script> Alice has diabetes, takes metformin 500 mg on May 12, 2027.</script>"
        spans = [
            spans_for(response, "Alice", PERSON),
            spans_for(response, "diabetes", DISEASE),
            spans_for(response, "metformin", DRUG),
            spans_for(response, "500 mg", DOSAGE),
            spans_for(response, "May 12, 2027", DATE_TIME),
        ]
        highlighted = str(render_highlights(response, spans))

        self.assertTrue(highlighted.startswith("&lt;script&gt; "))
        self.assertNotIn("<script>", highlighted)
        for fragment, category in (
            ("Alice", PERSON), ("diabetes", DISEASE), ("metformin", DRUG),
            ("500 mg", DOSAGE), ("May 12, 2027", DATE_TIME),
        ):
            self.assertIn(mark(category, fragment), highlighted)
        self.assertTrue(highlighted.endswith("&lt;/script&gt;"))

    def test_highlighted_text_itself_is_escaped(self):
        response = 'take <img src=x onerror="alert(1)"> now'
        start = response.index("<img")
        end = response.index(">") + 1
        highlighted = str(render_highlights(response, [(start, end, DRUG)]))
        self.assertNotIn("<img", highlighted)
        self.assertIn(mark(DRUG, '&lt;img src=x onerror="alert(1)"&gt;'), highlighted)

    def test_original_text_is_preserved_exactly(self):
        response = "Tom's BP: 120/80 mmHg & <b>aspirin</b>\n– 5 mg"
        spans = [spans_for(response, "aspirin", DRUG), spans_for(response, "5 mg", DOSAGE)]
        highlighted = str(render_highlights(response, spans))
        self.assertEqual(html_lib.unescape(re.sub(r"</?mark[^>]*>", "", highlighted)), response)

    def test_apostrophes_stay_readable(self):
        self.assertEqual(
            str(render_highlights("I couldn't find it & <b>", [])),
            "I couldn't find it &amp; &lt;b&gt;",
        )

    def test_unknown_categories_and_overlapping_spans_are_ignored(self):
        response = "chest pain and fever"
        highlighted = str(
            render_highlights(
                response,
                [(0, 10, SYMPTOM), (6, 10, DRUG), (15, 20, "javascript:alert(1)")],
            )
        )
        self.assertEqual(highlighted, mark(SYMPTOM, "chest pain") + " and fever")

    def test_highlighting_preserves_sanitized_markdown_markup(self):
        with patch(
            "medical_highlighting.find_highlight_spans",
            side_effect=lambda text: [(0, len(text), DISEASE)] if text == "diabetes" else [],
        ):
            highlighted = highlight_html_text_nodes(
                "<p><strong>diabetes</strong> <code>diabetes</code></p>"
            )
        self.assertEqual(
            highlighted,
            "<p><strong>" + mark(DISEASE, "diabetes") + "</strong> <code>diabetes</code></p>",
        )

    def test_links_with_attributes_do_not_crash(self):
        # Regression: escape(value, quote=True) raised TypeError for any link.
        with patch("medical_highlighting.find_highlight_spans", return_value=[]):
            highlighted = highlight_html_text_nodes(
                '<p><a href="https://example.org/?a=1&amp;b=&quot;2&quot;" title="x">site</a></p>'
            )
        self.assertEqual(
            highlighted,
            '<p><a href="https://example.org/?a=1&amp;b=&#34;2&#34;" title="x">site</a></p>',
        )

    def test_empty_text_returns_empty_markup(self):
        self.assertEqual(str(highlight_medical_entities("")), "")
        self.assertEqual(find_highlight_spans("   "), [])
        self.assertEqual(extract_entities(None), [])


class BleachAllowListTests(unittest.TestCase):
    """The exported allow-list works with bleach exactly as app.py would use it."""

    def clean(self, markup):
        return bleach.clean(
            markup, tags={"p", "mark"}, attributes={"mark": is_allowed_highlight_attribute},
            strip=True,
        )

    def test_emitted_markup_survives_unchanged(self):
        for category in CATEGORIES:
            markup = "<p>" + mark(category, "term") + "</p>"
            self.assertEqual(self.clean(markup), markup)

    def test_foreign_attributes_and_values_are_stripped(self):
        cleaned = self.clean(
            '<p><mark class="evil" title="Drug / medication" data-entity="x" '
            'onclick="alert(1)" style="color:red">t</mark></p>'
        )
        self.assertEqual(cleaned, '<p><mark title="Drug / medication">t</mark></p>')


class SanitizerAllowListTests(unittest.TestCase):
    """app.render_chat_markdown must keep exactly the category classes."""

    @classmethod
    def setUpClass(cls):
        import app as hospital_app

        cls.app = hospital_app

    def render_with_highlight(self, highlighted_html):
        with patch.object(self.app, "highlight_html_text_nodes", return_value=highlighted_html):
            return str(self.app.render_chat_markdown("ignored"))

    def test_every_category_class_survives_sanitising(self):
        for category in CATEGORIES:
            rendered = self.render_with_highlight("<p>" + mark(category, "term") + "</p>")
            self.assertIn(f'class="{HIGHLIGHT_CLASSES[category]}"', rendered)
            # title/data-entity survive only if app.py uses the exported
            # allow-list; whatever survives must be an allowed value.
            for name, value in re.findall(r'(title|data-entity)="([^"]*)"', rendered):
                self.assertIn(value, ALLOWED_HIGHLIGHT_ATTRIBUTES[name])

    def test_other_class_values_and_attributes_are_stripped(self):
        for attributes in (
            'class="medical-highlight"',
            'class="medical-highlight--drug"',
            'class="medical-highlight medical-highlight--drug evil"',
            'class="MEDICAL-HIGHLIGHT MEDICAL-HIGHLIGHT--DRUG"',
            'class="evil"',
            'style="color:red"',
            'onclick="alert(1)"',
        ):
            rendered = self.render_with_highlight(f"<p><mark {attributes}>term</mark></p>")
            self.assertEqual(rendered, "<p><mark>term</mark></p>", attributes)

    def test_script_tags_injected_after_highlighting_are_removed(self):
        rendered = self.render_with_highlight(
            "<p>" + mark(DISEASE, "diabetes") + "<script>alert(1)</script></p>"
        )
        self.assertIn(f'class="{HIGHLIGHT_CLASSES[DISEASE]}"', rendered)
        self.assertNotIn("<script>", rendered)


@unittest.skipUnless(general_model_available(), "spaCy en_core_web_sm is not installed")
class PipelineTests(unittest.TestCase):
    """End-to-end checks against the real models and lexicons."""

    def categories(self, text):
        return {entity["text"]: entity["category"] for entity in extract_entities(text)}

    def assertNoOverlaps(self, text):
        spans = find_highlight_spans(text)
        self.assertEqual(spans, sorted(spans))
        for (_, end, _), (start, _, _) in zip(spans, spans[1:]):
            self.assertLessEqual(end, start)
        self.assertEqual(len(spans), len(set(spans)))

    def test_patient_report_categories(self):
        text = (
            "Priya Sharma, a 45-year-old patient seen on 12/05/2027, has chest pain, "
            "hypertension and knee swelling; ECG and angioplasty were done and she was "
            "started on aspirin 75 mg once daily and a beta blocker. BP 150/95 mmHg."
        )
        found = self.categories(text)
        expected = {
            "Priya Sharma": PERSON, "45-year-old": PATIENT_ID, "12/05/2027": DATE_TIME,
            "chest pain": SYMPTOM, "hypertension": DISEASE, "knee": BODY_PART,
            "swelling": SYMPTOM, "ECG": TEST, "angioplasty": PROCEDURE, "aspirin": DRUG,
            "75 mg": DOSAGE, "once daily": DOSAGE, "beta blocker": DRUG,
            "150/95 mmHg": DOSAGE,
        }
        for fragment, category in expected.items():
            self.assertEqual(found.get(fragment), category, fragment)
        self.assertNoOverlaps(text)

    def test_hospital_contact_details_and_hours_are_not_patient_details(self):
        text = (
            "Phone: +91 96521 48690. Email: support@sunrisehospital.com. "
            "The OPD runs 9:00 AM to 6:00 PM and the emergency unit is open 24/7. "
            "Address: Hyderabad, Telangana."
        )
        found = self.categories(text)
        self.assertEqual(found.get("+91 96521 48690"), CONTACT)
        self.assertEqual(found.get("support@sunrisehospital.com"), CONTACT)
        self.assertEqual(found.get("9:00 AM to 6:00 PM"), DATE_TIME)
        self.assertEqual(found.get("24/7"), DATE_TIME)
        self.assertEqual(found.get("Hyderabad"), LOCATION)
        self.assertNotIn(PATIENT_ID, found.values())
        for label in ("Phone", "Email", "Address"):
            self.assertNotIn(label, found)

    def test_patient_identifiers(self):
        text = (
            "Token T-7KQ2 and legacy token SR-0042. Patient ID: P-10234, MRN 554210. "
            "A 6 months old baby and a man aged 70, 62 y/o."
        )
        found = self.categories(text)
        for fragment in ("T-7KQ2", "SR-0042", "P-10234", "554210", "6 months old",
                         "aged 70", "62 y/o"):
            self.assertEqual(found.get(fragment), PATIENT_ID, fragment)

    def test_known_false_positives_are_tests_not_drugs(self):
        found = self.categories("The TMT, ECG and CT reports are ready; an MRI scan follows.")
        for fragment in ("TMT", "ECG", "CT", "MRI scan"):
            self.assertEqual(found.get(fragment), TEST, fragment)
        self.assertNotIn(DRUG, found.values())

    def test_negative_sentences(self):
        for text in (
            "Please come back later if the queue is long.",
            "On the other hand, patients face delays at the front desk.",
            "The ward has 2 tablets for patients to video-call their families.",
            "Senior consultants review admitted patients twice daily.",
            "The cafeteria serves tea, coffee and fresh fruit juice.",
            "Room 204 is on the second floor; the hospital has 350 beds.",
            "Visiting hours are long and the day is busy.",
        ):
            medical = [
                entity for entity in extract_entities(text)
                if entity["category"] in mh.MEDICAL_CATEGORIES
                or entity["category"] in {PATIENT_ID, CONTACT}
            ]
            self.assertEqual(medical, [], text)

    def test_heart_healthy_compound_is_not_a_body_part(self):
        found = self.categories("A heart-healthy diet protects the heart.")
        self.assertEqual(list(found.items()), [("heart", BODY_PART)])
        self.assertEqual(
            [entity["start"] for entity in extract_entities("A heart-healthy diet protects the heart.")],
            [len("A heart-healthy diet protects the ")],
        )

    def test_case_and_spelling_variants(self):
        found = self.categories(
            "Beta blockers, a beta-blocker, Type II Diabetes, type-2 diabetes, "
            "Parkinson’s disease and X-rays."
        )
        self.assertEqual(found.get("Beta blockers"), DRUG)
        self.assertEqual(found.get("beta-blocker"), DRUG)
        self.assertEqual(found.get("Type II Diabetes"), DISEASE)
        self.assertEqual(found.get("type-2 diabetes"), DISEASE)
        self.assertEqual(found.get("Parkinson’s disease"), DISEASE)
        self.assertEqual(found.get("X-rays"), TEST)

    def test_abbreviations_are_case_sensitive(self):
        found = self.categories("History of CAD and COPD; cad is not a disease. Give ORS.")
        self.assertEqual(found.get("CAD"), DISEASE)
        self.assertEqual(found.get("COPD"), DISEASE)
        self.assertEqual(found.get("ORS"), DRUG)
        self.assertNotIn("cad", found)

    def test_longest_match_wins_and_no_overlaps(self):
        text = (
            "The Diabetes Mellitus Clinic offers the Hepatitis B vaccine, thrombolytic "
            "therapy and a Kidney Function Test for acute myocardial infarction."
        )
        found = self.categories(text)
        self.assertEqual(found.get("Diabetes Mellitus"), DISEASE)
        self.assertEqual(found.get("Hepatitis B vaccine"), DRUG)
        self.assertEqual(found.get("thrombolytic therapy"), PROCEDURE)
        self.assertEqual(found.get("Kidney Function Test"), TEST)
        self.assertEqual(found.get("acute myocardial infarction"), DISEASE)
        self.assertNotIn("myocardial infarction", found)
        self.assertNotIn("Kidney", found)
        self.assertNoOverlaps(text)

    def test_dose_frequency_needs_drug_context(self):
        found = self.categories("Take 2 tablets twice daily; paracetamol 500 mg every 6 hours.")
        self.assertEqual(found.get("2 tablets"), DOSAGE)
        self.assertEqual(found.get("twice daily"), DOSAGE)
        self.assertEqual(found.get("500 mg"), DOSAGE)
        self.assertEqual(found.get("every 6 hours"), DOSAGE)

    def test_real_pipeline_output_is_escaped_and_text_preserved(self):
        raw = "<b> warfarin & stroke </b>"
        highlighted = str(highlight_medical_entities(raw))
        self.assertEqual(
            highlighted,
            "&lt;b&gt; " + mark(DRUG, "warfarin") + " &amp; " + mark(DISEASE, "stroke")
            + " &lt;/b&gt;",
        )
        self.assertEqual(html_lib.unescape(re.sub(r"</?mark[^>]*>", "", highlighted)), raw)


@unittest.skipUnless(general_model_available(), "spaCy en_core_web_sm is not installed")
class CacheTests(unittest.TestCase):
    def test_repeated_text_does_not_rerun_models(self):
        text = "Cache check: metformin for type 2 diabetes (unique sentence 7b1c)."
        mh.clear_highlight_cache()
        with patch("medical_highlighting._detect", wraps=mh._detect) as detect:
            first = find_highlight_spans(text)
            for _ in range(5):
                self.assertEqual(find_highlight_spans(text), first)
                highlight_medical_entities(text)
        self.assertEqual(detect.call_count, 1)
        self.assertGreaterEqual(mh.highlight_cache_info().hits, 5)

    def test_cache_is_bounded_and_clearable(self):
        self.assertEqual(mh.highlight_cache_info().maxsize, mh.SPAN_CACHE_SIZE)
        find_highlight_spans("aspirin")
        mh.clear_highlight_cache()
        self.assertEqual(mh.highlight_cache_info().currsize, 0)

    def test_baseline_and_full_results_are_cached_separately(self):
        text = "She takes sertraline for depression (cache key test)."
        mh.clear_highlight_cache()
        extract_entities(text, use_trained_model=False)
        extract_entities(text, use_trained_model=True)
        self.assertEqual(mh.highlight_cache_info().currsize, 2)


@unittest.skipUnless(trained_available(), "trained BC5CDR model is not available")
class TrainedModelTests(unittest.TestCase):
    def entities(self, text, use_trained_model=True):
        return {
            entity["text"]: (entity["category"], entity["source"])
            for entity in extract_entities(text, use_trained_model=use_trained_model)
        }

    def test_model_adds_out_of_lexicon_drugs_and_diseases(self):
        text = "Known case of systemic lupus erythematosus on hydroxychloroquine."
        full = self.entities(text)
        self.assertEqual(full.get("hydroxychloroquine"), (DRUG, mh.SOURCE_TRAINED))
        self.assertEqual(full.get("systemic lupus erythematosus"), (DISEASE, mh.SOURCE_TRAINED))
        baseline = self.entities(text, use_trained_model=False)
        self.assertNotIn(DRUG, {category for category, _ in baseline.values()})

    def test_model_extends_a_single_lexicon_match(self):
        found = self.entities("Gabapentin and duloxetine are options for diabetic neuropathy.")
        self.assertEqual(
            found.get("diabetic neuropathy"),
            (DISEASE, mh.SOURCE_TRAINED + "+" + mh.SOURCE_LEXICON),
        )
        self.assertNotIn("neuropathy", found)

    def test_stoplist_removes_model_false_positives(self):
        for text in (
            "Avoid caffeine for 4 hours before the TMT.",
            "Water is permitted, but tea/coffee/milk must be avoided.",
            "Bone density is checked in post-menopausal patients.",
            "Patients get a low-sodium, heart-healthy diet chart.",
        ):
            categories = {category for category, _ in self.entities(text).values()}
            self.assertNotIn(DRUG, categories, text)
            self.assertNotIn(DISEASE, categories, text)

    def test_tmt_is_a_test_even_though_the_model_calls_it_a_chemical(self):
        self.assertEqual(self.entities("Pre-Test (TMT) today.").get("TMT"), (TEST, mh.SOURCE_LEXICON))


class FallbackTests(unittest.TestCase):
    @unittest.skipUnless(general_model_available(), "spaCy en_core_web_sm is not installed")
    def test_missing_trained_model_falls_back_with_one_warning(self):
        missing = os.path.join(PROJECT_ROOT, "models", "does-not-exist")
        with preserved_model_state(), patch.dict(os.environ, {mh.TRAINED_MODEL_ENV: missing}):
            mh._trained_state = None
            mh._trained_warning_logged = False
            with self.assertLogs("medical_highlighting", level=logging.WARNING) as logs:
                self.assertFalse(mh.trained_model_available())
                found = {e["text"]: e["category"] for e in extract_entities(
                    "metformin and sertraline for diabetes")}
            self.assertEqual(len(logs.records), 1)
            self.assertIn("does-not-exist", logs.output[0])
            self.assertEqual(found.get("metformin"), DRUG)
            self.assertEqual(found.get("diabetes"), DISEASE)
            self.assertNotEqual(found.get("sertraline"), DRUG)

    def test_trained_model_can_be_disabled(self):
        with patch.dict(os.environ, {mh.TRAINED_MODEL_ENV: "off"}):
            self.assertIsNone(mh.trained_model_path())
        with patch.dict(os.environ, {mh.TRAINED_MODEL_ENV: ""}):
            self.assertEqual(mh.trained_model_path(), mh.DEFAULT_TRAINED_MODEL_PATH)

    @unittest.skipUnless(spacy_available(), "spaCy is not installed")
    def test_missing_general_model_uses_blank_tokenizer(self):
        import spacy

        with preserved_model_state(), patch.dict(os.environ, {mh.TRAINED_MODEL_ENV: "off"}):
            mh._general_state = None
            mh._trained_state = None
            with patch.object(spacy, "load", side_effect=OSError("missing")), self.assertLogs(
                "medical_highlighting", level=logging.WARNING
            ):
                found = {e["text"]: e["category"] for e in extract_entities(
                    "Priya Sharma takes metformin 500 mg for diabetes; token T-7KQ2.")}
        self.assertEqual(found.get("metformin"), DRUG)
        self.assertEqual(found.get("500 mg"), DOSAGE)
        self.assertEqual(found.get("diabetes"), DISEASE)
        self.assertEqual(found.get("T-7KQ2"), PATIENT_ID)
        self.assertNotIn("Priya Sharma", found)  # no general NER without the model

    def test_missing_spacy_raises_unavailable(self):
        with preserved_model_state(), patch.dict(sys.modules, {"spacy": None}):
            mh._general_state = None
            with self.assertRaises(MedicalHighlightingUnavailable):
                find_highlight_spans("aspirin")

    def test_preload_models_runs_in_background(self):
        with patch.object(mh, "_load_general") as load_general, patch.object(
            mh, "_load_trained"
        ) as load_trained:
            thread = mh.preload_models(background=True)
            thread.join(5)
        load_general.assert_called_once()
        load_trained.assert_called_once()


class LegendTests(unittest.TestCase):
    def test_legend_lists_every_category_with_its_tooltip(self):
        with open(os.path.join(PROJECT_ROOT, "templates", "index.html"), encoding="utf-8") as f:
            template = f.read()
        legend = re.search(r'<div class="highlight-legend".*?</div>', template, re.S)
        self.assertIsNotNone(legend)
        for category in CATEGORIES:
            css_class = re.escape(HIGHLIGHT_CLASSES[category])
            title = re.escape(CATEGORY_TITLES[category])
            self.assertRegex(
                legend.group(0), rf'class="{css_class}"[^>]*title="{title}', category
            )
            self.assertIn(f".medical-highlight--{category}", template, category)


if __name__ == "__main__":
    unittest.main()
