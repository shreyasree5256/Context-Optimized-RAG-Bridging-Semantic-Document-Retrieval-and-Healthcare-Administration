"""Evaluate medical_highlighting against the hand-labelled set in ner_gold.jsonl.

    python tests/eval/eval_ner.py              # print tables
    python tests/eval/eval_ner.py --json out.json

Systems compared:
  (a) lexicon + regex + general spaCy model (trained biomedical model OFF)
  (b) full layered pipeline (adds scispaCy en_ner_bc5cdr_md)
  (c) the BC5CDR model on its own (CHEMICAL -> drug, DISEASE -> disease), as
      a reference for the two categories it can produce.

Metrics per category: precision / recall / F1 with
  * exact match   - same start, end and category;
  * relaxed match - same category and overlapping character ranges
                    (one-to-one greedy matching).

Caveat: the gold set is small (~110 sentences, ~360 spans) and was labelled
by the same developer who wrote the lexicons. The 94 "core" sentences were
labelled before the lexicons were extended, but the lexicons were then written
with the same vocabulary in mind (and partly from the same hospital PDFs), so
core-set numbers are optimistic. The 18 "out_of_lexicon" sentences (subset
field) were added after the first run, with drug/disease names deliberately
kept out of the lexicons (tests/test_ner_eval.py enforces this), to measure
what the trained model adds. Treat the system comparison as the signal, not
the absolute scores.
"""

import argparse
import json
import os
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(os.path.dirname(HERE))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

GOLD_PATH = os.path.join(HERE, "ner_gold.jsonl")


def resolve_entities(text, entities):
    """Turn ``[[surface, label], ...]`` (in text order) into character spans."""
    spans = []
    cursor = 0
    for surface, label in entities:
        start = text.find(surface, cursor)
        if start < 0:
            raise ValueError(f"{surface!r} not found after position {cursor} in {text!r}")
        end = start + len(surface)
        spans.append((start, end, label))
        cursor = end
    return spans


def load_gold(path=GOLD_PATH):
    rows = []
    with open(path, encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            try:
                row["spans"] = resolve_entities(row["text"], row["entities"])
            except ValueError as exc:
                raise ValueError(f"line {line_number} ({row.get('id')}): {exc}") from exc
            rows.append(row)
    return rows


def _prf(tp, fp, fn):
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return precision, recall, f1


def match_counts(gold, predicted, relaxed=False):
    """Return Counters (tp, fp, fn) keyed by category for one document."""
    tp, fp, fn = Counter(), Counter(), Counter()
    if not relaxed:
        gold_set, pred_set = set(gold), set(predicted)
        for _, _, label in gold_set & pred_set:
            tp[label] += 1
        for _, _, label in pred_set - gold_set:
            fp[label] += 1
        for _, _, label in gold_set - pred_set:
            fn[label] += 1
        return tp, fp, fn
    unmatched = list(gold)
    for p_start, p_end, p_label in sorted(predicted):
        hit = next(
            (
                item for item in unmatched
                if item[2] == p_label and p_start < item[1] and item[0] < p_end
            ),
            None,
        )
        if hit is None:
            fp[p_label] += 1
        else:
            tp[p_label] += 1
            unmatched.remove(hit)
    for _, _, label in unmatched:
        fn[label] += 1
    return tp, fp, fn


def score(rows, predictions, relaxed=False, categories=None):
    """Per-category and micro-averaged P/R/F1 over all rows."""
    tp, fp, fn = Counter(), Counter(), Counter()
    for row in rows:
        d_tp, d_fp, d_fn = match_counts(row["spans"], predictions[row["id"]], relaxed)
        tp.update(d_tp)
        fp.update(d_fp)
        fn.update(d_fn)
    labels = sorted(categories or (set(tp) | set(fp) | set(fn)))
    table = {}
    for label in labels:
        precision, recall, f1 = _prf(tp[label], fp[label], fn[label])
        table[label] = {
            "precision": precision, "recall": recall, "f1": f1,
            "tp": tp[label], "fp": fp[label], "fn": fn[label],
            "support": tp[label] + fn[label],
        }
    total_tp = sum(tp[label] for label in labels)
    total_fp = sum(fp[label] for label in labels)
    total_fn = sum(fn[label] for label in labels)
    precision, recall, f1 = _prf(total_tp, total_fp, total_fn)
    table["micro"] = {
        "precision": precision, "recall": recall, "f1": f1,
        "tp": total_tp, "fp": total_fp, "fn": total_fn, "support": total_tp + total_fn,
    }
    return table


def predict_layered(rows, use_trained_model):
    import medical_highlighting

    return {
        row["id"]: [
            (entity["start"], entity["end"], entity["category"])
            for entity in medical_highlighting.extract_entities(
                row["text"], use_trained_model=use_trained_model
            )
        ]
        for row in rows
    }


def predict_trained_only(rows):
    import medical_highlighting

    model = medical_highlighting._load_trained()
    if model is None:
        return None
    mapping = medical_highlighting.TRAINED_LABEL_CATEGORIES
    return {
        row["id"]: [
            (entity.start_char, entity.end_char, mapping[entity.label_])
            for entity in model(row["text"]).ents
            if entity.label_ in mapping
        ]
        for row in rows
    }


def _format_table(title, table):
    lines = [title, f"{'category':<14}{'P':>7}{'R':>7}{'F1':>7}{'TP':>5}{'FP':>5}{'FN':>5}{'gold':>6}"]
    for label, values in table.items():
        lines.append(
            f"{label:<14}{values['precision']:>7.3f}{values['recall']:>7.3f}{values['f1']:>7.3f}"
            f"{values['tp']:>5}{values['fp']:>5}{values['fn']:>5}{values['support']:>6}"
        )
    return "\n".join(lines)


def run(gold_path=GOLD_PATH):
    import medical_highlighting

    rows = load_gold(gold_path)
    categories = sorted({label for row in rows for _, _, label in row["spans"]})
    systems = {
        "a_lexicon_regex_general": predict_layered(rows, use_trained_model=False),
    }
    trained_available = medical_highlighting.trained_model_available()
    if trained_available:
        systems["b_full_layered"] = predict_layered(rows, use_trained_model=True)
        systems["c_bc5cdr_only"] = predict_trained_only(rows)

    results = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "gold_file": os.path.relpath(gold_path, PROJECT_ROOT),
        "sentences": len(rows),
        "gold_spans": sum(len(row["spans"]) for row in rows),
        "gold_spans_per_category": dict(
            sorted(Counter(label for row in rows for _, _, label in row["spans"]).items())
        ),
        "sentences_per_source": dict(
            sorted(Counter(row["source"].split(":")[0] for row in rows).items())
        ),
        "trained_model_available": trained_available,
        "systems": {},
    }
    for name, predictions in systems.items():
        cats = ["disease", "drug"] if name == "c_bc5cdr_only" else categories
        by_source = defaultdict(list)
        for row in rows:
            by_source[row["source"].split(":")[0]].append(row)
        results["systems"][name] = {
            "exact": score(rows, predictions, relaxed=False, categories=cats),
            "relaxed": score(rows, predictions, relaxed=True, categories=cats),
            "micro_f1_by_source": {
                source: {
                    "exact": score(subset, predictions, False, cats)["micro"]["f1"],
                    "relaxed": score(subset, predictions, True, cats)["micro"]["f1"],
                }
                for source, subset in sorted(by_source.items())
            },
            "by_subset": {
                subset_name: {
                    mode: {
                        key: value
                        for key, value in score(
                            subset_rows, predictions, mode == "relaxed", cats
                        ).items()
                        if key in {"drug", "disease", "micro"}
                    }
                    for mode in ("exact", "relaxed")
                }
                for subset_name, subset_rows in _subsets(rows).items()
            },
        }
    return results


def _subsets(rows):
    """"core" = sentences written before the lexicons were extended;
    "out_of_lexicon" = drug/disease names deliberately absent from the lexicons."""
    groups = defaultdict(list)
    for row in rows:
        groups[row.get("subset", "core")].append(row)
    return dict(sorted(groups.items()))


def main(argv=None):
    parser = argparse.ArgumentParser(description="Evaluate medical NER highlighting.")
    parser.add_argument("--gold", default=GOLD_PATH)
    parser.add_argument("--json", help="Write the full results to this JSON file.")
    args = parser.parse_args(argv)

    results = run(args.gold)
    print(
        f"Gold set: {results['sentences']} sentences, {results['gold_spans']} spans "
        f"{results['sentences_per_source']}"
    )
    print("Gold spans per category:", results["gold_spans_per_category"])
    if not results["trained_model_available"]:
        print("NOTE: trained model not available - only system (a) was evaluated.")
    for name, values in results["systems"].items():
        for mode in ("exact", "relaxed"):
            print()
            print(_format_table(f"== {name} | {mode} match ==", values[mode]))
        print("micro-F1 by source:", {
            source: f"exact {scores['exact']:.3f} / relaxed {scores['relaxed']:.3f}"
            for source, scores in values["micro_f1_by_source"].items()
        })
        for subset_name, modes in values["by_subset"].items():
            for mode, table in modes.items():
                print(f"  subset {subset_name:<15} {mode:<8}", ", ".join(
                    f"{label} P={row['precision']:.3f} R={row['recall']:.3f} "
                    f"F1={row['f1']:.3f} (n={row['support']})"
                    for label, row in table.items()
                ))
    if args.json:
        with open(args.json, "w", encoding="utf-8") as handle:
            json.dump(results, handle, indent=2)
        print(f"\nWrote {args.json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
