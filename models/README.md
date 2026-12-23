# Bundled NER model

`models/en_ner_bc5cdr_md/` is the scispaCy **en_ner_bc5cdr_md 0.5.4** model, a
spaCy pipeline whose NER component was trained on the BC5CDR corpus and
recognises two labels: `CHEMICAL` and `DISEASE`. `medical_highlighting.py`
loads it lazily (once) and maps CHEMICAL → *drug* and DISEASE → *disease*.

| | |
|---|---|
| Source | https://s3-us-west-2.amazonaws.com/ai2-s2-scispacy/releases/v0.5.4/en_ner_bc5cdr_md-0.5.4.tar.gz |
| Archive SHA-256 | `ffc73130a710edf851206199720cb2c744a043e032f5da6ba4bb36863deca778` (119,752,869 bytes, downloaded 2026-12-07) |
| Authors | Allen Institute for Artificial Intelligence (scispaCy, https://allenai.github.io/scispacy/) |
| Licence | **CC BY-SA 3.0** (as stated in the model's own `meta.json` and `README.md`, which are kept unchanged in the model folder; the archive ships no separate LICENSE file) |
| Size on disk | about 193 MB (177 MB of it is `vocab/`: word vectors and strings) |
| Built for | spaCy `>=3.7.4,<3.8.0`; runs on the project's spaCy 3.8.18 (spaCy prints warning W095 about the version difference) |

Only the inner model directory of the archive
(`en_ner_bc5cdr_md-0.5.4/en_ner_bc5cdr_md/en_ner_bc5cdr_md-0.5.4/`) is kept.

## The one local patch

spaCy 3.8 rejects the archive's `config.cfg` because three booleans are
quoted strings. They were changed to real booleans; nothing else was edited:

```
normalize = "False"               ->  normalize = false
include_static_vectors = "True"   ->  include_static_vectors = true   (2 places)
```

## Why the `scispacy` package is not installed

The model is an ordinary spaCy pipeline and does not need the `scispacy`
Python package to run. Installing `scispacy` would downgrade `numpy` in this
environment (it pins an older range), which could break other dependencies, so
only the model files are used. medSpaCy was also evaluated and cannot be
installed on Windows here: its `leveldb` dependency has no Windows wheel.

## Reproducing / configuring

```
python scripts/setup_ner_model.py --verify
```

downloads the archive if the folder is missing, checks the SHA-256, extracts
the model directory, applies the patch above (idempotent) and loads it once.
`--archive <file.tar.gz>` uses a local copy instead of downloading.

Environment variable `MEDICAL_NER_MODEL`:

* unset or empty: use `models/en_ner_bc5cdr_md`
* a path: use that model directory
* `off` / `0` / `none`: do not use the trained model

If the model is missing or fails to load, the app logs one warning and keeps
highlighting with the lexicons, regular expressions and `en_core_web_sm`.

Loading takes about 8–11 s on this machine (the first highlighted page, or
`medical_highlighting.preload_models()` at start-up); after that NER costs a
few milliseconds per text and results are cached per text.

The folder is listed in `models/.gitignore` because of its size; run the setup
script after cloning.
