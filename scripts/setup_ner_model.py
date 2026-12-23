"""Download and patch the scispaCy BC5CDR NER model used by medical_highlighting.py.

Idempotent: if the model is already in place it is only (re)patched/verified.

    python scripts/setup_ner_model.py            # download if missing, patch
    python scripts/setup_ner_model.py --verify   # ... and load it once
    python scripts/setup_ner_model.py --archive path/to/en_ner_bc5cdr_md-0.5.4.tar.gz

The scispacy *package* is deliberately not installed (it would downgrade
numpy in this environment); the model is a plain spaCy pipeline and loads with
spaCy 3.8 once two quoted booleans in its config.cfg are fixed. See
models/README.md.
"""

import argparse
import hashlib
import os
import re
import shutil
import sys
import tarfile
import tempfile
import urllib.request

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_TARGET = os.path.join(PROJECT_ROOT, "models", "en_ner_bc5cdr_md")
MODEL_URL = (
    "https://s3-us-west-2.amazonaws.com/ai2-s2-scispacy/releases/v0.5.4/"
    "en_ner_bc5cdr_md-0.5.4.tar.gz"
)
# SHA-256 of the archive downloaded on 2026-12-07 (119,752,869 bytes).
MODEL_SHA256 = "ffc73130a710edf851206199720cb2c744a043e032f5da6ba4bb36863deca778"
MODEL_PREFIX = "en_ner_bc5cdr_md-0.5.4/en_ner_bc5cdr_md/en_ner_bc5cdr_md-0.5.4/"
QUOTED_BOOLEAN = re.compile(r'^([ \t]*[\w.]+[ \t]*=[ \t]*)"(True|False)"[ \t]*$', re.MULTILINE)


def patch_config(model_dir):
    """Turn ``key = "True"``/``"False"`` into spaCy 3.8 booleans. Returns lines changed."""
    config_path = os.path.join(model_dir, "config.cfg")
    with open(config_path, "r", encoding="utf-8") as handle:
        original = handle.read()
    patched, count = QUOTED_BOOLEAN.subn(
        lambda match: match.group(1) + match.group(2).lower(), original
    )
    if count:
        with open(config_path, "w", encoding="utf-8", newline="") as handle:
            handle.write(patched)
    return count


def sha256_of(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download(url, destination):
    print(f"Downloading {url} ...")
    request = urllib.request.Request(url, headers={"User-Agent": "model-setup-script"})
    with urllib.request.urlopen(request, timeout=120) as response, open(destination, "wb") as out:
        shutil.copyfileobj(response, out, length=1024 * 1024)


def extract_model(archive, target):
    """Extract only the model directory from the sdist archive into ``target``."""
    with tempfile.TemporaryDirectory(prefix="bc5cdr_") as work_dir:
        with tarfile.open(archive, "r:gz") as tar:
            members = [m for m in tar.getmembers() if m.name.startswith(MODEL_PREFIX)]
            if not members:
                raise RuntimeError("The archive does not contain the expected model directory.")
            tar.extractall(work_dir, members=members, filter="data")
        extracted = os.path.join(work_dir, *MODEL_PREFIX.strip("/").split("/"))
        os.makedirs(os.path.dirname(target), exist_ok=True)
        shutil.move(extracted, target)


def verify(target):
    import spacy

    nlp = spacy.load(
        target, exclude=["tok2vec", "tagger", "attribute_ruler", "lemmatizer", "parser"]
    )
    document = nlp("The patient with hypertension was given amlodipine.")
    found = [(entity.text, entity.label_) for entity in document.ents]
    print("Verification entities:", found)
    return found


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--target", default=os.getenv("MEDICAL_NER_MODEL") or DEFAULT_TARGET)
    parser.add_argument("--archive", help="Use a local copy of the .tar.gz instead of downloading.")
    parser.add_argument("--verify", action="store_true", help="Load the model once afterwards.")
    parser.add_argument(
        "--skip-checksum", action="store_true", help="Do not check the archive SHA-256."
    )
    args = parser.parse_args(argv)
    target = os.path.abspath(args.target)

    if os.path.isfile(os.path.join(target, "config.cfg")):
        print(f"Model already present at {target}")
    else:
        with tempfile.TemporaryDirectory(prefix="bc5cdr_dl_") as download_dir:
            archive = args.archive
            if not archive:
                archive = os.path.join(download_dir, "en_ner_bc5cdr_md-0.5.4.tar.gz")
                download(MODEL_URL, archive)
            if not args.skip_checksum:
                actual = sha256_of(archive)
                if actual != MODEL_SHA256:
                    print(f"Checksum mismatch: {actual} != {MODEL_SHA256}", file=sys.stderr)
                    return 1
            extract_model(archive, target)
        print(f"Model extracted to {target}")

    changed = patch_config(target)
    print(f"config.cfg: {changed} quoted boolean(s) patched" if changed else "config.cfg already patched")
    if args.verify:
        verify(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
