"""Shared fixtures for tests/test_research.py and tests/test_clinical.py.

Everything lives in temporary directories: no live users.db or data/vectorstore.
"""

import hashlib
import math
import os
import re
import tempfile
from pathlib import Path

from flask import Flask
from langchain_core.embeddings import Embeddings

import research_routes
import research_service

PROJECT_ROOT = Path(__file__).resolve().parents[1]

EFETCH_XML = b"""<?xml version="1.0" ?>
<!DOCTYPE PubmedArticleSet PUBLIC "-//NLM//DTD PubMedArticle, 1st January 2025//EN" "https://dtd.nlm.nih.gov/ncbi/pubmed/out/pubmed_250101.dtd">
<PubmedArticleSet>
<PubmedArticle><MedlineCitation Status="MEDLINE" Owner="NLM"><PMID Version="1">11111111</PMID>
<Article PubModel="Print"><Journal><ISSN IssnType="Electronic">1473-5598</ISSN><JournalIssue CitedMedium="Internet"><Volume>41</Volume><PubDate><Year>2023</Year><Month>May</Month><Day>14</Day></PubDate></JournalIssue>
<Title>Journal of hypertension</Title><ISOAbbreviation>J Hypertens</ISOAbbreviation></Journal>
<ArticleTitle>Potassium-enriched <i>salt substitutes</i> and blood pressure: a randomized trial.</ArticleTitle>
<ELocationID EIdType="doi" ValidYN="Y">10.1097/HJH.0000000000001234</ELocationID>
<Abstract><AbstractText Label="BACKGROUND" NlmCategory="BACKGROUND">Dietary sodium raises blood pressure in adults with hypertension.</AbstractText>
<AbstractText Label="METHODS" NlmCategory="METHODS">We randomized 600 adults with hypertension to a potassium-enriched salt substitute or regular salt for 12 months.</AbstractText>
<AbstractText Label="RESULTS" NlmCategory="RESULTS">The salt substitute lowered systolic blood pressure by 4.2 mm Hg compared with regular salt.</AbstractText>
<AbstractText Label="CONCLUSIONS" NlmCategory="CONCLUSIONS">Salt substitutes reduce blood pressure in hypertension.</AbstractText></Abstract>
<AuthorList CompleteYN="Y"><Author ValidYN="Y"><LastName>Smith</LastName><ForeName>Jane</ForeName><Initials>J</Initials></Author>
<Author ValidYN="Y"><LastName>Kumar</LastName><ForeName>Ravi</ForeName><Initials>R</Initials></Author>
<Author ValidYN="Y"><CollectiveName>SALT Trial Group</CollectiveName></Author></AuthorList>
<PublicationTypeList><PublicationType UI="D016428">Journal Article</PublicationType><PublicationType UI="D016449">Randomized Controlled Trial</PublicationType></PublicationTypeList>
</Article></MedlineCitation>
<PubmedData><ArticleIdList><ArticleId IdType="pubmed">11111111</ArticleId><ArticleId IdType="pmc">PMC9999999</ArticleId><ArticleId IdType="doi">10.1097/HJH.0000000000001234</ArticleId></ArticleIdList></PubmedData></PubmedArticle>

<PubmedArticle><MedlineCitation Status="Publisher" Owner="NLM"><PMID Version="1">22222222</PMID>
<Article PubModel="Electronic"><Journal><JournalIssue><PubDate><MedlineDate>2024 Jan-Feb</MedlineDate></PubDate></JournalIssue><Title>medRxiv</Title><ISOAbbreviation>medRxiv</ISOAbbreviation></Journal>
<ArticleTitle>Salt substitute use and blood pressure in older adults: a cohort preprint.</ArticleTitle>
<Abstract><AbstractText>In a cohort of 2000 older adults, salt substitute use was not associated with lower blood pressure after adjustment.</AbstractText></Abstract>
<AuthorList><Author><LastName>Lee</LastName><Initials>H</Initials></Author></AuthorList>
<PublicationTypeList><PublicationType>Preprint</PublicationType></PublicationTypeList>
</Article></MedlineCitation></PubmedArticle>

<PubmedArticle><MedlineCitation Status="MEDLINE" Owner="NLM"><PMID Version="1">33333333</PMID>
<Article><Journal><JournalIssue><PubDate><Year>2019</Year></PubDate></JournalIssue><Title>Lancet</Title><ISOAbbreviation>Lancet</ISOAbbreviation></Journal>
<ArticleTitle>Retracted: salt and blood pressure.</ArticleTitle>
<Abstract><AbstractText>Retracted abstract text about salt and blood pressure.</AbstractText></Abstract>
<AuthorList><Author><LastName>Fake</LastName><Initials>F</Initials></Author></AuthorList>
<PublicationTypeList><PublicationType>Journal Article</PublicationType><PublicationType>Retracted Publication</PublicationType></PublicationTypeList>
</Article></MedlineCitation></PubmedArticle>

<PubmedArticle><MedlineCitation Status="MEDLINE" Owner="NLM"><PMID Version="1">44444444</PMID>
<Article><Journal><JournalIssue><PubDate><Year>2022</Year><Month>11</Month></PubDate></JournalIssue><Title>Hypertension research</Title><ISOAbbreviation>Hypertens Res</ISOAbbreviation></Journal>
<ArticleTitle>Guideline for the management of hypertension: dietary sodium.</ArticleTitle>
<Abstract><AbstractText>This practice guideline recommends reducing dietary sodium and considering salt substitutes for adults with hypertension.</AbstractText></Abstract>
<AuthorList><Author><LastName>Tanaka</LastName><Initials>K</Initials></Author><Author><LastName>Ito</LastName><Initials>M</Initials></Author></AuthorList>
<PublicationTypeList><PublicationType>Journal Article</PublicationType><PublicationType>Practice Guideline</PublicationType></PublicationTypeList>
</Article></MedlineCitation></PubmedArticle>
</PubmedArticleSet>
"""

ESEARCH_JSON = b'{"header":{"type":"esearch"},"esearchresult":{"count":"4","retmax":"4","idlist":["11111111","22222222","33333333","44444444"]}}'


class HashEmbeddings(Embeddings):
    """Deterministic bag-of-words embeddings (unit length) for offline tests."""

    dim = 256

    def _vector(self, text):
        vector = [0.0] * self.dim
        for token in re.findall(r"[a-z0-9]+", text.lower()):
            if len(token) < 3:
                continue
            index = int(hashlib.md5(token.encode()).hexdigest(), 16) % self.dim
            vector[index] += 1.0
        norm = math.sqrt(sum(v * v for v in vector)) or 1.0
        return [v / norm for v in vector]

    def embed_documents(self, texts):
        return [self._vector(t) for t in texts]

    def embed_query(self, text):
        return self._vector(text)


class FakeFetcher:
    def __init__(self, esearch=ESEARCH_JSON, efetch=EFETCH_XML, fail=False):
        self.urls = []
        self.esearch, self.efetch, self.fail = esearch, efetch, fail

    def __call__(self, url, timeout):
        self.urls.append(url)
        if self.fail:
            raise OSError("network down")
        return self.esearch if "esearch.fcgi" in url else self.efetch


def fake_client(fetcher=None):
    return research_service.PubMedClient(fetcher or FakeFetcher(), sleep=lambda s: None)


class FakeLLM:
    """Records prompts; returns a fixed reply (string or callable(prompt))."""

    def __init__(self, reply):
        self.reply = reply
        self.prompts = []

    def invoke(self, prompt):
        self.prompts.append(prompt)
        return self.reply(prompt) if callable(self.reply) else self.reply


def make_store(root, max_distance=1.8):
    return research_service.ResearchStore(
        os.path.join(root, "users.db"), os.path.join(root, "research_faiss"), HashEmbeddings(),
        max_distance=max_distance,
    )


def make_app(root, llm=None, client=None, store_max_distance=1.8, audit=None):
    app = Flask(__name__, template_folder=str(PROJECT_ROOT / "templates"))
    app.secret_key = "test-secret"
    app.config["TESTING"] = True
    llm = llm or FakeLLM("No answer.")
    store = research_routes.init_research(
        app, embeddings=HashEmbeddings(), llm_factory=lambda: llm,
        db_path=os.path.join(root, "users.db"), index_dir=os.path.join(root, "research_faiss"),
        pubmed_client=client or fake_client(), register_handlers=False, audit=audit,
    )
    store.max_distance = store_max_distance
    return app, store, llm


def login(client, role):
    with client.session_transaction() as sess:
        sess.clear()
        if role == "admin":
            sess["admin_logged_in"] = True
            sess["admin_csrf_token"] = "admin-token"
        elif role in ("patient", "clinician"):
            sess["user"] = f"{role}1"
            sess["role"] = role
            sess["csrf_token"] = "user-token"
    return "admin-token" if role == "admin" else "user-token"


class TempDirMixin:
    def make_tempdir(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        return tmp.name
