"""Find the clauses most likely to answer a question.

  keyword   BM25, which matches exact words.
  semantic  Embeddings, which match meaning. This is the one the assistant uses.
  hybrid    Both lists merged by reciprocal rank fusion, which uses ranks alone because BM25
            scores and cosine similarities are not on the same scale.

Hybrid search is often the default advice. Here it did worse than embeddings alone on the practice
questions: people ask about "selling units" and the rules say "repurchase", so the keyword list
mostly adds noise. The other two stay so that the comparison can be rerun.
"""
import json
import re
from pathlib import Path

import faiss
import numpy as np
from rank_bm25 import BM25Okapi

STOPWORDS = set(
    "a an and are as at be by can do does for from has have how i if in is it its may must of on or "
    "shall should such that the their there these they this to was what when where which who will with".split()
)


def tokenize(text):
    words = re.findall(r"[a-z0-9]+(?:\.[0-9]+)*", text.lower())
    return [w for w in words if w not in STOPWORDS]


def load_chunks(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def query_prompt(question):
    return f"task: search result | query: {question}"


def document_prompt(chunk):
    return f"title: {chunk['heading']} | text: {chunk['text']}"


def search_text(chunk):
    """The heading goes in with the text so a short clause keeps its context."""
    return f"{chunk['heading']}\n{chunk['text']}"


def fuse(rankings, k=60):
    """Reciprocal rank fusion: each list gives an item 1 / (k + rank) points."""
    scores = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            scores[item] = scores.get(item, 0.0) + 1.0 / (k + rank)
    return sorted(scores, key=lambda item: -scores[item])


class Searcher:
    """embed(list_of_texts, is_query) must return one vector per text."""

    def __init__(self, chunks, vectors, embed):
        if len(chunks) != len(vectors):
            raise ValueError(f"{len(chunks)} chunks but {len(vectors)} vectors: rebuild the index")
        self.chunks = chunks
        self.embed = embed
        self.bm25 = BM25Okapi([tokenize(search_text(c)) for c in chunks])
        vectors = np.array(vectors, dtype="float32")
        faiss.normalize_L2(vectors)
        self.index = faiss.IndexFlatIP(vectors.shape[1])  # exact cosine search
        self.index.add(vectors)

    @classmethod
    def load(cls, folder, embed):
        folder = Path(folder)
        return cls(load_chunks(folder / "chunks.jsonl"), np.load(folder / "vectors.npy"), embed)

    def keyword(self, question, n=30):
        scores = self.bm25.get_scores(tokenize(question))
        order = np.argsort(-scores, kind="stable")[:n]
        return [int(i) for i in order if scores[i] > 0]

    def nearest(self, question, n):
        query = np.array(self.embed([question], True), dtype="float32")
        faiss.normalize_L2(query)
        scores, rows = self.index.search(query, min(n, len(self.chunks)))
        return scores[0], rows[0]

    def semantic(self, question, n=30):
        return [int(i) for i in self.nearest(question, n)[1]]

    def best_score(self, question):
        """Cosine similarity of the closest clause: 1 is the same meaning, 0 is unrelated."""
        return float(self.nearest(question, 1)[0][0])

    def search(self, question, method="semantic", top=5):
        if method == "keyword":
            order = self.keyword(question)
        elif method == "semantic":
            order = self.semantic(question)
        elif method == "hybrid":
            order = fuse([self.keyword(question), self.semantic(question)])
        else:
            raise ValueError(f"unknown search method: {method}")
        return [self.chunks[i] for i in order[:top]]
