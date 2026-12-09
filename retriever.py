from collections import defaultdict
from dataclasses import dataclass
import re
import time

from rank_bm25 import BM25Plus

from okf_loader import Document, LINK


STOP_WORDS = frozenset(
    "a an and are as at be by can do does for from has have how i in is it me "
    "of on or should the their this to was were what when where which who will with you".split()
)


def tokenize(text: str) -> list[str]:
    return [word for word in re.findall(r"[^\W_]+", text.casefold()) if word not in STOP_WORDS]


@dataclass(frozen=True)
class Retrieval:
    documents: tuple[Document, ...]
    elapsed_ms: float


class Retriever:
    def __init__(self, documents: dict[str, Document]):
        self.documents = dict(documents)
        self.sources = tuple(sorted(documents))
        ordered = [documents[source] for source in self.sources]
        corpus = [tokenize(" ".join((doc.title, *doc.tags, LINK.sub("", doc.body))))
                  for doc in ordered]
        self.index = BM25Plus(corpus) if any(corpus) else None
        postings = defaultdict(list)
        for i, terms in enumerate(corpus):
            for term in set(terms):
                postings[term].append(i)

        # Keep ordinary single-keyword searches. Require another signal when a
        # term occurs in at least 80% of the corpus and at least ten documents.
        common_cutoff = max(10, 0.8 * len(ordered))
        self.postings = {term: ids for term, ids in postings.items() if len(ids) < common_cutoff}
        self.title_phrases = {}
        if self.index is not None:
            for i, doc in enumerate(ordered):
                terms = tokenize(doc.title)
                if len(terms) >= 2 and any(term in self.postings for term in terms):
                    phrase = f" {' '.join(terms)} "
                    weight = sum(self.index.idf[term] for term in set(terms))
                    self.title_phrases[i] = (phrase, weight)

    def search(self, question: str) -> Retrieval:
        start = time.perf_counter()
        tokens = tokenize(question)
        terms = tuple(dict.fromkeys(tokens))
        candidates = sorted({i for term in terms for i in self.postings.get(term, ())})
        hits = ()
        if self.index is not None and candidates:
            scores = self.index.get_batch_scores(terms, candidates)
            query_phrase = f" {' '.join(tokens)} "
            for position, candidate in enumerate(candidates):
                title = self.title_phrases.get(candidate)
                if title is not None and title[0] in query_phrase:
                    scores[position] += title[1]
            top = candidates[max(range(len(scores)), key=scores.__getitem__)]
            seed = self.documents[self.sources[top]]
            hits = (seed, *(self.documents[source] for source in seed.links
                            if source != seed.source and source in self.documents))
        return Retrieval(hits, (time.perf_counter() - start) * 1000)
