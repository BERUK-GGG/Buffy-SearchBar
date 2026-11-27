"""Hybrid search over a built index: dense (embeddings) + BM25, fused with RRF.
Shared by evaluate.py now and by the search service later."""
import json
import re

import numpy as np
from rank_bm25 import BM25Okapi

from . import config

TOKEN = re.compile(r"[a-z0-9_]+")


def tokenize(t):
    return TOKEN.findall(t.lower())


def rank_docs(chunk_scores, doc_ids):
    """Max-pool chunk scores per writeup -> (ranked doc ids, {doc: (score, best chunk index)})."""
    best = {}
    for i, (s, d) in enumerate(zip(chunk_scores, doc_ids)):
        if d not in best or s > best[d][0]:
            best[d] = (float(s), i)
    return sorted(best, key=lambda d: best[d][0], reverse=True), best


CODE_START = ("$", "#", "<", "{", "[", "|", "┌", "└", "-", ">", "def ", "function ", "import ", "from ",
              "return ", "if ", "for ", "while ", "echo ", "curl ", "sudo ", "cat ")


def prose_snippet(body, n=240):
    """First prose-looking lines of a chunk, skipping commands, tool output and code
    ("root:x:0:0:...", "<?xml ...", "$ nmap ..."), which make poor result snippets."""
    good = []
    for line in body.splitlines():
        s = line.strip()
        if (len(s) < 25 or s.startswith(CODE_START) or s.endswith(("{", "}", ";", ")", ","))
                or "|" in s or "   " in s):                     # tables / aligned tool output
            continue
        letters = sum(ch.isalpha() or ch == " " for ch in s)
        if letters / len(s) >= 0.8:
            good.append(s)
        if sum(map(len, good)) >= n:
            break
    text = " ".join(good) if good else " ".join(body.split())
    return text[:n]


def rrf(*rankings, k=config.RRF_K):
    score = {}
    for r in rankings:
        for i, d in enumerate(r):
            score[d] = score.get(d, 0) + 1 / (k + i + 1)
    return sorted(score, key=score.get, reverse=True)


class Index:
    def __init__(self, index_dir=config.INDEX, embedder=None):
        self.chunks = json.loads((index_dir / "chunks.json").read_text())
        self.docs = {d["id"]: d for d in json.loads((index_dir / "docs.json").read_text())}
        self.clusters = {c["id"]: c for c in json.loads((index_dir / "clusters.json").read_text())}
        self.X = np.load(index_dir / "vectors.npy").astype(np.float32)
        self.doc_ids = [c["doc_id"] for c in self.chunks]
        self.recap = np.array([c.get("recap", False) for c in self.chunks])
        self.doc_chunks = {}
        for i, d in enumerate(self.doc_ids):
            self.doc_chunks.setdefault(d, []).append(i)
        self.neighbors = json.loads((index_dir / "doc_neighbors.json").read_text()) \
            if (index_dir / "doc_neighbors.json").exists() else {}
        self.bm25 = BM25Okapi([tokenize(c["text"]) for c in self.chunks])
        self._embedder = embedder

    @property
    def embedder(self):
        if self._embedder is None:
            from .embed import Embedder
            self._embedder = Embedder()
        return self._embedder

    def _snippet_chunk(self, doc_id, sims):
        """Best-matching chunk of a writeup, preferring real sections over recap ones
        (Summary/Attack Chain mention everything, so they'd otherwise win the snippet)."""
        idx = self.doc_chunks[doc_id]
        real = [i for i in idx if not self.recap[i]] or idx
        return max(real, key=lambda i: sims[i])

    def search(self, query, k=10, method="hybrid", qvec=None):
        sims = self.X @ (self.embedder.query(query) if qvec is None else qvec)
        dense_rank, dense_best = rank_docs(sims, self.doc_ids)
        if method == "dense":
            ranked = dense_rank
        else:
            bm_rank, _ = rank_docs(self.bm25.get_scores(tokenize(query)), self.doc_ids)
            ranked = bm_rank if method == "bm25" else rrf(dense_rank, bm_rank)
        out = []
        for d in ranked[:k]:
            score = dense_best[d][0]
            c = self.chunks[self._snippet_chunk(d, sims)]
            out.append({
                "id": d,
                "index_id": self.docs[d].get("index_id", d),     # the id used by the site's ctf-index.json
                "title": self.docs[d]["title"],
                "platform": self.docs[d]["platform"],
                "section": c["section"],
                "snippet": prose_snippet(c["body"]),
                "score": round(score, 4),
                "cluster": c.get("cluster", -1),
            })
        return out

    def concepts(self, query, k=25, max_clusters=3, min_ratio=0.4, qvec=None):
        """EXPERIMENTAL. Free text -> technique clusters: the k nearest chunks vote (weighted by
        similarity) for their non-generic cluster; a runner-up only counts if its vote is
        >= min_ratio of the winner's.

        Known limit: it always answers. Unsupervised clusters can't say "nothing fits"; neither an
        absolute similarity cutoff nor a z-score separated good from bad queries in testing
        ("how to bake bread" outscored "php exploits"). Curated cluster labels would fix this.
        """
        sims = self.X @ (self.embedder.query(query) if qvec is None else qvec)
        votes = {}
        for i in np.argsort(-sims)[:k]:
            cid = self.chunks[i].get("cluster", -1)
            if cid != -1 and not self.clusters[cid]["generic"]:
                votes[cid] = votes.get(cid, 0.0) + float(sims[i])
        if not votes:
            return []
        ranked = sorted(votes, key=votes.get, reverse=True)
        top = votes[ranked[0]]
        return [{"id": cid, "label": self.clusters[cid]["label"], "terms": self.clusters[cid]["terms"][:6],
                 "vote": round(votes[cid] / top, 3)}
                for cid in ranked[:max_clusters] if votes[cid] >= min_ratio * top]

    def similar(self, doc_id):
        return [{"id": d, "index_id": self.docs[d].get("index_id", d), "title": self.docs[d]["title"],
                 "platform": self.docs[d]["platform"], "score": s}
                for d, s in self.neighbors.get(doc_id, []) if d in self.docs]


# ---------------------------------------------------------------------------------------
# CLI for trying queries:
#   python -m pipeline.search "php exploits" "docker escape"     # one-shot
#   python -m pipeline.search                                    # interactive prompt
#   python -m pipeline.search -m all "sql injection"             # compare dense / bm25 / hybrid
# In the prompt, prefix a query with  :dense  :bm25  or  :all  to switch method.
def _print_results(ix, query, method, k, show_snippet):
    import time
    t = time.perf_counter()
    qv = ix.embedder.query(query)
    t_embed = (time.perf_counter() - t) * 1000
    methods = ["dense", "bm25", "hybrid"] if method == "all" else [method]
    concepts = ix.concepts(query, qvec=qv)
    print(f"\n\033[1m>>> {query}\033[0m   (embed {t_embed:.0f} ms)")
    print("    concepts: " + (", ".join(f"[{c['label']}] {c['vote']:.2f}" for c in concepts) or "-"))
    for m in methods:
        t = time.perf_counter()
        res = ix.search(query, k=k, method=m, qvec=qv)
        t_search = (time.perf_counter() - t) * 1000
        print(f"  \033[36m{m}\033[0m ({t_search:.1f} ms)")
        for i, r in enumerate(res, 1):
            title = r["title"].split(" - ")[0]
            print(f"   {i:2}. {title:22.22} {r['platform'][:9]:9}  {r['score']:.3f}  \033[2m{r['section'][:55]}\033[0m")
            if show_snippet:
                print("       " + " ".join(r["snippet"].split())[:150])


def main():
    import argparse
    import time
    ap = argparse.ArgumentParser(description="Try queries against the built index (data/index/).")
    ap.add_argument("queries", nargs="*")
    ap.add_argument("-m", "--method", default="hybrid", choices=["hybrid", "dense", "bm25", "all"])
    ap.add_argument("-k", type=int, default=5)
    ap.add_argument("-s", "--snippet", action="store_true", help="show the matching text")
    a = ap.parse_args()

    t = time.perf_counter()
    ix = Index()
    ix.embedder  # load the model now so query timings are honest
    print(f"loaded {len(ix.docs)} writeups / {len(ix.chunks)} chunks / {len(ix.clusters)} clusters "
          f"in {time.perf_counter() - t:.1f}s")

    if a.queries:
        for q in a.queries:
            _print_results(ix, q, a.method, a.k, a.snippet)
        return
    print("type a query (prefix :dense :bm25 :all to switch method, :s to toggle snippets, empty line to quit)")
    method, snippet = a.method, a.snippet
    while True:
        try:
            q = input("\nsearch> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not q:
            break
        if q == ":s":
            snippet = not snippet
            print("snippets", "on" if snippet else "off")
            continue
        m = method
        for p in ("dense", "bm25", "all", "hybrid"):
            if q.startswith(f":{p} "):
                m, q = p, q[len(p) + 2:]
        _print_results(ix, q, m, a.k, snippet)


if __name__ == "__main__":
    main()
