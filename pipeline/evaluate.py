"""Score a built index against eval/queries.yaml (same metrics as notebook 02).

    python -m pipeline.evaluate            # summary
    python -m pipeline.evaluate --per-query
"""
import argparse
import json

import numpy as np
import yaml

from . import config
from .search import Index


def metrics(ranked, relevant, k=5):
    rel = set(relevant)
    r_at_k = len([d for d in ranked[:k] if d in rel]) / min(k, len(rel))
    mrr = next((1 / (i + 1) for i, d in enumerate(ranked) if d in rel), 0.0)
    dcg = sum(1 / np.log2(i + 2) for i, d in enumerate(ranked[:10]) if d in rel)
    idcg = sum(1 / np.log2(i + 2) for i in range(min(10, len(rel))))
    return {"R@5": r_at_k, "MRR": mrr, "nDCG@10": dcg / idcg}


def load_eval(docs):
    queries = yaml.safe_load(config.EVAL_FILE.read_text())["queries"]
    for q in queries:
        if "relevant_platform" in q:
            q["relevant"] = [d for d in docs if docs[d]["platform"] == q["relevant_platform"]]
    missing = {r for q in queries for r in q["relevant"]} - set(docs)
    assert not missing, f"eval references unknown doc ids: {missing}"
    return queries


def evaluate(index=None, per_query=False, log=print):
    index = index or Index()
    queries = load_eval(index.docs)
    qvecs = index.embedder.encode([config.MODEL["query_prefix"] + q["q"] for q in queries])
    rows = []
    for q, qv in zip(queries, qvecs):
        for method in ("dense", "bm25", "hybrid"):
            ranked = [r["id"] for r in index.search(q["q"], k=len(index.docs), method=method, qvec=qv)]
            rows.append({"q": q["q"], "kind": q["kind"], "method": method, **metrics(ranked, q["relevant"])})

    summary = {}
    for method in ("dense", "bm25", "hybrid"):
        sel = [r for r in rows if r["method"] == method]
        summary[method] = {m: round(float(np.mean([r[m] for r in sel])), 3) for m in ("R@5", "MRR", "nDCG@10")}
        for kind in sorted({r["kind"] for r in sel}):
            summary[method][f"nDCG@10 {kind}"] = round(float(np.mean([r["nDCG@10"] for r in sel if r["kind"] == kind])), 3)
    log("eval:")
    for method, s in summary.items():
        log(f"  {method:7} " + "  ".join(f"{k} {v:.3f}" for k, v in s.items()))
    if per_query:
        hy = sorted((r for r in rows if r["method"] == "hybrid"), key=lambda r: r["nDCG@10"])
        for r in hy:
            log(f"  {r['nDCG@10']:.2f}  [{r['kind']}] {r['q']}")
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-query", action="store_true")
    evaluate(per_query=ap.parse_args().per_query)
