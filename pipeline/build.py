"""Build the search index + knowledge graph on CPU.

    python -m pipeline.build                 # fetch new writeups, embed only what changed, rebuild
    python -m pipeline.build --refetch       # re-download every writeup (after editing one in Drive)
    python -m pipeline.build --offline       # no network; use data/raw as-is
    python -m pipeline.build --no-eval

Output: data/index/  (chunks.json, docs.json, vectors.npy, clusters.json, doc_neighbors.json,
graph.ttl, manifest.json), which is everything the search service needs.
"""
import argparse
import datetime
import hashlib
import json
import time

import numpy as np

from . import config
from .chunk import chunk_all
from .cluster import cluster
from .embed import embed_chunks
from .fetch import fetch
from .rdf import build_graph


def build(refetch=False, offline=False, run_eval=True, log=print):
    t0 = time.time()
    docs = fetch(force=refetch, offline=offline, log=log)
    chunks = chunk_all(docs, log=log)
    X, C = embed_chunks(chunks, log=log)
    labels, clusters, neighbors = cluster(chunks, X, C, docs, log=log)
    for c, lab in zip(chunks, labels):
        c["cluster"] = int(lab)
    graph = build_graph(docs, chunks, labels, clusters, neighbors, log=log)

    out = config.INDEX
    out.mkdir(parents=True, exist_ok=True)
    slim = [{k: c[k] for k in ("chunk_id", "doc_id", "section", "text", "body", "recap", "cluster")} for c in chunks]
    (out / "chunks.json").write_text(json.dumps(slim))
    (out / "docs.json").write_text(json.dumps(docs, indent=1))
    np.save(out / "vectors.npy", X.astype(np.float16))          # half the size; scores unaffected at this scale
    (out / "clusters.json").write_text(json.dumps(clusters, indent=1))
    (out / "doc_neighbors.json").write_text(json.dumps(neighbors, indent=1))
    graph.serialize(out / "graph.ttl", format="turtle")

    # Content hash of what search serves. graph.ttl is excluded: rdflib gives blank nodes random
    # ids on every run, and the graph is derived from these files anyway.
    h = hashlib.sha256()
    for name in ("docs.json", "chunks.json", "vectors.npy", "clusters.json", "doc_neighbors.json"):
        h.update((out / name).read_bytes())

    manifest = {
        "index_hash": h.hexdigest()[:16],
        "built_at": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "model": config.MODEL,
        "writeups": len(docs),
        "chunks": len(chunks),
        "clusters": len(clusters),
        "triples": len(graph),
    }
    if run_eval:
        from .evaluate import evaluate
        manifest["eval"] = evaluate(log=log)
    manifest["build_seconds"] = round(time.time() - t0, 1)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    log(f"build: done in {manifest['build_seconds']}s -> {out}")
    return manifest


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--refetch", action="store_true")
    ap.add_argument("--offline", action="store_true")
    ap.add_argument("--no-eval", action="store_true")
    a = ap.parse_args()
    build(refetch=a.refetch, offline=a.offline, run_eval=not a.no_eval)
