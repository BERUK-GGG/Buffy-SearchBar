"""Buffy search API: hybrid semantic search over CTF writeups.

    uvicorn service.app:app --host 0.0.0.0 --port 8000

Env:
    INDEX_DIR      built index (default: data/index)          -> python -m pipeline.build
    EMBED_THREADS  onnxruntime threads per query (default: all cores)
    PRELOAD        "0" to skip loading the model at startup (tests)
"""
import functools
import json
import os
import pathlib
import time
from contextlib import asynccontextmanager

import numpy as np
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import JSONResponse, Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest

from pipeline import config
from pipeline.search import Index

INDEX_DIR = pathlib.Path(os.environ.get("INDEX_DIR", config.INDEX))
MAX_QUERY_CHARS = 200
MAX_K = 20

# ---- metrics -----------------------------------------------------------------------
REQUESTS = Counter("buffy_requests_total", "API requests", ["endpoint", "status"])
LATENCY = Histogram("buffy_request_seconds", "Request latency", ["endpoint"],
                    buckets=(0.01, 0.025, 0.05, 0.1, 0.2, 0.3, 0.5, 1, 2, 5))
EMBED_LATENCY = Histogram("buffy_embed_seconds", "Query embedding latency (cache misses only)",
                          buckets=(0.01, 0.025, 0.05, 0.1, 0.2, 0.3, 0.5, 1, 2))
CACHE_HITS = Counter("buffy_query_cache_hits_total", "Query vectors served from cache")
INDEX_WRITEUPS = Gauge("buffy_index_writeups", "Writeups in the loaded index")
INDEX_CHUNKS = Gauge("buffy_index_chunks", "Chunks in the loaded index")
INDEX_BUILT = Gauge("buffy_index_built_timestamp_seconds", "When the loaded index was built (unix time)")

state = {}


def load(embedder=None):
    ix = Index(INDEX_DIR, embedder=embedder)
    manifest_path = INDEX_DIR / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    state.update(index=ix, manifest=manifest)
    INDEX_WRITEUPS.set(len(ix.docs))
    INDEX_CHUNKS.set(len(ix.chunks))
    if manifest.get("built_at"):
        from datetime import datetime
        INDEX_BUILT.set(datetime.fromisoformat(manifest["built_at"]).timestamp())
    query_vector.cache_clear()
    return ix


@functools.lru_cache(maxsize=1024)
def query_vector(q):
    # repeated queries (and every keystroke-identical retry) skip the ~40-150 ms model call
    t = time.perf_counter()
    v = state["index"].embedder.query(q)
    EMBED_LATENCY.observe(time.perf_counter() - t)
    v.setflags(write=False)
    return v


def qvec(q):
    before = query_vector.cache_info().hits
    v = query_vector(q)
    if query_vector.cache_info().hits > before:
        CACHE_HITS.inc()
    return v


@asynccontextmanager
async def lifespan(app):
    if "index" not in state:
        load()
    if os.environ.get("PRELOAD", "1") != "0":
        state["index"].embedder.query("warmup")   # load the model before the first request
    yield


app = FastAPI(title="Buffy search", version="1.0", lifespan=lifespan,
              docs_url="/docs", redoc_url=None)


@app.middleware("http")
async def metrics_mw(request: Request, call_next):
    endpoint = request.url.path.split("/")[1] or "root"
    t = time.perf_counter()
    try:
        resp = await call_next(request)
    except Exception:
        REQUESTS.labels(endpoint, "500").inc()
        raise
    if endpoint != "metrics":
        LATENCY.labels(endpoint).observe(time.perf_counter() - t)
        REQUESTS.labels(endpoint, str(resp.status_code)).inc()
    return resp


def clean_query(q):
    q = " ".join(q.split())
    if not q:
        raise HTTPException(400, "empty query")
    return q[:MAX_QUERY_CHARS]


@app.get("/health")
def health():
    ix, m = state["index"], state["manifest"]
    return {"status": "ok", "writeups": len(ix.docs), "chunks": len(ix.chunks),
            "built_at": m.get("built_at"), "model": m.get("model", {}).get("name"),
            # the deploy job compares these with a fresh build to decide whether to redeploy
            "index_hash": m.get("index_hash"), "code_sha": os.environ.get("GIT_SHA", "dev")}


@app.get("/search")
def search(q: str = Query(..., max_length=1000), k: int = Query(10, ge=1, le=MAX_K),
           method: str = Query("hybrid", pattern="^(hybrid|dense|bm25)$")):
    q = clean_query(q)
    t = time.perf_counter()
    ix = state["index"]
    v = qvec(q)
    results = ix.search(q, k=k, method=method, qvec=v)
    return {
        "query": q,
        "method": method,
        "took_ms": round((time.perf_counter() - t) * 1000, 1),
        "results": results,
        "concepts": ix.concepts(q, qvec=v),     # experimental, see Index.concepts
    }


@app.get("/concepts")
def concepts(q: str = Query(..., max_length=1000)):
    q = clean_query(q)
    return {"query": q, "concepts": state["index"].concepts(q, qvec=qvec(q))}


@app.get("/similar/{doc_id}")
def similar(doc_id: str):
    ix = state["index"]
    if doc_id not in ix.docs:
        raise HTTPException(404, "unknown writeup")
    return {"id": doc_id, "similar": ix.similar(doc_id)}


@app.get("/clusters")
def clusters():
    ix = state["index"]
    return {"clusters": [
        {"id": c["id"], "label": c["label"], "terms": c["terms"], "size": c["size"],
         "writeups": [d["doc_id"] for d in c["docs"]]}
        for c in ix.clusters.values() if not c["generic"]
    ]}


@app.get("/metrics")
def metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.exception_handler(Exception)
async def unhandled(request, exc):
    return JSONResponse({"detail": "internal error"}, status_code=500)
