# ctf-knowledge

Semantic search, technique clustering and an RDF knowledge graph over the CTF writeups shown on
[berukgebru.com](https://berukgebru.com). This is the sibling project to `../Portfolio`.

**Status: Phase 1.** The CPU pipeline is built. Phase 0 notebooks are kept for experiments.

## Pipeline (CPU only, no GPU or torch)

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements-pipeline.txt
.venv/bin/python -m pipeline.build              # fetch new writeups, embed only what changed, rebuild
.venv/bin/python -m pipeline.build --refetch    # after editing a writeup in Drive
.venv/bin/python -m pipeline.evaluate --per-query
```

| module | does |
|---|---|
| `fetch.py` | writeups via the portfolio's public Drive proxy -> `data/raw/` |
| `chunk.py` | heading-based chunks; flags recap sections (Summary, Attack Chain, ...) |
| `embed.py` | mxbai-embed-large **int8 ONNX** on CPU; content-hash cache in `data/cache/` |
| `cluster.py` | UMAP + HDBSCAN on title-less vectors (recap excluded), c-TF-IDF labels |
| `rdf.py` | knowledge graph -> `graph.ttl` |
| `search.py` | hybrid search (dense + BM25, RRF) and free-text -> concept clusters; used by the future service |
| `build.py` | runs everything -> `data/index/` (what the service ships) + `manifest.json` with eval scores |

Cost on a laptop i5-8350U: cold build ~15 min (665 chunks x 2 views), cached rebuild ~13 s,
a new writeup ~1 min. Search quality: hybrid nDCG@10 0.848 (the fp16 GPU run on Colab: 0.839).

## Notebooks

| # | notebook | what it answers | outputs (`data/out/`) |
|---|---|---|---|
| 01 | `fetch_and_chunk` | Get the writeups; how should we cut them up? | `docs.json`, `chunks_{heading,fixed}.json` |
| 02 | `embed_compare_models` | Which embedding model + chunking finds the right writeups? Dense vs BM25 vs hybrid? | `chunks.json`, `vectors.npy`, `model_choice.json`, `eval_results.csv` |
| 03 | `cluster_explore` | Do technique groups emerge on their own? (UMAP + HDBSCAN + c-TF-IDF) | `clusters.json`, `chunk_clusters.json`, `doc_neighbors.json`, `cluster_map.html` |
| 04 | `rdf_sparql` | Writeups/clusters as RDF triples, queried with SPARQL; semantic → graph search | `graph.ttl` |

Run them in order: each one reads the previous one's outputs. The eval set is `eval/queries.yaml`, and the
ontology is `ontology/ctf.ttl`.

Writeups are fetched through the portfolio's public `/api/drive/` proxy, so **no API key is needed**.

## Run locally (CPU)

```bash
python3 -m venv .venv
.venv/bin/pip install torch --index-url https://download.pytorch.org/whl/cpu   # avoids the multi-GB CUDA build
.venv/bin/pip install -r requirements.txt
.venv/bin/jupyter lab notebooks/
```

On CPU, notebook 02 only runs the three small models (`QUICK` mode, ~10 min).

## Run on Google Colab (GPU)

1. Copy this whole folder to **My Drive/ctf-knowledge** (or sync it with Google Drive for desktop).
2. In Drive, open a notebook → *Open with → Google Colaboratory*.
3. *Runtime → Change runtime type → T4 GPU*.
4. Run all. The first cell mounts Drive. Dependencies are installed automatically and outputs land in
   `My Drive/ctf-knowledge/data/out`, so the next notebook (and your synced local copy) picks them up.

On GPU, notebook 02 compares all 7 models (adds bge-large, e5-large, mxbai-large, nomic).
