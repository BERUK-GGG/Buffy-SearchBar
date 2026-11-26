# Buffy Search Bar

[![ci](https://github.com/BERUK-GGG/Buffy-SearchBar/actions/workflows/ci.yml/badge.svg)](https://github.com/BERUK-GGG/Buffy-SearchBar/actions/workflows/ci.yml)

Semantic search, technique clustering and a small RDF knowledge graph over the CTF writeups shown on
[berukgebru.com/ctf/](https://berukgebru.com/ctf/). It's a sibling project to the site.

The site's search only matched titles, so searching `php exploits` or `tryhackme` returned nothing.
This project indexes the content of the writeups, so a query finds the section where something
actually happened, even when the writeup uses different words.

```
query: "breaking out of containers"
  1. Matryoshka   Level 2 - Docker Socket Escape > Container Inspection
  2. Sequence     Docker Environment Discovery > Identifying Docker Containers
  3. contrabando  Docker Container Enumeration
```

## How it works

```
writeups (Google Drive, via the site's proxy)
   │
   ├─ chunk by markdown heading (~90 words; code output truncated)
   ├─ embed with mxbai-embed-large-v1 (int8 ONNX, CPU)
   │     search view:  title + section + body
   │     cluster view: section + body   ← without the title, chunks cluster by writeup, not technique
   ├─ UMAP → HDBSCAN → c-TF-IDF labels  → technique clusters ("lfi, ssrf, php", "docker, container, escape")
   └─ RDF graph (writeups, platforms, sections, clusters, similarity) → SPARQL
                                │
query ──▶ dense (cosine) ─┐     ▼
      └─▶ BM25 ──────────┴─▶ reciprocal rank fusion ──▶ ranked writeups + matching section
```

## Results

Evaluated on 34 hand-labelled queries (`eval/queries.yaml`): paraphrased ("making the server send
requests to internal services"), exact-term ("XXE") and metadata ("tryhackme").

| model (heading chunks, hybrid) | nDCG@10 | semantic | lexical |
|---|---|---|---|
| **mxbai-embed-large-v1** | **0.839** | **0.824** | 0.908 |
| bge-large-en-v1.5 | 0.839 | 0.811 | 0.996 |
| nomic-embed-text-v1.5 | 0.825 | 0.795 | 0.996 |
| e5-large-v2 | 0.815 | 0.786 | 0.982 |
| bge-base-en-v1.5 | 0.790 | 0.767 | 0.908 |
| all-MiniLM-L6-v2 | 0.736 | 0.738 | 0.653 |

| retrieval method (mxbai, int8 on CPU) | nDCG@10 |
|---|---|
| BM25 only | 0.743 |
| embeddings only | 0.806 |
| **hybrid (RRF)** | **0.848** |

Things that turned out to matter:
- **Hybrid beats either method on its own.** Embeddings handle paraphrases; BM25 handles exact names and acronyms.
- **Heading chunks beat fixed windows**, especially for exact-term queries (0.91 vs 0.75).
- **int8 quantisation costs nothing measurable** (0.836 vs 0.839 for fp16 on GPU), at ~3× the CPU speed.
- **Recap sections** (Summary, Attack Chain…) mention every technique. They're kept for search but
  excluded from clustering and from result snippets.
- **Concept lookup always answers.** Mapping a query to a cluster works for real topics, but neither an
  absolute similarity cutoff nor a z-score could tell good queries from nonsense ones. It's exposed as an
  experimental field until the clusters get curated labels.

## Repo layout

| path | |
|---|---|
| `notebooks/` | Phase 0 experiments, Colab-ready (GPU): chunking, model comparison, clustering, RDF/SPARQL |
| `pipeline/` | CPU build: fetch → chunk → embed (cached by content hash) → cluster → RDF → eval |
| `service/` | FastAPI search API with Prometheus metrics |
| `eval/queries.yaml` | evaluation set |
| `ontology/ctf.ttl` | RDF vocabulary |
| `tests/` | unit + API tests with a model-free fixture index |

Writeups are fetched through the site's public `/api/drive/` proxy, so no API key is needed.

## Run it

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements-pipeline.txt -r requirements-service.txt

.venv/bin/python -m pipeline.build              # ~15 min cold on a laptop CPU, ~15 s when nothing changed
.venv/bin/python -m pipeline.build --refetch    # after editing a writeup in Drive
.venv/bin/python -m pipeline.evaluate --per-query
.venv/bin/python -m pipeline.search             # interactive query prompt
.venv/bin/uvicorn service.app:app --port 8000   # API at http://localhost:8000/docs
```

Docker (after a build, so `data/index/` exists):

```bash
docker build -t buffy-search .
docker run -p 8000:8000 buffy-search      # ~680 MB image, ~600 MB RAM, works offline
```

### API

| endpoint | |
|---|---|
| `GET /search?q=…&k=10&method=hybrid` | ranked writeups with matching section and snippet (`method`: hybrid, dense, bm25) |
| `GET /similar/{id}` | nearest writeups by embedding |
| `GET /clusters` | technique clusters and their writeups |
| `GET /concepts?q=…` | experimental: query → clusters |
| `GET /health`, `GET /metrics` | status, Prometheus metrics |

### Notebooks

Locally (CPU; notebook 02 then only compares the three small models):

```bash
.venv/bin/pip install torch --index-url https://download.pytorch.org/whl/cpu   # avoids the multi-GB CUDA build
.venv/bin/pip install -r requirements.txt
.venv/bin/jupyter lab notebooks/
```

On Colab (GPU, all 7 models): copy the repo folder to *My Drive/ctf-knowledge*, open a notebook with
Colab, pick a T4 GPU runtime and run all. Outputs go to `data/out/` on Drive, so each notebook picks
up the previous one's results.

## Deployment

Runs as one container in my homelab (Proxmox LXC), behind the site's nginx at `/api/search`.
A daily job rebuilds the index, and only redeploys if something changed and the eval score holds.
That job lives in a private repo: this repo's CI only uses GitHub-hosted runners, so nothing
here can reach the homelab.
