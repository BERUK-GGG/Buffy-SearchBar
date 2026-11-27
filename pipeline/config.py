"""Single place for paths and tunables. Values come from the Phase-0 notebooks."""
import os
import pathlib
import re

ROOT = pathlib.Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"            # cached writeup markdown (fetch.py)
CACHE = ROOT / "data" / "cache"        # embedding cache, keyed by text hash (embed.py)
INDEX = ROOT / "data" / "index"        # build output: what the search service ships with
EVAL_FILE = ROOT / "eval" / "queries.yaml"
ONTOLOGY = ROOT / "ontology" / "ctf.ttl"

# --- source ------------------------------------------------------------------------
# With DRIVE_API_KEY set, writeups come straight from the Google Drive API. Without it, through the
# portfolio's public Drive proxy (no key needed, but every request goes through the site).
SITE = "https://berukgebru.com"
INDEX_URL = f"{SITE}/ctf/ctf-index.json"
INDEX_FILE = os.environ.get("BUFFY_INDEX_FILE")    # local ctf-index.json instead of INDEX_URL
DRIVE_API_KEY = os.environ.get("DRIVE_API_KEY")
DRIVE_API = "https://www.googleapis.com/drive/v3/files"

# --- embedding model (winner of notebook 02 on Colab: hybrid nDCG@10 0.839) ---------
MODEL = {
    "name": "mxbai-large-int8",
    "hf_id": "mixedbread-ai/mxbai-embed-large-v1",
    "onnx_file": "onnx/model_quantized.onnx",   # int8: ~3x faster on CPU, cos 0.99 vs fp32
    "pooling": "cls",                            # from the repo's 1_Pooling/config.json
    "max_tokens": 512,
    "query_prefix": "Represent this sentence for searching relevant passages: ",
    "passage_prefix": "",
}

# --- chunking (notebook 01, "heading" scheme) ---------------------------------------
MAX_CODE_LINES = 12
MIN_WORDS, MAX_WORDS, OVERLAP = 40, 300, 50

# Recap sections repeat every technique of a writeup in one place. They help search
# ("what did this room involve?") but form junk clusters ("key takeaways", "implement
# proper security"), so they are kept for search and excluded from clustering.
RECAP_SECTION = re.compile(
    r"\b(summary|conclusion|key takeaways?|takeaways|lessons? learned|attack chain|tools? used|"
    r"recommendations?|remediation|mitigations?|references|corrections|key vulnerabilities|"
    r"sammanfattning|verktyg)\b",
    re.IGNORECASE,
)

# --- clustering (notebook 03) -------------------------------------------------------
UMAP_NEIGHBORS = 15
MIN_CLUSTER_SIZE = 5
SEED = 42
# Generic = methodology present in most writeups (nmap, gobuster, challenge header).
# 0.35 wrongly flagged the PHP/SSRF cluster (14/38 writeups); 0.5 keeps real techniques.
GENERIC_COVERAGE = 0.5
COVER_MIN = 0.05            # writeup ctf:coversCluster if >= 5% of its (non-recap) chunks are in it
NEIGHBORS_K = 3

# --- search -------------------------------------------------------------------------
RRF_K = 60
