"""Tiny, model-free index for tests and the CI docker build.

    python tests/fixture_index.py data/index              # 64-d, for unit tests
    python tests/fixture_index.py data/index --dim 1024   # matches the real model's output size,
                                                          # so the CI docker smoke test can search
"""
import hashlib
import json
import pathlib
import re

import numpy as np

DIM = 64


class FakeEmbedder:
    """Hashed bag-of-words: deterministic, no download, overlapping words -> similar vectors."""

    def __init__(self, dim=DIM):
        self.dim = dim

    def encode(self, texts, batch_size=16):
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, t in enumerate(texts):
            for w in re.findall(r"[a-z0-9]+", t.lower()):
                out[i, int(hashlib.md5(w.encode()).hexdigest(), 16) % self.dim] += 1
        out += 1e-6
        return out / np.linalg.norm(out, axis=1, keepdims=True)

    def query(self, q):
        return self.encode([q])[0]


DOCS = [
    ("mustacchio", "Mustacchio - TryHackMe Write-up", "TryHackMe", [
        ("XXE Exploitation", "xml external entity xxe read etc passwd ssh key", False),
        ("Privilege Escalation > SUID", "suid binary path hijack root", False),
        ("Summary", "xxe suid ssh key root everything", True)]),
    ("include", "Include - TryHackMe Write-up", "TryHackMe", [
        ("Local File Inclusion", "lfi php include path traversal log poisoning", False),
        ("SSRF Vulnerability", "ssrf internal api request php", False)]),
    ("matryoshka", "Matryoshka - TryHackMe Write-up", "TryHackMe", [
        ("Docker Socket Escape", "docker container escape socket host mount", False),
        ("Summary", "docker escape php lfi xxe", True)]),
    ("election1", "Election1 - OffSec Proving Grounds Write-up", "Offsec", [
        ("Sudo Capabilities", "sudo misconfiguration root shell", False)]),
]


def write(out, dim=DIM):
    out = pathlib.Path(out)
    out.mkdir(parents=True, exist_ok=True)
    docs, chunks = [], []
    cluster_of = {"XXE": 0, "Local": 1, "SSRF": 1, "Docker": 2}
    for did, title, plat, secs in DOCS:
        docs.append({"id": did, "index_id": did, "title": title, "platform": plat, "group": "",
                     "driveFolderId": "x", "sha256": "x", "words": 100})
        for n, (sec, body, recap) in enumerate(secs):
            cl = next((v for k, v in cluster_of.items() if sec.startswith(k)), -1)
            chunks.append({"chunk_id": f"{did}#{n}", "doc_id": did, "section": sec,
                           "text": f"{title}\n{sec}\n\n{body}", "body": body, "recap": recap, "cluster": cl})
    X = FakeEmbedder(dim).encode([c["text"] for c in chunks])
    clusters = [
        {"id": 0, "label": "xxe, xml, entity", "terms": ["xxe", "xml", "entity"], "size": 1, "generic": False,
         "docs": [{"doc_id": "mustacchio", "share": 0.5}]},
        {"id": 1, "label": "lfi, ssrf, php", "terms": ["lfi", "ssrf", "php"], "size": 2, "generic": False,
         "docs": [{"doc_id": "include", "share": 1.0}]},
        {"id": 2, "label": "docker, container, escape", "terms": ["docker", "container"], "size": 1,
         "generic": False, "docs": [{"doc_id": "matryoshka", "share": 1.0}]},
    ]
    (out / "chunks.json").write_text(json.dumps(chunks))
    (out / "docs.json").write_text(json.dumps(docs))
    (out / "clusters.json").write_text(json.dumps(clusters))
    np.save(out / "vectors.npy", X.astype(np.float16))
    (out / "doc_neighbors.json").write_text(json.dumps({
        "mustacchio": [["election1", 0.8]], "include": [["mustacchio", 0.7]],
        "matryoshka": [["include", 0.6]], "election1": [["mustacchio", 0.8]]}))
    (out / "manifest.json").write_text(json.dumps({"built_at": "2026-11-27T03:30:00+00:00",
                                                   "model": {"name": "fixture"}}))
    return out


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("out", nargs="?", default="data/index")
    ap.add_argument("--dim", type=int, default=DIM)
    a = ap.parse_args()
    print("fixture index ->", write(a.out, a.dim))
