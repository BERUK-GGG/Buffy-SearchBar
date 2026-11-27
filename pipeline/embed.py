"""CPU embeddings with onnxruntime + tokenizers (no torch), plus a content-addressed cache.

The same Embedder class is what the search service will use for queries, so corpus and
query vectors always come from the identical int8 model.
"""
import hashlib
import json
import os

import numpy as np

from . import config


class Embedder:
    def __init__(self, model=config.MODEL, threads=None):
        import onnxruntime as ort
        from huggingface_hub import hf_hub_download
        from tokenizers import Tokenizer

        self.cfg = model
        onnx_path = hf_hub_download(model["hf_id"], model["onnx_file"])
        self.tok = Tokenizer.from_file(hf_hub_download(model["hf_id"], "tokenizer.json"))
        self.tok.enable_truncation(max_length=model["max_tokens"])
        self.tok.enable_padding()
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads or int(os.environ.get("EMBED_THREADS", 0)) or os.cpu_count() or 1
        self.sess = ort.InferenceSession(onnx_path, opts, providers=["CPUExecutionProvider"])
        self.input_names = {i.name for i in self.sess.get_inputs()}

    def _encode_batch(self, texts):
        enc = self.tok.encode_batch(texts)
        feeds = {
            "input_ids": np.array([e.ids for e in enc], dtype=np.int64),
            "attention_mask": np.array([e.attention_mask for e in enc], dtype=np.int64),
        }
        if "token_type_ids" in self.input_names:
            feeds["token_type_ids"] = np.array([e.type_ids for e in enc], dtype=np.int64)
        hidden = self.sess.run(None, feeds)[0]                 # (batch, tokens, dim)
        if self.cfg["pooling"] == "cls":
            vec = hidden[:, 0]
        else:                                                   # mean pooling
            m = feeds["attention_mask"][..., None]
            vec = (hidden * m).sum(1) / m.sum(1)
        return vec / np.linalg.norm(vec, axis=1, keepdims=True)

    def encode(self, texts, batch_size=None):
        # smaller batches = lower peak RAM during builds (EMBED_BATCH=4 on a small runner)
        batch_size = batch_size or int(os.environ.get("EMBED_BATCH", 16))
        # sort by length so batches pad less (big speed-up on CPU), then restore order
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        out = np.zeros((len(texts), 0), dtype=np.float32)
        parts = [self._encode_batch([texts[i] for i in order[s:s + batch_size]])
                 for s in range(0, len(texts), batch_size)]
        if parts:
            out = np.concatenate(parts).astype(np.float32)
        result = np.empty_like(out)
        result[order] = out
        return result

    def query(self, q):
        return self.encode([self.cfg["query_prefix"] + q])[0]


class EmbeddingCache:
    """sha1(model + text) -> vector. Only new/changed chunks get embedded on a rebuild."""

    def __init__(self, model=config.MODEL):
        config.CACHE.mkdir(parents=True, exist_ok=True)
        self.model = model
        self.keys_path = config.CACHE / f"{model['name']}.keys.json"
        self.vecs_path = config.CACHE / f"{model['name']}.npy"
        if self.keys_path.exists():
            self.keys = json.loads(self.keys_path.read_text())
            self.vecs = np.load(self.vecs_path)
        else:
            self.keys, self.vecs = [], None
        self.pos = {k: i for i, k in enumerate(self.keys)}

    def _key(self, text):
        return hashlib.sha1((self.model["hf_id"] + self.model["onnx_file"] + "\x00" + text).encode()).hexdigest()

    def get(self, texts, embedder_factory, log=print):
        keys = [self._key(t) for t in texts]
        todo = sorted({k: t for k, t in zip(keys, texts) if k not in self.pos}.items())
        if todo:
            log(f"  embedding {len(todo)} new texts ({len(texts) - len(todo)} cached)...")
            new = embedder_factory().encode([t for _, t in todo])
            self.vecs = new if self.vecs is None else np.concatenate([self.vecs, new])
            for k, _ in todo:
                self.pos[k] = len(self.keys)
                self.keys.append(k)
            self.keys_path.write_text(json.dumps(self.keys))
            np.save(self.vecs_path, self.vecs)
        else:
            log(f"  all {len(texts)} texts cached")
        return self.vecs[[self.pos[k] for k in keys]]


def embed_chunks(chunks, log=print):
    """-> (search vectors, cluster vectors), both (n_chunks, dim) float32."""
    cache = EmbeddingCache()
    holder = {}

    def factory():
        if "e" not in holder:
            holder["e"] = Embedder()
        return holder["e"]

    p = config.MODEL["passage_prefix"]
    log("embed: search view (title + section + body)")
    X = cache.get([p + c["text"] for c in chunks], factory, log)
    log("embed: cluster view (section + body, no title)")
    C = cache.get([p + c["cluster_text"] for c in chunks], factory, log)
    return X, C
