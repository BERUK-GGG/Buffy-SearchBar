"""UMAP -> HDBSCAN -> c-TF-IDF labels (notebook 03), with the Colab-run fixes:
recap sections excluded, generic threshold 0.5."""
import numpy as np
from sklearn.cluster import HDBSCAN
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, CountVectorizer

from . import config

DOMAIN_STOP = {
    "flag", "flags", "user", "machine", "target", "file", "files", "using", "used", "use", "found", "find",
    "thm", "tryhackme", "write", "writeup", "step", "let", "got", "able", "page", "need", "looks", "like",
    "time", "way", "attempt", "first", "second", "result", "results", "output", "command", "run", "running",
}


def ctfidf_terms(texts, labels, ids, top=8):
    joined = [" ".join(t for t, l in zip(texts, labels) if l == k) for k in ids]
    cv = CountVectorizer(stop_words=list(ENGLISH_STOP_WORDS | DOMAIN_STOP), ngram_range=(1, 2), min_df=2,
                         token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z0-9_\-]{2,}\b")
    counts = cv.fit_transform(joined).toarray().astype(float)
    avg = counts.sum() / len(ids)
    W = (counts / counts.sum(1, keepdims=True)) * np.log(1 + avg / counts.sum(0))
    vocab = np.array(cv.get_feature_names_out())
    return {k: [str(t) for t in vocab[np.argsort(-W[i])[:top]]] for i, k in enumerate(ids)}


def cluster(chunks, X_search, X_cluster, docs, log=print):
    import umap

    use = np.array([not c["recap"] for c in chunks])
    U = umap.UMAP(n_components=5, n_neighbors=config.UMAP_NEIGHBORS, min_dist=0.0, metric="cosine",
                  random_state=config.SEED).fit_transform(X_cluster[use])
    sub = HDBSCAN(min_cluster_size=config.MIN_CLUSTER_SIZE).fit_predict(U)
    labels = np.full(len(chunks), -1)
    labels[use] = sub
    ids = sorted(set(sub) - {-1})

    texts = [c["section"] + " " + c["body"] for c in chunks]
    terms = ctfidf_terms(texts, labels, ids)

    doc_of = np.array([c["doc_id"] for c in chunks])
    n_docs = len(docs)
    clean_per_doc = {d["id"]: int(((doc_of == d["id"]) & use).sum()) or 1 for d in docs}
    clusters = []
    for k in ids:
        members = doc_of[labels == k]
        uniq, cnt = np.unique(members, return_counts=True)
        coverage = len(uniq) / n_docs
        clusters.append({
            "id": int(k),
            "label": ", ".join(terms[k][:3]),
            "terms": terms[k],
            "size": int((labels == k).sum()),
            "generic": bool(coverage > config.GENERIC_COVERAGE),
            "docs": sorted([{"doc_id": str(d), "share": round(int(n) / clean_per_doc[d], 3)} for d, n in zip(uniq, cnt)],
                           key=lambda x: -x["share"]),
        })
    generic = {c["id"] for c in clusters if c["generic"]}

    # writeup vector = mean of its non-generic, non-recap search vectors -> nearest neighbours
    ids_sorted = sorted(d["id"] for d in docs)
    def doc_vec(d):
        idx = np.where((doc_of == d) & use & ~np.isin(labels, list(generic)))[0]
        if len(idx) == 0:
            idx = np.where(doc_of == d)[0]
        v = X_search[idx].mean(0)
        return v / np.linalg.norm(v)
    D = np.stack([doc_vec(d) for d in ids_sorted])
    S = D @ D.T
    np.fill_diagonal(S, -1)
    neighbors = {d: [[ids_sorted[j], round(float(S[i, j]), 3)] for j in np.argsort(-S[i])[:config.NEIGHBORS_K]]
                 for i, d in enumerate(ids_sorted)}

    single = sum(len(c["docs"]) == 1 for c in clusters if not c["generic"])
    log(f"cluster: {len(clusters)} clusters ({len(generic)} generic, {single} single-writeup), "
        f"{int((sub == -1).sum())} noise of {int(use.sum())} clustered chunks")
    return labels, clusters, neighbors
