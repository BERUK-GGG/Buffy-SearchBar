"""Build the RDF knowledge graph (notebook 04) -> data/index/graph.ttl."""
import re

from rdflib import RDF, RDFS, XSD, BNode, Graph, Literal, Namespace
from rdflib.namespace import DCTERMS, SKOS

from . import config

CTF = Namespace("https://berukgebru.com/ctf/ontology#")
R = Namespace("https://berukgebru.com/ctf/id/")


def _slug(s):
    return re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-")


def build_graph(docs, chunks, labels, clusters, neighbors, log=print):
    g = Graph()
    g.parse(config.ONTOLOGY)
    for p, ns in [("ctf", CTF), ("r", R), ("skos", SKOS), ("dcterms", DCTERMS)]:
        g.bind(p, ns)

    for d in docs:
        w = R[f"writeup/{d['id']}"]
        plat = R[f"platform/{_slug(d['platform'] or 'unknown')}"]
        g.add((w, RDF.type, CTF.Writeup))
        g.add((w, RDFS.label, Literal(d["title"])))
        g.add((w, CTF.onPlatform, plat))
        g.add((w, CTF.driveFolderId, Literal(d["driveFolderId"])))
        g.add((w, CTF.wordCount, Literal(d["words"], datatype=XSD.integer)))
        g.add((plat, RDF.type, CTF.Platform))
        g.add((plat, RDFS.label, Literal(d["platform"] or "unknown")))
        if d.get("group"):
            g.add((w, CTF.series, Literal(d["group"])))

    for c in clusters:
        k = R[f"cluster/{c['id']}"]
        g.add((k, RDF.type, CTF.TechniqueCluster))
        g.add((k, SKOS.prefLabel, Literal(c["label"])))
        for t in c["terms"]:
            g.add((k, SKOS.altLabel, Literal(t)))
        g.add((k, CTF.isGeneric, Literal(c["generic"])))
        for m in c["docs"]:
            w = R[f"writeup/{m['doc_id']}"]
            node = BNode()
            g.add((w, CTF.hasTopic, node))
            g.add((node, RDF.type, CTF.TopicShare))
            g.add((node, CTF.cluster, k))
            g.add((node, CTF.weight, Literal(m["share"], datatype=XSD.decimal)))
            if m["share"] >= config.COVER_MIN:
                g.add((w, CTF.coversCluster, k))

    for c, lab in zip(chunks, labels):
        doc_id, n = c["chunk_id"].split("#")
        s = R[f"section/{doc_id}/{n}"]
        g.add((s, RDF.type, CTF.Section))
        g.add((s, RDFS.label, Literal(c["section"] or f"part {n}")))
        g.add((R[f"writeup/{doc_id}"], CTF.hasSection, s))
        if lab != -1:
            g.add((s, CTF.inCluster, R[f"cluster/{lab}"]))

    for d, ns in neighbors.items():
        for other, _ in ns:
            g.add((R[f"writeup/{d}"], CTF.similarTo, R[f"writeup/{other}"]))

    log(f"rdf: {len(g)} triples")
    return g
