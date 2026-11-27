import pytest

from fixture_index import FakeEmbedder, write
from pipeline.search import Index, prose_snippet, rank_docs, rrf


@pytest.fixture(scope="module")
def ix(tmp_path_factory):
    return Index(write(tmp_path_factory.mktemp("index")), embedder=FakeEmbedder())


def test_rank_docs_max_pools_per_doc():
    ranked, best = rank_docs([0.1, 0.9, 0.5], ["a", "b", "a"])
    assert ranked == ["b", "a"] and best["a"] == (0.5, 2)


def test_rrf_rewards_agreement():
    assert rrf(["a", "b", "c"], ["b", "a", "c"])[:2] in (["a", "b"], ["b", "a"])
    assert rrf(["a", "b"], ["b", "c"])[0] == "b"


@pytest.mark.parametrize("q,expected", [
    ("xxe xml entity", "mustacchio"),
    ("docker escape", "matryoshka"),
    ("lfi php include", "include"),
])
def test_search_finds_the_right_writeup(ix, q, expected):
    assert ix.search(q, k=3)[0]["id"] == expected


def test_snippet_prefers_real_section_over_summary(ix):
    # Matryoshka's Summary mentions php/lfi/xxe, but the snippet should come from a real section
    r = next(r for r in ix.search("docker escape php lfi xxe", k=4) if r["id"] == "matryoshka")
    assert r["section"] == "Docker Socket Escape"


def test_concepts_and_similar(ix):
    assert ix.concepts("docker container escape")[0]["label"].startswith("docker")
    assert ix.similar("mustacchio")[0]["id"] == "election1"
    assert ix.similar("nope") == []


def test_prose_snippet_skips_tool_output():
    body = "root:x:0:0:root:/root:/bin/bash\n$ cat /etc/passwd\nThe passwd file confirms the LFI works and lists user accounts.\n"
    assert prose_snippet(body).startswith("The passwd file confirms")
    assert prose_snippet("only $code {here}") == "only $code {here}"     # falls back to raw text
