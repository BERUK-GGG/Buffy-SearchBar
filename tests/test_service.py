import os

import pytest
from fastapi.testclient import TestClient

from fixture_index import FakeEmbedder, write


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    os.environ["INDEX_DIR"] = str(write(tmp_path_factory.mktemp("index")))
    os.environ["PRELOAD"] = "0"
    import service.app as app_mod          # imported after INDEX_DIR is set; never reloaded
    app_mod.load(embedder=FakeEmbedder())
    with TestClient(app_mod.app) as c:
        yield c


def test_health(client):
    r = client.get("/health").json()
    assert r["status"] == "ok" and r["writeups"] == 4
    assert "index_hash" in r and r["code_sha"]


def test_search(client):
    r = client.get("/search", params={"q": "  xxe   xml entity ", "k": 2})
    assert r.status_code == 200
    body = r.json()
    assert body["query"] == "xxe xml entity"
    assert body["results"][0]["id"] == "mustacchio" and len(body["results"]) == 2
    assert {"index_id", "title", "platform", "section", "snippet", "score"} <= body["results"][0].keys()


@pytest.mark.parametrize("params,status", [
    ({"q": "   "}, 400),
    ({"q": "x", "k": 99}, 422),
    ({"q": "x", "method": "sparql"}, 422),
    ({"q": "a" * 2000}, 422),
])
def test_search_rejects_bad_input(client, params, status):
    assert client.get("/search", params=params).status_code == status


def test_long_query_is_truncated(client):
    assert len(client.get("/search", params={"q": "docker " * 100}).json()["query"]) <= 200


def test_similar_and_clusters(client):
    assert client.get("/similar/include").json()["similar"][0]["id"] == "mustacchio"
    assert client.get("/similar/nope").status_code == 404
    assert len(client.get("/clusters").json()["clusters"]) == 3


def test_metrics_count_requests(client):
    client.get("/search", params={"q": "docker"})
    client.get("/search", params={"q": "docker"})          # second one is a query-cache hit
    m = client.get("/metrics").text
    assert 'buffy_requests_total{endpoint="search",status="200"}' in m
    assert "buffy_query_cache_hits_total" in m and "buffy_index_writeups 4.0" in m
