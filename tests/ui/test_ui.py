"""Inspector routing and guards, with a fake connection: no network, no services."""

from lacuna.ui import queries, server


class FakeResult:
    def __init__(self, rows):
        self.rows = rows

    def fetchall(self):
        return self.rows

    def fetchone(self):
        return self.rows[0] if self.rows else None


class FakeConn:
    def __init__(self, responders=None):
        self.responders = responders or []
        self.sql = []

    def execute(self, sql, params=None):
        self.sql.append(sql)
        for match, rows in self.responders:
            if match in sql:
                return FakeResult(rows)
        return FakeResult([{"n": 0}])


def test_unknown_route_and_empty_search():
    assert server.route("/api/nope", {}, FakeConn(), None)[0] == 404
    assert server.route("/api/search", {"q": "  "}, FakeConn(), None)[0] == 400


def test_unknown_topic_and_paper_are_404():
    conn = FakeConn([("FROM topics WHERE", []), ("FROM papers WHERE", [])])
    assert server.route("/api/topic", {"id": "t_x"}, conn, None)[0] == 404
    assert server.route("/api/paper", {"id": "W1"}, conn, None)[0] == 404


def test_search_clamps_k_and_never_records_served(monkeypatch):
    seen = {}

    def fake_search(conn, query, *, topic_id=None, k=8, record_served=True, **kw):
        seen.update(k=k, record_served=record_served, topic_id=topic_id)
        return [{"chunk_id": "W1:abs", "paper_id": "W1", "title": "T", "kind": "abstract", "page": None,
                 "text": "x", "score": 0.5}]  # fmt: skip

    monkeypatch.setattr(queries, "search_chunks", fake_search)
    status, rows = server.route("/api/search", {"q": "vit", "k": "999", "topic": "t_1"}, FakeConn(), None)
    assert status == 200 and rows[0]["rank"] == 1 and rows[0]["score"] == 0.5
    assert seen == {"k": queries.MAX_K, "record_served": False, "topic_id": "t_1"}


def test_topic_works_without_neo4j():
    conn = FakeConn([
        ("FROM topics WHERE", [{"topic_id": "t_1", "question": "q", "config": {}, "created_at": None}]),
        ("FROM topic_papers tp JOIN papers", [
            {"paper_id": "W1", "role": "seed", "rank": 1, "approved": True, "abs_chunks": 1,
             "full_chunks": 3},
            {"paper_id": "W2", "role": "snowball_ref", "rank": 2, "approved": False, "abs_chunks": 1,
             "full_chunks": 0},
        ]),
    ])  # fmt: skip
    status, t = server.route("/api/topic", {"id": "t_1"}, conn, None)
    assert status == 200
    assert t["funnel"] == {"papers": 2, "by_role": {"seed": 1, "snowball_ref": 1}, "with_abstract_chunk": 2,
                           "approved": 1, "with_fulltext": 1, "with_extraction": 0}  # fmt: skip
    assert "Neo4j unavailable" in t["graph_error"]


def test_eval_file_refuses_paths(tmp_path, monkeypatch):
    monkeypatch.setattr(queries, "RESULTS_DIR", tmp_path)
    (tmp_path / "e1_x.md").write_text("# E1", encoding="utf-8")
    assert queries.eval_file("e1_x.md") == "# E1"
    for bad in ("../CLAUDE.md", "..\\x.md", "e1_x.json", "/etc/passwd"):
        assert queries.eval_file(bad) is None
    assert [f["name"] for f in queries.eval_files()] == ["e1_x.md"]


def test_page_is_packaged():
    assert (server.STATIC / "index.html").read_text(encoding="utf-8").startswith("<!DOCTYPE html>")
