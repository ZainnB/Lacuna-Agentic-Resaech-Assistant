"""Read-only queries behind the inspector. Nothing here calls a paper API or an LLM, and chunk reads
never mark chunks as served, so browsing cannot change what an MCP host is allowed to cite.

Every function takes a Postgres connection; graph reads take a repo that may be None (Neo4j down),
in which case they return empty results with a `graph_error` note instead of failing.
"""

from __future__ import annotations

from pathlib import Path

from lacuna.papers.chunks import search_chunks

RESULTS_DIR = Path(__file__).resolve().parents[3] / "evals" / "results"
MAX_K = 50
TABLES = ("papers", "paper_references", "topics", "topic_papers", "paper_chunks", "served_chunks",
          "api_cache", "llm_cache", "eval_results", "usage_log")  # fmt: skip


def _rows(conn, sql: str, params: tuple = ()) -> list[dict]:
    return [dict(r) for r in conn.execute(sql, params).fetchall()]


def _graph(fn, default):
    try:
        return fn(), None
    except Exception as e:  # noqa: BLE001 - the inspector shows what it can
        return default, f"{type(e).__name__}: {e}"[:200]


def overview(conn, repo) -> dict:
    counts = {}
    for t in TABLES:
        try:
            counts[t] = conn.execute(f"SELECT count(*) AS n FROM {t}").fetchone()["n"]
        except Exception:  # noqa: BLE001 - table not created yet (the connection is autocommit)
            counts[t] = None
    chunks = _rows(
        conn, "SELECT kind, count(*) AS n, count(DISTINCT paper_id) AS papers FROM paper_chunks GROUP BY kind"
    )
    api = _rows(
        conn,
        "SELECT day, source, calls, cost_usd::float AS cost_usd FROM api_usage ORDER BY day DESC LIMIT 14",
    )
    llm = _rows(
        conn,
        "SELECT day, provider, model, calls, errors, rate_limited, schema_failures FROM provider_usage "
        "ORDER BY day DESC, provider LIMIT 20",
    )
    graph, err = _graph(lambda: repo.stats(), {"nodes": {}, "relationships": {}})
    return {
        "rows": counts,
        "chunks": chunks,
        "api_usage": api,
        "llm_usage": llm,
        "graph": graph,
        "graph_error": err,
    }


def topics(conn) -> list[dict]:
    return _rows(
        conn,
        "SELECT t.topic_id, t.question, t.config, t.created_at, count(tp.paper_id) AS n_papers, "
        "count(tp.paper_id) FILTER (WHERE tp.approved) AS n_approved "
        "FROM topics t LEFT JOIN topic_papers tp USING (topic_id) "
        "GROUP BY t.topic_id ORDER BY t.created_at DESC",
    )


def topic(conn, repo, topic_id: str) -> dict | None:
    head = _rows(
        conn, "SELECT topic_id, question, config, created_at FROM topics WHERE topic_id = %s", (topic_id,)
    )
    if not head:
        return None
    papers = _rows(
        conn,
        "SELECT tp.rank, tp.role, tp.score, tp.reason, tp.approved, p.paper_id, p.title, p.year, "
        "p.citation_count, p.arxiv_id, p.venue, "
        "(SELECT count(*) FROM paper_chunks c "
        " WHERE c.paper_id = p.paper_id AND c.kind = 'abstract') AS abs_chunks, "
        "(SELECT count(*) FROM paper_chunks c "
        " WHERE c.paper_id = p.paper_id AND c.kind = 'fulltext') AS full_chunks, "
        "(SELECT count(*) FROM paper_references r WHERE r.paper_id = p.paper_id AND r.ref_id IN "
        "   (SELECT paper_id FROM topic_papers WHERE topic_id = %s)) AS cites_in_set "
        "FROM topic_papers tp JOIN papers p USING (paper_id) "
        "WHERE tp.topic_id = %s ORDER BY tp.rank NULLS LAST",
        (topic_id, topic_id),
    )
    edges, err = _graph(lambda: _entity_edges(repo, topic_id), [])
    extracted: dict[str, int] = {}
    for e in edges:
        extracted[e["paper_id"]] = extracted.get(e["paper_id"], 0) + 1
    for p in papers:
        p["entities"] = extracted.get(p["paper_id"], 0)
    roles: dict[str, int] = {}
    for p in papers:
        roles[p["role"]] = roles.get(p["role"], 0) + 1
    funnel = {
        "papers": len(papers),
        "by_role": roles,
        "with_abstract_chunk": sum(1 for p in papers if p["abs_chunks"]),
        "approved": sum(1 for p in papers if p["approved"]),
        "with_fulltext": sum(1 for p in papers if p["full_chunks"]),
        "with_extraction": sum(1 for p in papers if p["entities"]),
    }
    return {**head[0], "papers": papers, "funnel": funnel, "graph_error": err}


def _entity_edges(repo, topic_id: str) -> list[dict]:
    from lacuna.graph.entities import topic_entity_edges

    if repo is None:
        raise RuntimeError("Neo4j unavailable")
    return topic_entity_edges(repo, topic_id)


def paper(conn, repo, paper_id: str) -> dict | None:
    head = _rows(
        conn,
        "SELECT paper_id, title, year, venue, doi, arxiv_id, citation_count, abstract, ingest_status "
        "FROM papers WHERE paper_id = %s",
        (paper_id,),
    )
    if not head:
        return None
    chunks = _rows(
        conn,
        "SELECT chunk_id, kind, ord, page, section, text FROM paper_chunks WHERE paper_id = %s ORDER BY ord",
        (paper_id,),
    )
    in_topics = _rows(
        conn,
        "SELECT topic_id, rank, role, score, reason, approved FROM topic_papers WHERE paper_id = %s",
        (paper_id,),
    )
    n_refs = conn.execute(
        "SELECT count(*) AS n FROM paper_references WHERE paper_id = %s", (paper_id,)
    ).fetchone()

    def ents():
        from lacuna.graph.entities import paper_entities

        if repo is None:
            raise RuntimeError("Neo4j unavailable")
        return paper_entities(repo, paper_id)

    extraction, err = _graph(ents, None)
    return {**head[0], "chunks": chunks, "topics": in_topics, "n_references": n_refs["n"],
            "extraction": extraction, "graph_error": err}  # fmt: skip


def search(conn, topic_id: str | None, query: str, k: int = 10) -> list[dict]:
    """The same cosine search `ask` uses, with rank and score shown. Not recorded as served."""
    k = max(1, min(int(k), MAX_K))
    rows = search_chunks(conn, query, topic_id=topic_id or None, k=k, record_served=False)
    keys = ("chunk_id", "paper_id", "title", "kind", "page", "text")
    return [
        {"rank": i + 1, **{key: r[key] for key in keys}, "score": float(r["score"])}
        for i, r in enumerate(rows)
    ]


def graph(conn, repo, topic_id: str) -> dict:
    """Papers and in-set CITES from Postgres; extracted entities from Neo4j when it is up."""
    t = topic(conn, repo, topic_id)
    if t is None:
        return {"nodes": [], "edges": [], "graph_error": "unknown topic"}
    ids = {p["paper_id"] for p in t["papers"]}
    nodes = [{"id": p["paper_id"], "kind": "Paper", "label": p["title"], "rank": p["rank"], "role": p["role"],
              "year": p["year"]} for p in t["papers"]]  # fmt: skip
    cites = _rows(
        conn,
        "SELECT paper_id, ref_id FROM paper_references WHERE paper_id = ANY(%s) AND ref_id = ANY(%s)",
        (list(ids), list(ids)),
    )
    edges = [{"source": c["paper_id"], "target": c["ref_id"], "rel": "CITES"} for c in cites]
    ent_edges, err = _graph(lambda: _entity_edges(repo, topic_id), [])
    seen = set()
    for e in ent_edges:
        if e["entity_id"] not in seen:
            seen.add(e["entity_id"])
            nodes.append({"id": e["entity_id"], "kind": e["label"], "label": e["name"]})
        edges.append({"source": e["paper_id"], "target": e["entity_id"], "rel": e["rel"]})
    return {"nodes": nodes, "edges": edges, "graph_error": err}


def eval_files() -> list[dict]:
    if not RESULTS_DIR.exists():
        return []
    return [{"name": p.name, "size": p.stat().st_size} for p in sorted(RESULTS_DIR.glob("*.md"))]


def eval_file(name: str) -> str | None:
    """Only a plain *.md filename inside evals/results/; anything else is refused."""
    if "/" in name or "\\" in name or not name.endswith(".md"):
        return None
    path = RESULTS_DIR / name
    return path.read_text(encoding="utf-8") if path.is_file() else None
