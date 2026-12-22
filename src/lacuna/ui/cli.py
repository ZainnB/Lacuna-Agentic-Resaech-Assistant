"""`lacuna ui`: the local read-only inspector."""

from __future__ import annotations

import logging


def cmd_ui(args) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    from lacuna.ui.server import serve

    serve(port=args.port)


def register(sub) -> None:
    p = sub.add_parser("ui", help="local read-only inspector: topics, ranks, retrieval, graph, evals")
    p.add_argument("--port", type=int, default=8765)
    p.set_defaults(fn=cmd_ui)
