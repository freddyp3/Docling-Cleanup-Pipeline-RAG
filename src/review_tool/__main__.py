"""CLI: python -m src.review_tool {serve,diff,export} [--data DIR]"""

from __future__ import annotations

import argparse
from pathlib import Path

from .cache import build_cache
from .export import export_docling, write_diff
from .grouping import DEFAULT_MAX_DISTANCE, DEFAULT_MAX_SHIFT
from .server import serve


def main() -> None:
    ap = argparse.ArgumentParser(prog="python -m src.review_tool", description="Side-by-side figure review tool")
    ap.add_argument("--data", type=Path, default=Path("benchmark_data"), help="folder with 00/01/02 stages")
    sub = ap.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("serve", help="start the review tool")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8765)
    s.add_argument("--max-distance", type=int, default=DEFAULT_MAX_DISTANCE, help="max dHash bit distance within a group")
    s.add_argument(
        "--max-shift",
        type=float,
        default=DEFAULT_MAX_SHIFT,
        help="max distance between group members' centres, as a fraction of the page width and height",
    )

    s.add_argument("--tables", action="store_true", help="show only the Data tables tab (table merging review)")

    sub.add_parser("cache", help="build the cache only")
    sub.add_parser("diff", help="write 03_manual_refined/DIFF.md")
    e = sub.add_parser("export", help="write full DoclingDocument JSONs to 03_manual_refined/docling/")
    e.add_argument("--all", action="store_true", help="also export docs with no decisions (copies of 02)")

    args = ap.parse_args()
    if args.cmd == "serve":
        serve(args.data, args.host, args.port, args.max_distance, args.max_shift, tables_only=args.tables)
    elif args.cmd == "cache":
        build_cache(args.data, args.data / ".review_cache")
    elif args.cmd == "diff":
        write_diff(args.data)
    elif args.cmd == "export":
        n = export_docling(args.data, include_unreviewed=args.all)
        print(f"[export] {n} documents")


if __name__ == "__main__":
    main()
