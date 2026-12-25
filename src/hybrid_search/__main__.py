"""Run one step:  python -m hybrid_search <command>

fetch      download the lessons (pinned version)
convert    clean them into documents
index      chunk them and build the search index
search     search from the terminal:  python -m hybrid_search search "how do I join two tables"
ask        search, then let a language model answer from the results (needs OPENAI_API_KEY)
"""

import argparse


def main():
    parser = argparse.ArgumentParser(
        prog="hybrid_search", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    commands = parser.add_subparsers(dest="command", required=True)

    fetch = commands.add_parser("fetch", help="download the lessons")
    fetch.add_argument("--force", action="store_true", help="delete the download and start again")
    commands.add_parser("convert", help="clean lessons into documents")
    commands.add_parser("index", help="chunk and index the documents")
    search = commands.add_parser("search", help="search from the terminal")
    search.add_argument("query")
    search.add_argument("--top", type=int, default=5)
    search.add_argument("--mode", choices=["hybrid", "dense", "bm25"], default="hybrid")

    ask = commands.add_parser("ask", help="answer a question from the lessons (search + language model)")
    ask.add_argument("query")
    ask.add_argument("--top", type=int, default=4)
    ask.add_argument("--mode", choices=["hybrid", "dense", "bm25"], default="hybrid")

    args = parser.parse_args()

    # Each step is imported only when it runs, because some of them are slow to load.
    if args.command == "fetch":
        from .ingest.fetch import fetch as run

        run(force=args.force)
    elif args.command == "convert":
        from .ingest.convert import convert as run

        run()
    elif args.command == "index":
        from .retrieval.index import build_index as run

        run()
    elif args.command == "search":
        from .retrieval.search import search_command as run

        run(args.query, args.top, args.mode)
    elif args.command == "ask":
        from .generate import ask_command as run

        run(args.query, args.top, args.mode)


if __name__ == "__main__":
    main()
