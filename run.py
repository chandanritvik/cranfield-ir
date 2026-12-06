#!/usr/bin/env python3
"""Command-line interface for the Cranfield IR experiments.

Examples::

    python run.py index
    python run.py boolean "boundary AND layer"
    python run.py rank "similarity laws aeroelastic models" --scheme A -k 10
    python run.py evaluate
    python run.py evaluate --scheme B
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

from ir.boolean import BooleanEngine, BooleanQueryError
from ir.data import DEFAULT_DATA_DIR, load_documents, load_qrels, load_queries
from ir.evaluate import evaluate_run, per_query_metrics
from ir.index import InvertedIndex
from ir.vsm import SCHEMES, VectorSpaceRanker

RESULTS_DIR = Path(__file__).resolve().parent / "results"


def build_index(data_dir: Path) -> InvertedIndex:
    return InvertedIndex(load_documents(data_dir / "docs.jsonl"))


def cmd_index(args: argparse.Namespace) -> None:
    index = build_index(args.data_dir)
    for name, value in index.stats().items():
        print(f"{name:>15}: {value}")


def cmd_boolean(args: argparse.Namespace) -> None:
    index = build_index(args.data_dir)
    engine = BooleanEngine(index)
    try:
        matches = engine.search(args.query)
    except BooleanQueryError as error:
        raise SystemExit(f"invalid query: {error}")
    print(f"{len(matches)} matching document(s)")
    for doc_id in matches[: args.limit]:
        print(f"  {doc_id}")


def cmd_rank(args: argparse.Namespace) -> None:
    index = build_index(args.data_dir)
    ranker = VectorSpaceRanker(index, scheme=args.scheme)
    results = ranker.search(args.query, top_k=args.k)
    print(f"{len(results)} result(s) for scheme {args.scheme}")
    for rank, (doc_id, score) in enumerate(results, start=1):
        print(f"{rank:>3}. {doc_id:<8} {score:.4f}")


def cmd_evaluate(args: argparse.Namespace) -> None:
    data_dir = args.data_dir
    index = build_index(data_dir)
    queries = load_queries(data_dir / "queries.jsonl")
    qrels = load_qrels(data_dir / "qrels.tsv")
    print(f"indexed {index.num_docs} documents, {index.stats()['terms']} terms; "
          f"{len(queries)} queries, {len(qrels)} judged")

    schemes = [args.scheme] if args.scheme else list(SCHEMES)
    RESULTS_DIR.mkdir(exist_ok=True)
    summary_rows = []

    for scheme in schemes:
        ranker = VectorSpaceRanker(index, scheme=scheme)
        run = ranker.search_all(queries, top_k=args.depth)
        means = evaluate_run(run, qrels)
        if not means:
            raise SystemExit("no judged queries with relevant documents")

        per_query = per_query_metrics(run, qrels)
        metrics_path = RESULTS_DIR / f"metrics_{scheme}.csv"
        with open(metrics_path, "w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(["query_id", "AP", "P@10", "nDCG@10", "nDCG@20"])
            for query_id, row in per_query.items():
                writer.writerow([query_id, f"{row['ap']:.6f}",
                                 f"{row['p@10']:.6f}", f"{row['ndcg@10']:.6f}",
                                 f"{row['ndcg@20']:.6f}"])

        rankings_path = RESULTS_DIR / f"rankings_{scheme}.tsv"
        with open(rankings_path, "w", encoding="utf-8") as handle:
            for query_id, doc_ids in run.items():
                for rank, doc_id in enumerate(doc_ids, start=1):
                    handle.write(f"{query_id}\t{rank}\t{doc_id}\n")

        summary_rows.append((scheme, means))
        print(f"\nScheme {scheme}")
        print(f"  MAP      {means['ap']:.4f}")
        print(f"  P@10     {means['p@10']:.4f}")
        print(f"  nDCG@10  {means['ndcg@10']:.4f}")
        print(f"  nDCG@20  {means['ndcg@20']:.4f}")

    with open(RESULTS_DIR / "summary.md", "w", encoding="utf-8") as handle:
        handle.write("# Cranfield retrieval results\n\n")
        handle.write(f"Run depth: {args.depth}. Judged queries: {int(means['queries'])}.\n\n")
        handle.write("| Scheme | MAP | P@10 | nDCG@10 | nDCG@20 |\n")
        handle.write("| --- | --- | --- | --- | --- |\n")
        for scheme, means in summary_rows:
            handle.write(
                f"| {scheme} | {means['ap']:.4f} | {means['p@10']:.4f} | "
                f"{means['ndcg@10']:.4f} | {means['ndcg@20']:.4f} |\n"
            )
    print(f"\nwrote {RESULTS_DIR}/summary.md and per-scheme metrics/rankings")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    subparsers = parser.add_subparsers(dest="command", required=True)

    index_parser = subparsers.add_parser("index", help="build the inverted index and print statistics")
    index_parser.set_defaults(func=cmd_index)

    boolean_parser = subparsers.add_parser("boolean", help="run a Boolean query")
    boolean_parser.add_argument("query")
    boolean_parser.add_argument("--limit", type=int, default=20)
    boolean_parser.set_defaults(func=cmd_boolean)

    rank_parser = subparsers.add_parser("rank", help="rank documents for a query")
    rank_parser.add_argument("query")
    rank_parser.add_argument("--scheme", choices=SCHEMES, default="A")
    rank_parser.add_argument("-k", type=int, default=10)
    rank_parser.set_defaults(func=cmd_rank)

    evaluate_parser = subparsers.add_parser("evaluate", help="evaluate all schemes on the judged queries")
    evaluate_parser.add_argument("--scheme", choices=SCHEMES, help="evaluate only this scheme")
    evaluate_parser.add_argument("--depth", type=int, default=1000, help="documents kept per query")
    evaluate_parser.set_defaults(func=cmd_evaluate)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
