"""Offline Agentic Editor contract and response exchange, no provider calls.

Run from repository root with PEAKCUT_AGENTIC_EDITOR=1 and python -m
tools.agentic_editor. All inputs are existing local source-bound artifacts.
"""
import argparse
import json
from pathlib import Path

from studio import agentic_editor as editor


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Never overwrite the source graph, original response or another artifact.
    with path.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, ensure_ascii=False, indent=2)
        stream.write("\n")


def graph(path):
    data = read(path)
    return data["graph"] if isinstance(data, dict) and "graph" in data else data


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    prepare = sub.add_parser("prepare")
    prepare.add_argument("--graph", required=True)
    prepare.add_argument("--variants", required=True)
    prepare.add_argument("--exclude")
    prepare.add_argument("--output", required=True)
    select = sub.add_parser("select")
    select.add_argument("--graph", required=True)
    select.add_argument("--packet", required=True)
    select.add_argument("--answer", required=True)
    select.add_argument("--exclude")
    select.add_argument("--count", type=int, default=3)
    select.add_argument("--output", required=True)
    review = sub.add_parser("review")
    review.add_argument("--video", required=True)
    review.add_argument("--duration", required=True, type=float)
    review.add_argument("--review", required=True)
    review.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    if not editor.enabled():
        parser.error("Set PEAKCUT_AGENTIC_EDITOR=1 explicitly")
    exclusions = read(args.exclude) if getattr(args, "exclude", None) else []
    if args.command == "prepare":
        variants = read(args.variants)
        if isinstance(variants, dict):
            variants = variants["variants"]
        result = editor.build_packet(graph(args.graph), variants, excluded_intervals=exclusions)
    elif args.command == "select":
        result = editor.select(graph(args.graph), read(args.packet), read(args.answer),
                               count=args.count, excluded_intervals=exclusions)
    else:
        result = editor.validate_output_review(args.video, args.duration, read(args.review))
    write(args.output, result)
    print(result["status"])
    return 2 if result["status"] == "BLOCKED" else 0


if __name__ == "__main__":
    raise SystemExit(main())
