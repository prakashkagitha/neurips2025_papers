#!/usr/bin/env python3
"""Convenience wrapper to regenerate all NeurIPS 2025 metadata CSVs."""

from __future__ import annotations

import argparse
import csv
import subprocess
import sys
from pathlib import Path
from typing import Dict, List


HERE = Path(__file__).resolve().parent


def run_command(cmd: List[str]) -> None:
    print(f"[run] {' '.join(cmd)}")
    subprocess.run(cmd, check=True)


def ensure_directory(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def merge_outputs(out_dir: Path) -> None:
    accepted_path = out_dir / "neurips2025_accepted.csv"
    arxiv_path = out_dir / "neurips2025_arxiv_matches.csv"
    ss_path = out_dir / "neurips2025_semanticscholar_matches.csv"
    combined_path = out_dir / "neurips2025_papers.csv"

    required = [accepted_path, arxiv_path, ss_path]
    missing = [str(p) for p in required if not p.exists()]
    if missing:
        raise FileNotFoundError(
            "Cannot build neurips2025_papers.csv; missing files:\n" + "\n".join(missing)
        )

    fields = [
        "note_id",
        "title",
        "decision",
        "keywords",
        "authors",
        "author_ids",
        "affiliations",
        "avg_rating",
        "tldr",
        "abstract",
        "openreview_url",
        "arxiv_abs_url",
        "arxiv_published",
        "semanticscholar_citation_count",
        "semanticscholar_url",
        "semanticscholar_tldr",
    ]

    rows: List[Dict[str, str]] = []
    index: Dict[str, Dict[str, str]] = {}

    with accepted_path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for record in reader:
            entry = {field: "" for field in fields}
            entry.update(
                {
                    "note_id": record.get("note_id", ""),
                    "title": record.get("title", ""),
                    "decision": record.get("decision", ""),
                    "keywords": record.get("keywords", ""),
                    "authors": record.get("authors", ""),
                    "author_ids": record.get("author_ids", ""),
                    "affiliations": record.get("affiliations", ""),
                    "avg_rating": record.get("avg_rating", ""),
                    "tldr": record.get("tldr", ""),
                    "abstract": record.get("abstract", ""),
                    "openreview_url": record.get("openreview_url", ""),
                }
            )
            rows.append(entry)
            note_id = entry["note_id"]
            if note_id:
                index[note_id] = entry

    with arxiv_path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for record in reader:
            note_id = record.get("note_id", "")
            if not note_id:
                continue
            entry = index.get(note_id)
            if not entry:
                entry = {field: "" for field in fields}
                entry.update(
                    {
                        "note_id": note_id,
                        "title": record.get("title", ""),
                        "decision": record.get("decision", ""),
                        "authors": record.get("authors", ""),
                        "affiliations": record.get("affiliations", ""),
                        "avg_rating": record.get("avg_rating", ""),
                        "openreview_url": record.get("openreview_url", ""),
                    }
                )
                rows.append(entry)
                index[note_id] = entry
            entry["arxiv_abs_url"] = record.get("arxiv_abs_url", "")
            entry["arxiv_published"] = record.get("arxiv_published", "")

    with ss_path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for record in reader:
            note_id = record.get("note_id", "")
            if not note_id:
                continue
            entry = index.get(note_id)
            if not entry:
                entry = {field: "" for field in fields}
                entry.update(
                    {
                        "note_id": note_id,
                        "title": record.get("title", ""),
                        "decision": record.get("decision", ""),
                        "authors": record.get("authors", ""),
                        "affiliations": record.get("affiliations", ""),
                        "avg_rating": record.get("avg_rating", ""),
                    }
                )
                rows.append(entry)
                index[note_id] = entry
            entry["semanticscholar_citation_count"] = record.get(
                "semanticscholar_citation_count", ""
            )
            entry["semanticscholar_url"] = record.get("semanticscholar_url", "")
            entry["semanticscholar_tldr"] = record.get("semanticscholar_tldr", "")

    with combined_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for entry in rows:
            writer.writerow({field: entry.get(field, "") for field in fields})
    print(f"[done] Wrote {len(rows)} rows to {combined_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fetch NeurIPS 2025 metadata and generate CSV outputs."
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=HERE / "outputs",
        help="Directory to store outputs.",
    )
    parser.add_argument(
        "--arxiv-sleep",
        type=float,
        default=3.0,
        help="Seconds to sleep between arXiv requests (>=3 recommended).",
    )
    parser.add_argument(
        "--semanticscholar-sleep",
        type=float,
        default=3.0,
        help="Seconds to sleep between Semantic Scholar requests (>=3 recommended).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        help="Optional limit for debugging (applies to all pipeline stages).",
    )
    parser.add_argument(
        "--openreview-username",
        help="OpenReview username (falls back to OPENREVIEW_USERNAME env var).",
    )
    parser.add_argument(
        "--openreview-password",
        help="OpenReview password (falls back to OPENREVIEW_PASSWORD env var).",
    )
    parser.add_argument(
        "--openreview-token",
        help="OpenReview token for API2 (falls back to OPENREVIEW_TOKEN env var).",
    )
    parser.add_argument(
        "--skip-export",
        action="store_true",
        help="Skip the OpenReview export step (re-use existing accepted CSV/JSON).",
    )
    parser.add_argument(
        "--skip-arxiv",
        action="store_true",
        help="Skip the arXiv enrichment step (re-use existing arXiv CSV/JSON).",
    )
    parser.add_argument(
        "--skip-semanticscholar",
        action="store_true",
        help="Skip the Semantic Scholar enrichment step.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = args.out_dir
    ensure_directory(out_dir)

    accepted_csv = out_dir / "neurips2025_accepted.csv"
    accepted_jsonl = out_dir / "neurips2025_accepted.jsonl"
    arxiv_csv = out_dir / "neurips2025_arxiv_matches.csv"
    arxiv_jsonl = out_dir / "neurips2025_arxiv_matches.jsonl"
    ss_csv = out_dir / "neurips2025_semanticscholar_matches.csv"
    ss_jsonl = out_dir / "neurips2025_semanticscholar_matches.jsonl"

    env_override = []
    if args.openreview_username:
        env_override.extend(["--username", args.openreview_username])
    if args.openreview_password:
        env_override.extend(["--password", args.openreview_password])
    if args.openreview_token:
        env_override.extend(["--token", args.openreview_token])
    if args.limit:
        env_limit = ["--limit", str(args.limit)]
    else:
        env_limit = []

    if not args.skip_export:
        cmd = [
            sys.executable,
            str(HERE / "neurips2025_export.py"),
            "--out_csv",
            str(accepted_csv),
            "--out_jsonl",
            str(accepted_jsonl),
            "--analysis_json",
            str(out_dir / "neurips2025_accepted_analysis.json"),
            "--analysis_txt",
            str(out_dir / "neurips2025_accepted_summary.txt"),
        ] + env_override + env_limit
        run_command(cmd)

    if not args.skip_arxiv:
        cmd = [
            sys.executable,
            str(HERE / "neurips2025_arxiv_match_all.py"),
            "--input_jsonl",
            str(accepted_jsonl),
            "--out_csv",
            str(arxiv_csv),
            "--out_jsonl",
            str(arxiv_jsonl),
            "--sleep",
            str(args.arxiv_sleep),
        ]
        if args.limit:
            cmd.extend(["--limit", str(args.limit)])
        run_command(cmd)

    if not args.skip_semanticscholar:
        cmd = [
            sys.executable,
            str(HERE / "neurips2025_semanticscholar_match_all.py"),
            "--input_json",
            str(arxiv_jsonl),
            "--out_csv",
            str(ss_csv),
            "--out_jsonl",
            str(ss_jsonl),
            "--sleep",
            str(args.semanticscholar_sleep),
        ]
        if args.limit:
            cmd.extend(["--limit", str(args.limit)])
        run_command(cmd)

    merge_outputs(out_dir)


if __name__ == "__main__":
    main()
