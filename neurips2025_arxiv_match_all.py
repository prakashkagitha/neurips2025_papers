#!/usr/bin/env python3
"""Match all NeurIPS 2025 accepted papers to arXiv with progress reporting."""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import neurips_arxiv_match as match_mod
import requests


def load_neurips_records(path: Path, limit: Optional[int]) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            records.append(json.loads(line))
            if limit and len(records) >= limit:
                break
    return records


def decide_match(
    title: str,
    first_author: str,
    arxiv_meta: Dict[str, Any],
) -> Tuple[bool, str]:
    if not arxiv_meta:
        return False, "none"
    normalized_title = match_mod.norm_title(title)
    arxiv_title = match_mod.norm_title(arxiv_meta.get("arxiv_title", ""))
    if normalized_title and normalized_title == arxiv_title:
        return True, "title"
    arxiv_authors = arxiv_meta.get("arxiv_authors", "") or ""
    arxiv_first = arxiv_authors.split(",")[0].strip()
    if match_mod.author_prefix_match(first_author, arxiv_first):
        return True, "author"
    return False, "none"


def write_jsonl(path: Path, records: Iterable[Dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Match NeurIPS 2025 accepted papers to arXiv (full dataset)."
    )
    parser.add_argument("--input_jsonl", default="neurips2025_accepted.jsonl")
    parser.add_argument("--out_csv", default="neurips2025_arxiv_matches.csv")
    parser.add_argument("--out_jsonl", default="neurips2025_arxiv_matches.jsonl")
    parser.add_argument(
        "--sleep",
        type=float,
        default=3.0,
        help="Seconds to sleep between arXiv requests (arXiv recommends ~3s).",
    )
    parser.add_argument("--limit", type=int, help="Debugging limit on number of rows processed.")
    parser.add_argument("--progress_every", type=int, default=10, help="Progress print frequency.")
    parser.add_argument("--max_retries", type=int, default=4)
    args = parser.parse_args()

    input_path = Path(args.input_jsonl)
    if not input_path.exists():
        raise FileNotFoundError(f"Could not find input file: {input_path}")

    records = load_neurips_records(input_path, args.limit)
    if not records:
        raise RuntimeError(f"No records loaded from {input_path}")

    fieldnames = [
        "note_id",
        "submission_number",
        "title",
        "decision",
        "primary_area",
        "authors",
        "affiliations",
        "avg_rating",
        "ratings_count",
        "avg_confidence",
        "confidence_count",
        "openreview_url",
        "pdf_url",
        "arxiv_matched",
        "arxiv_match_rule",
        "arxiv_id",
        "arxiv_versioned_id",
        "arxiv_abs_url",
        "arxiv_pdf_url",
        "arxiv_title",
        "arxiv_authors",
        "arxiv_author_affiliations",
        "arxiv_published",
        "arxiv_updated",
        "arxiv_primary_category",
        "arxiv_categories",
        "arxiv_doi",
        "arxiv_journal_ref",
        "arxiv_comment",
    ]

    csv_rows: List[Dict[str, Any]] = []
    jsonl_rows: List[Dict[str, Any]] = []

    total = len(records)
    match_counts = {"title": 0, "author": 0, "total": 0}
    start_time = time.time()

    request_count = 0

    for idx, rec in enumerate(records, 1):
        title = rec.get("title") or ""
        authors = rec.get("authors") or []
        first_author = authors[0] if authors else ""

        arxiv_meta: Dict[str, Any] = {}
        for attempt in range(1, args.max_retries + 1):
            try:
                entry = match_mod.arxiv_query_first_entry_by_title(title)
                request_count += 1
                if entry is not None:
                    arxiv_meta = match_mod.parse_arxiv_entry(entry)
                break
            except requests.HTTPError as exc:
                status = exc.response.status_code if exc.response is not None else None
                if status in {429, 503, 500} and attempt < args.max_retries:
                    sleep_for = args.sleep * attempt
                    time.sleep(sleep_for)
                    continue
                arxiv_meta = {}
                break
            except Exception:
                arxiv_meta = {}
                break

        matched, rule = decide_match(title, first_author, arxiv_meta)
        matched_meta = arxiv_meta if matched else {}

        if matched:
            match_counts["total"] += 1
            match_counts[rule] = match_counts.get(rule, 0) + 1

        affiliations = rec.get("affiliations") or []
        if isinstance(affiliations, dict):
            affiliations = list(affiliations.keys())

        review_ratings = rec.get("review_ratings") or []
        review_conf = rec.get("review_confidences") or []
        avg_rating_val = rec.get("avg_rating")
        avg_conf_val = rec.get("avg_confidence")

        csv_rows.append(
            {
                "note_id": rec.get("note_id", ""),
                "submission_number": rec.get("submission_number", ""),
                "title": title,
                "decision": rec.get("decision", ""),
                "primary_area": rec.get("primary_area", ""),
                "authors": "; ".join(authors),
                "affiliations": "; ".join(affiliations),
                "avg_rating": f"{avg_rating_val:.3f}" if avg_rating_val is not None else "",
                "ratings_count": len(review_ratings),
                "avg_confidence": f"{avg_conf_val:.3f}" if avg_conf_val is not None else "",
                "confidence_count": len(review_conf),
                "openreview_url": rec.get("openreview_url", ""),
                "pdf_url": rec.get("pdf_url", ""),
                "arxiv_matched": str(bool(matched)).lower(),
                "arxiv_match_rule": rule,
                "arxiv_id": matched_meta.get("arxiv_id", ""),
                "arxiv_versioned_id": matched_meta.get("arxiv_versioned_id", ""),
                "arxiv_abs_url": matched_meta.get("arxiv_abs_url", ""),
                "arxiv_pdf_url": matched_meta.get("arxiv_pdf_url", ""),
                "arxiv_title": matched_meta.get("arxiv_title", ""),
                "arxiv_authors": matched_meta.get("arxiv_authors", ""),
                "arxiv_author_affiliations": matched_meta.get("arxiv_author_affiliations", ""),
                "arxiv_published": matched_meta.get("arxiv_published", ""),
                "arxiv_updated": matched_meta.get("arxiv_updated", ""),
                "arxiv_primary_category": matched_meta.get("arxiv_primary_category", ""),
                "arxiv_categories": matched_meta.get("arxiv_categories", ""),
                "arxiv_doi": matched_meta.get("arxiv_doi", ""),
                "arxiv_journal_ref": matched_meta.get("arxiv_journal_ref", ""),
                "arxiv_comment": matched_meta.get("arxiv_comment", ""),
            }
        )

        jsonl_rows.append(
            {
                "neurips": {
                    "note_id": rec.get("note_id"),
                    "submission_number": rec.get("submission_number"),
                    "title": title,
                    "decision": rec.get("decision"),
                    "primary_area": rec.get("primary_area"),
                    "authors": authors,
                    "affiliations": affiliations,
                    "avg_rating": rec.get("avg_rating"),
                    "review_ratings": review_ratings,
                    "avg_confidence": rec.get("avg_confidence"),
                    "review_confidences": review_conf,
                    "openreview_url": rec.get("openreview_url"),
                    "pdf_url": rec.get("pdf_url"),
                    "tldr": rec.get("tldr"),
                },
                "arxiv": matched_meta,
                "arxiv_candidate": arxiv_meta,
                "match": {"matched": matched, "rule": rule},
            }
        )

        elapsed = time.time() - start_time
        if idx % args.progress_every == 0 or idx == total:
            rate = idx / elapsed if elapsed else 0.0
            remaining = total - idx
            eta = remaining / rate if rate else 0.0
            sys.stdout.write(
                f"\r[arxiv] {idx}/{total} "
                f"matched={match_counts['total']} "
                f"(title={match_counts.get('title',0)}, author={match_counts.get('author',0)}) "
                f"calls={request_count} eta={eta:0.0f}s"
            )
            sys.stdout.flush()

        time.sleep(max(0.0, args.sleep))

    sys.stdout.write("\n")

    with Path(args.out_csv).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(csv_rows)

    write_jsonl(Path(args.out_jsonl), jsonl_rows)
    print(
        f"Wrote {len(csv_rows)} rows to {args.out_csv} and "
        f"{len(jsonl_rows)} JSON records to {args.out_jsonl}"
    )


if __name__ == "__main__":
    main()
