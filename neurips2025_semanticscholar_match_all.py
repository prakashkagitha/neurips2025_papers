#!/usr/bin/env python3
"""Enrich all NeurIPS 2025 papers with Semantic Scholar metadata."""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import requests

import get_semanticscholar_data as gsd


def load_records(path: Path, limit: Optional[int]) -> List[Dict[str, Any]]:
    text = path.read_text(encoding="utf-8")
    records: List[Dict[str, Any]] = []
    try:
        data = json.loads(text)
        if isinstance(data, list):
            records = data
        else:
            raise ValueError
    except ValueError:
        # Fallback to JSONL
        for line in text.splitlines():
            if not line.strip():
                continue
            records.append(json.loads(line))
    if limit:
        records = records[:limit]
    return records


def format_float(val: Optional[float]) -> str:
    if isinstance(val, (int, float)):
        return f"{float(val):.3f}"
    return ""


def canonical_arxiv_id(raw: Optional[str]) -> Optional[str]:
    if not raw:
        return None
    val = raw.strip()
    if not val:
        return None
    if val.lower().startswith("arxiv:"):
        val = val.split(":", 1)[1]
    val = re.sub(r"v\d+$", "", val, flags=re.IGNORECASE)
    return val or None


def build_csv_row(
    record: Dict[str, Any],
    sem_scholar: Optional[Dict[str, Any]],
    match_stats: Dict[str, Any],
) -> Dict[str, Any]:
    neurips = record["neurips"]
    arxiv = record.get("arxiv") or {}
    summary = sem_scholar.get("summary") if sem_scholar else None

    row = {
        "note_id": neurips.get("note_id", ""),
        "submission_number": neurips.get("submission_number", ""),
        "title": neurips.get("title", ""),
        "decision": neurips.get("decision", ""),
        "primary_area": neurips.get("primary_area", ""),
        "authors": "; ".join(neurips.get("authors") or []),
        "affiliations": "; ".join(neurips.get("affiliations") or []),
        "avg_rating": format_float(neurips.get("avg_rating")),
        "avg_confidence": format_float(neurips.get("avg_confidence")),
        "arxiv_id": arxiv.get("arxiv_id", ""),
        "arxiv_title": arxiv.get("arxiv_title", ""),
        "arxiv_authors": arxiv.get("arxiv_authors", ""),
        "semanticscholar_matched": str(bool(match_stats.get("matched"))).lower(),
        "semanticscholar_match_rule": match_stats.get("rule", "none"),
        "semanticscholar_method": match_stats.get("method") or "",
        "semanticscholar_error": match_stats.get("detail_error")
        or match_stats.get("search_error")
        or match_stats.get("arxiv_error")
        or "",
        "search_top_paper_id": match_stats.get("search_top_paper_id", ""),
        "search_top_title": match_stats.get("search_top_title", ""),
        "search_top_first_author": match_stats.get("search_top_first_author", ""),
    }

    if summary:
        row.update(
            {
                "semanticscholar_paper_id": summary.get("semanticscholar_paper_id", ""),
                "semanticscholar_title": summary.get("semanticscholar_title", ""),
                "semanticscholar_year": summary.get("semanticscholar_year", ""),
                "semanticscholar_venue": summary.get("semanticscholar_venue", ""),
                "semanticscholar_publication_types": gsd.join_list(
                    summary.get("semanticscholar_publication_types")
                ),
                "semanticscholar_fields_of_study": gsd.join_list(
                    summary.get("semanticscholar_fields_of_study")
                ),
                "semanticscholar_citation_count": summary.get("semanticscholar_citation_count", ""),
                "semanticscholar_reference_count": summary.get("semanticscholar_reference_count", ""),
                "semanticscholar_is_open_access": str(
                    bool(summary.get("semanticscholar_is_open_access"))
                ).lower()
                if summary.get("semanticscholar_is_open_access") is not None
                else "",
                "semanticscholar_open_access_pdf": summary.get("semanticscholar_open_access_pdf", ""),
                "semanticscholar_url": summary.get("semanticscholar_url", ""),
                "semanticscholar_external_ids": gsd.to_json(summary.get("semanticscholar_external_ids")),
                "semanticscholar_arxiv_id": summary.get("semanticscholar_arxiv_id", ""),
                "semanticscholar_doi": summary.get("semanticscholar_doi", ""),
                "semanticscholar_corpus_id": summary.get("semanticscholar_corpus_id", ""),
                "semanticscholar_tldr": summary.get("semanticscholar_tldr", ""),
                "semanticscholar_authors": gsd.join_list(summary.get("semanticscholar_authors")),
            }
        )

    return row


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Match NeurIPS 2025 papers (full set) to Semantic Scholar."
    )
    parser.add_argument("--input_json", default="neurips2025_arxiv_matches.jsonl")
    parser.add_argument("--out_csv", default="neurips2025_semanticscholar_matches.csv")
    parser.add_argument("--out_jsonl", default="neurips2025_semanticscholar_matches.jsonl")
    parser.add_argument(
        "--sleep",
        type=float,
        default=3.0,
        help="Seconds to sleep between Semantic Scholar API calls (per API guidance).",
    )
    parser.add_argument("--batch_size", type=int, default=100, help="Semantic Scholar batch size.")
    parser.add_argument("--limit", type=int, help="Debug limit on number of records.")
    parser.add_argument("--progress_every", type=int, default=10)
    args = parser.parse_args()

    input_path = Path(args.input_json)
    if not input_path.exists():
        raise FileNotFoundError(f"Missing input file: {input_path}")

    records = load_records(input_path, args.limit)
    if not records:
        raise RuntimeError(f"No records loaded from {input_path}")

    total = len(records)
    print(f"Loaded {total} records from {input_path}")

    # Collect arXiv IDs for batch hydration
    arxiv_ids: List[str] = []
    index_by_arxiv: Dict[str, List[int]] = {}
    for idx, record in enumerate(records):
        arxiv = record.get("arxiv") or {}
        arxiv_id = canonical_arxiv_id(arxiv.get("arxiv_id"))
        if arxiv_id:
            arxiv_ids.append(arxiv_id)
            index_by_arxiv.setdefault(arxiv_id, []).append(idx)

    unique_arxiv_ids = sorted(set(arxiv_ids))
    batch_misses: set[str] = set()
    batch_details: Dict[str, Dict[str, Any]] = {}

    api_call_count = 0

    if unique_arxiv_ids:
        print(f"Fetching Semantic Scholar details for {len(unique_arxiv_ids)} arXiv IDs in batches...")
        call_counter = [0]
        total_chunks = max(1, (len(unique_arxiv_ids) + args.batch_size - 1) // args.batch_size)

        def batch_progress(done_chunks: int, total_chunks: int) -> None:
            percent = (done_chunks / total_chunks * 100.0) if total_chunks else 100.0
            sys.stdout.write(
                f"\r[semanticscholar/batch] {done_chunks}/{total_chunks} chunks "
                f"calls={call_counter[0]} ({percent:0.1f}%)"
            )
            sys.stdout.flush()

        hydrated = gsd.batch_fetch(
            [f"ARXIV:{aid}" for aid in unique_arxiv_ids],
            batch_size=args.batch_size,
            sleep_sec=args.sleep,
            call_counter=call_counter,
            progress_callback=batch_progress,
        )
        sys.stdout.write("\n")
        api_call_count += call_counter[0]
        for paper in hydrated:
            if not paper:
                continue
            ext = paper.get("externalIds") or {}
            arxiv_external = ext.get("ArXiv")
            if arxiv_external:
                batch_details[arxiv_external.lower()] = paper

        for aid in unique_arxiv_ids:
            if aid not in batch_details:
                batch_misses.add(aid)

        print(
            f"Batch hydration complete: {len(batch_details)} hits, {len(batch_misses)} misses "
            f"(will retry individually)."
        )

        # Write partial outputs for the arXiv batch hits
        partial_results: List[Dict[str, Any]] = []
        for idx, record in enumerate(records):
            neurips = record.get("neurips")
            if not neurips:
                continue
            arxiv = record.get("arxiv") or {}
            arxiv_id = canonical_arxiv_id(arxiv.get("arxiv_id"))
            paper = batch_details.get(arxiv_id)
            match_stats: Dict[str, Any] = {"matched": False, "rule": "none", "method": None}
            sem_payload: Optional[Dict[str, Any]] = None
            if paper:
                sem_payload = {"raw": paper, "summary": gsd.extract_detail_fields(paper)}
                match_stats.update({"matched": True, "rule": "arxiv_id", "method": "arxiv_batch"})
            partial_results.append(
                {
                    "neurips": record.get("neurips"),
                    "arxiv": record.get("arxiv"),
                    "match": record.get("match"),
                    "semanticscholar": sem_payload,
                    "semanticscholar_match": match_stats,
                }
            )

        partial_csv_path = Path(args.out_csv + ".partial")
        partial_jsonl_path = Path(args.out_jsonl + ".partial")

        with partial_csv_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=[
                "note_id",
                "submission_number",
                "title",
                "decision",
                "primary_area",
                "authors",
                "affiliations",
                "avg_rating",
                "avg_confidence",
                "arxiv_id",
                "arxiv_title",
                "arxiv_authors",
                "semanticscholar_matched",
                "semanticscholar_match_rule",
                "semanticscholar_method",
                "semanticscholar_error",
                "search_top_paper_id",
                "search_top_title",
                "search_top_first_author",
                "semanticscholar_paper_id",
                "semanticscholar_title",
                "semanticscholar_year",
                "semanticscholar_venue",
                "semanticscholar_publication_types",
                "semanticscholar_fields_of_study",
                "semanticscholar_citation_count",
                "semanticscholar_reference_count",
                "semanticscholar_is_open_access",
                "semanticscholar_open_access_pdf",
                "semanticscholar_url",
                "semanticscholar_external_ids",
                "semanticscholar_arxiv_id",
                "semanticscholar_doi",
                "semanticscholar_corpus_id",
                "semanticscholar_tldr",
                "semanticscholar_authors",
            ])
            writer.writeheader()
            for row in partial_results:
                writer.writerow(
                    build_csv_row(row, row.get("semanticscholar"), row.get("semanticscholar_match", {}))
                )

        with Path(args.out_jsonl + ".partial").open("w", encoding="utf-8") as handle:
            for row in partial_results:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")

        print(
            f"Wrote partial Semantic Scholar outputs "
            f"({partial_csv_path} / {partial_jsonl_path}) for batch-matched records."
        )

    results: List[Dict[str, Any]] = []
    stats_counter = Counter()
    start_time = time.time()

    for idx, record in enumerate(records, 1):
        match_stats: Dict[str, Any] = {"matched": False, "rule": "none", "method": None}
        sem_payload: Optional[Dict[str, Any]] = None
        arxiv = record.get("arxiv") or {}
        arxiv_id = arxiv.get("arxiv_id")

        if arxiv_id:
            paper = batch_details.get(arxiv_id)
            if paper:
                sem_payload = {"raw": paper, "summary": gsd.extract_detail_fields(paper)}
                match_stats.update({"matched": True, "rule": "arxiv_id", "method": "arxiv_batch"})
            elif arxiv_id in batch_misses:
                try:
                    raw = gsd.request_json(
                        "GET",
                        f"/paper/ARXIV:{arxiv_id}",
                        params={"fields": gsd.DETAIL_FIELDS},
                        sleep_after=args.sleep,
                    )
                    sem_payload = {"raw": raw, "summary": gsd.extract_detail_fields(raw)}
                    match_stats.update({"matched": True, "rule": "arxiv_id", "method": "arxiv_direct"})
                    api_call_count += 1
                except requests.HTTPError as exc:
                    if exc.response is not None and exc.response.status_code == 404:
                        match_stats["arxiv_error"] = "not_found"
                    else:
                        match_stats["arxiv_error"] = str(exc)
                except Exception as exc:  # pylint: disable=broad-except
                    match_stats["arxiv_error"] = str(exc)

        if not match_stats["matched"]:
            title = (record.get("neurips") or {}).get("title") or ""
            authors = (record.get("neurips") or {}).get("authors") or []
            first_author = authors[0] if authors else ""
            try:
                candidates = gsd.search_title(
                    title,
                    year_hint=2025,
                    limit=3,
                    sleep_sec=args.sleep,
                )
                api_call_count += 1
            except Exception as exc:  # pylint: disable=broad-except
                match_stats["search_error"] = str(exc)
                candidates = []

            top_candidate = candidates[0] if candidates else None
            if top_candidate:
                match_stats.update(
                    {
                        "search_top_paper_id": top_candidate.get("paperId"),
                        "search_top_title": top_candidate.get("title"),
                        "search_top_first_author": gsd.first_author_from_candidate(top_candidate),
                    }
                )

            matched, rule = gsd.decide_match(title, first_author, top_candidate)
            match_stats["rule"] = rule
            match_stats["matched"] = matched
            if matched and top_candidate and top_candidate.get("paperId"):
                paper_id = top_candidate["paperId"]
                try:
                    raw = gsd.request_json(
                        "GET",
                        f"/paper/{paper_id}",
                        params={"fields": gsd.DETAIL_FIELDS},
                        sleep_after=args.sleep,
                    )
                    sem_payload = {"raw": raw, "summary": gsd.extract_detail_fields(raw)}
                    match_stats["method"] = "title_search"
                    api_call_count += 1
                except Exception as exc:  # pylint: disable=broad-except
                    match_stats["detail_error"] = str(exc)
            else:
                match_stats.setdefault("method", "none")

        if match_stats["matched"]:
            stats_counter["matched"] += 1
            stats_counter[match_stats.get("method") or "unknown"] += 1
        else:
            stats_counter["unmatched"] += 1

        results.append(
            {
                "neurips": record.get("neurips"),
                "arxiv": record.get("arxiv"),
                "match": record.get("match"),
                "semanticscholar": sem_payload,
                "semanticscholar_match": match_stats,
            }
        )

        elapsed = time.time() - start_time
        if idx % args.progress_every == 0 or idx == total:
            rate = idx / elapsed if elapsed else 0.0
            remaining = total - idx
            eta = remaining / rate if rate else 0.0
            sys.stdout.write(
                f"\r[semanticscholar] {idx}/{total} "
                f"matched={stats_counter.get('matched',0)} "
                f"(arxiv_batch={stats_counter.get('arxiv_batch',0)}, "
                f"arxiv_direct={stats_counter.get('arxiv_direct',0)}, "
                f"title={stats_counter.get('title_search',0)}) "
                f"calls={api_call_count} eta={eta:0.0f}s"
            )
            sys.stdout.flush()

    sys.stdout.write("\n")
    print(
        f"Semantic Scholar matching complete. "
        f"Matched {stats_counter.get('matched',0)} / {total} "
        f"(unmatched={stats_counter.get('unmatched',0)})."
    )

    fieldnames = [
        "note_id",
        "submission_number",
        "title",
        "decision",
        "primary_area",
        "authors",
        "affiliations",
        "avg_rating",
        "avg_confidence",
        "arxiv_id",
        "arxiv_title",
        "arxiv_authors",
        "semanticscholar_matched",
        "semanticscholar_match_rule",
        "semanticscholar_method",
        "semanticscholar_error",
        "search_top_paper_id",
        "search_top_title",
        "search_top_first_author",
        "semanticscholar_paper_id",
        "semanticscholar_title",
        "semanticscholar_year",
        "semanticscholar_venue",
        "semanticscholar_publication_types",
        "semanticscholar_fields_of_study",
        "semanticscholar_citation_count",
        "semanticscholar_reference_count",
        "semanticscholar_is_open_access",
        "semanticscholar_open_access_pdf",
        "semanticscholar_url",
        "semanticscholar_external_ids",
        "semanticscholar_arxiv_id",
        "semanticscholar_doi",
        "semanticscholar_corpus_id",
        "semanticscholar_tldr",
        "semanticscholar_authors",
    ]

    with Path(args.out_csv).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in results:
            writer.writerow(build_csv_row(row, row.get("semanticscholar"), row.get("semanticscholar_match", {})))

    with Path(args.out_jsonl).open("w", encoding="utf-8") as handle:
        for row in results:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"Wrote CSV to {args.out_csv} and JSONL to {args.out_jsonl}")


if __name__ == "__main__":
    main()
