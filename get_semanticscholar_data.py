#!/usr/bin/env python3
"""Utilities for matching COLM papers to Semantic Scholar metadata."""

import argparse
import csv
import json
import os
import re
import sys
import time
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import requests

API_ROOT = "https://api.semanticscholar.org/graph/v1"
SESSION = requests.Session()
API_KEY = os.environ.get("SEMANTIC_SCHOLAR_API_KEY") or None
DEFAULT_SLEEP_SEC = 3
MAX_RETRIES = 5
BACKOFF_BASE = 1.8
MAX_BACKOFF_SEC = 15.0

USER_AGENT = os.environ.get(
    "SEMANTIC_SCHOLAR_USER_AGENT",
    "colm-semantic-scholar/0.1 (+https://semanticscholar.org)",
)

SEARCH_FIELDS = ",".join([
    "paperId",
    "title",
    "year",
    "authors",
])

DETAIL_FIELDS = ",".join([
    "paperId",
    "title",
    "year",
    "url",
    "externalIds",
    "publicationTypes",
    "publicationVenue",
    "tldr",
    "isOpenAccess",
    "openAccessPdf",
    "authors",
    "citationCount",
    "referenceCount",
    "fieldsOfStudy",
])

HEADERS = {
    "Accept": "application/json",
    "User-Agent": USER_AGENT,
}
if API_KEY:
    HEADERS["x-api-key"] = API_KEY


def norm_space(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "")).strip()


def norm_title(s: str) -> str:
    return norm_space(s).lower()


def normalize_person_name(s: str) -> str:
    s = (s or "").lower()
    s = re.sub(r"[^a-z\s.\-']", " ", s)
    return norm_space(s)


def author_prefix_match(expected_first: str, candidate_first: str) -> bool:
    if not expected_first or not candidate_first:
        return False
    candidate_norm = normalize_person_name(candidate_first)
    expected_norm = normalize_person_name(expected_first)
    if candidate_norm.startswith(expected_norm) or expected_norm.startswith(candidate_norm):
        return True
    # Require matching last names, then check that the leading tokens align.
    candidate_parts = candidate_norm.split()
    expected_parts = expected_norm.split()
    if not candidate_parts or not expected_parts:
        return False
    if candidate_parts[-1] != expected_parts[-1]:
        return False
    return (
        candidate_parts[0].startswith(expected_parts[0])
        or expected_parts[0].startswith(candidate_parts[0])
    )


def request_json(
    method: str,
    path: str,
    *,
    params: Optional[Dict[str, Any]] = None,
    payload: Optional[Dict[str, Any]] = None,
    timeout: float = 30.0,
    sleep_after: float = DEFAULT_SLEEP_SEC,
) -> Dict[str, Any]:
    url = f"{API_ROOT}{path}"
    last_exc: Optional[Exception] = None
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            response = SESSION.request(
                method,
                url,
                params=params,
                json=payload,
                headers=HEADERS,
                timeout=timeout,
            )
        except Exception as exc:  # network issue
            last_exc = exc
            wait = min((BACKOFF_BASE ** attempt), MAX_BACKOFF_SEC)
            time.sleep(wait)
            continue

        status = response.status_code

        if status == 429:
            retry_after = response.headers.get("Retry-After")
            wait = float(retry_after) if retry_after else (BACKOFF_BASE ** attempt)
            time.sleep(min(wait, MAX_BACKOFF_SEC))
            last_exc = requests.HTTPError("429 Too Many Requests", response=response)
            continue

        if status >= 500:
            wait = min((BACKOFF_BASE ** attempt), MAX_BACKOFF_SEC)
            time.sleep(wait)
            last_exc = requests.HTTPError(f"{status} Server Error", response=response)
            continue

        try:
            response.raise_for_status()
        except requests.HTTPError as exc:
            last_exc = exc
            raise

        data = response.json()
        if sleep_after:
            time.sleep(sleep_after)
        return data

    if last_exc:
        raise last_exc
    raise RuntimeError("Semantic Scholar request failed after retries")


def search_title(
    title: str,
    *,
    year_hint: Optional[int] = None,
    limit: int = 1,
    sleep_sec: float = DEFAULT_SLEEP_SEC,
) -> List[Dict[str, Any]]:
    params: Dict[str, Any] = {
        "query": title,
        "limit": limit,
        "fields": SEARCH_FIELDS,
    }
    if year_hint:
        params["year"] = year_hint
    data = request_json("GET", "/paper/search", params=params, sleep_after=sleep_sec)
    return data.get("data", [])


def batch_fetch(
    paper_ids: Sequence[str],
    *,
    batch_size: int = 100,
    sleep_sec: float = DEFAULT_SLEEP_SEC,
    call_counter: Optional[List[int]] = None,
    progress_callback: Optional[Callable[[int, int], None]] = None,
) -> List[Dict[str, Any]]:
    hydrated: List[Dict[str, Any]] = []

    def fetch_chunk(chunk: List[str]) -> List[Dict[str, Any]]:
        if not chunk:
            return []
        while True:
            if call_counter is not None:
                call_counter[0] += 1
            try:
                data = request_json(
                    "POST",
                    "/paper/batch",
                    params={"fields": DETAIL_FIELDS},
                    payload={"ids": chunk},
                    timeout=60.0,
                    sleep_after=sleep_sec,
                )
                break
            except requests.HTTPError as exc:
                status = exc.response.status_code if exc.response is not None else None
                if status == 429:
                    time.sleep(MAX_BACKOFF_SEC)
                    continue
                if status == 400:
                    if len(chunk) > 1:
                        mid = max(1, len(chunk) // 2)
                        return fetch_chunk(chunk[:mid]) + fetch_chunk(chunk[mid:])
                    print(f"[semanticscholar] skipping invalid id {chunk[0]}", file=sys.stderr)
                    return []
                raise
        if isinstance(data, list):
            return data
        return []

    total_chunks = (len(paper_ids) + batch_size - 1) // batch_size if paper_ids else 0
    processed_chunks = 0

    for i in range(0, len(paper_ids), batch_size):
        chunk = list(paper_ids[i : i + batch_size])
        if not chunk:
            continue
        hydrated.extend(fetch_chunk(chunk))
        processed_chunks += 1
        if progress_callback:
            progress_callback(processed_chunks, total_chunks)
    return hydrated


def first_author_from_candidate(candidate: Dict[str, Any]) -> str:
    for author in candidate.get("authors") or []:
        name = author.get("name") if isinstance(author, dict) else None
        if name:
            return name
    return ""


def decide_match(
    query_title: str,
    query_first_author: str,
    candidate: Optional[Dict[str, Any]],
) -> Tuple[bool, str]:
    if not candidate:
        return False, "none"
    candidate_title = candidate.get("title") or ""
    if norm_title(query_title) == norm_title(candidate_title):
        return True, "title"
    candidate_first_author = first_author_from_candidate(candidate)
    if author_prefix_match(query_first_author, candidate_first_author):
        return True, "author"
    return False, "none"


def extract_first_author(authors_field: str) -> str:
    if not authors_field:
        return ""
    first = authors_field.split(";")[0]
    if not first:
        first = authors_field.split(",")[0]
    return norm_space(first)


def extract_detail_fields(paper: Dict[str, Any]) -> Dict[str, Any]:
    venue = paper.get("publicationVenue") or {}
    open_access_pdf = paper.get("openAccessPdf") or {}
    external_ids = paper.get("externalIds") or {}
    tldr = paper.get("tldr") or {}
    authors = paper.get("authors") or []

    return {
        "semanticscholar_paper_id": paper.get("paperId"),
        "semanticscholar_title": paper.get("title"),
        "semanticscholar_year": paper.get("year"),
        "semanticscholar_venue": venue.get("name"),
        "semanticscholar_publication_types": paper.get("publicationTypes"),
        "semanticscholar_fields_of_study": paper.get("fieldsOfStudy"),
        "semanticscholar_citation_count": paper.get("citationCount"),
        "semanticscholar_reference_count": paper.get("referenceCount"),
        "semanticscholar_is_open_access": paper.get("isOpenAccess"),
        "semanticscholar_open_access_pdf": open_access_pdf.get("url"),
        "semanticscholar_url": paper.get("url"),
        "semanticscholar_external_ids": external_ids,
        "semanticscholar_arxiv_id": external_ids.get("ArXiv"),
        "semanticscholar_doi": external_ids.get("DOI"),
        "semanticscholar_corpus_id": external_ids.get("CorpusId"),
        "semanticscholar_tldr": tldr.get("text"),
        "semanticscholar_authors": [
            author.get("name") if isinstance(author, dict) else None
            for author in authors
            if author
        ],
    }


def enrich_records(
    records: Iterable[Dict[str, Any]],
    *,
    year_hint: Optional[int] = 2025,
    sleep_sec: float = DEFAULT_SLEEP_SEC,
    progress_cb: Optional[Callable[[int, int, Dict[str, int]], None]] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    records_list = list(records)
    total = len(records_list)
    results: List[Dict[str, Any]] = []
    matched_ids: List[str] = []
    stats = {"matched": 0, "title": 0, "author": 0}

    for idx, rec in enumerate(records_list, 1):
        title = rec.get("title") or ""
        first_author = rec.get("first_author") or ""
        row: Dict[str, Any] = {
            "query_title": title,
            "query_first_author": first_author,
            "matched": False,
            "match_rule": "none",
        }
        if "raw" in rec:
            row["source_row"] = rec["raw"]

        try:
            candidates = search_title(
                title,
                year_hint=rec.get("year") or year_hint,
                limit=1,
                sleep_sec=sleep_sec,
            )
        except Exception as exc:
            row["error"] = str(exc)
            results.append(row)
            continue

        top_candidate = candidates[0] if candidates else None
        row["search_top_paper_id"] = top_candidate.get("paperId") if top_candidate else None
        row["search_top_title"] = top_candidate.get("title") if top_candidate else None
        row["search_top_first_author"] = (
            first_author_from_candidate(top_candidate) if top_candidate else None
        )

        matched, rule = decide_match(title, first_author, top_candidate)
        row["match_rule"] = rule
        row["matched"] = matched
        if matched and top_candidate:
            paper_id = top_candidate.get("paperId")
            if paper_id:
                row["semanticscholar_paper_id"] = paper_id
                matched_ids.append(paper_id)
            stats["matched"] += 1
            if rule == "title":
                stats["title"] += 1
            elif rule == "author":
                stats["author"] += 1
        results.append(row)

        if progress_cb:
            progress_cb(idx, total, stats)

    if not matched_ids:
        return results, stats

    hydrated = batch_fetch(matched_ids, sleep_sec=sleep_sec)
    details_by_id = {paper.get("paperId"): paper for paper in hydrated if paper}

    for row in results:
        paper_id = row.get("semanticscholar_paper_id")
        if not paper_id:
            continue
        paper = details_by_id.get(paper_id)
        if not paper:
            continue
        row.update(extract_detail_fields(paper))

    return results, stats


def load_colm_records(csv_path: str, limit: Optional[int] = None) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    with open(csv_path, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            title = norm_space(row.get("Title", ""))
            authors_raw = row.get("Authors", "")
            first_author = extract_first_author(authors_raw)
            records.append(
                {
                    "title": title,
                    "first_author": first_author,
                    "raw": row,
                }
            )
            if limit and len(records) >= limit:
                break
    return records


def join_list(values: Optional[Sequence[Any]]) -> str:
    if not values:
        return ""
    return "; ".join(str(v) for v in values if v is not None)


def to_json(value: Any) -> str:
    if value in (None, ""):
        return ""
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


def build_csv_row(item: Dict[str, Any]) -> Dict[str, Any]:
    raw = item.get("source_row") or {}
    return {
        "colm_title": item.get("query_title", ""),
        "colm_first_author": item.get("query_first_author", ""),
        "colm_authors": raw.get("Authors", ""),
        "colm_author_affiliations": raw.get("Author affiliations", ""),
        "colm_keywords": raw.get("Keywords", ""),
        "colm_tldr": raw.get("TLDR", ""),
        "colm_pdf_link": raw.get("PDF_Link", ""),
        "semanticscholar_matched": str(bool(item.get("matched"))).lower(),
        "semanticscholar_match_rule": item.get("match_rule", "none"),
        "search_top_paper_id": item.get("search_top_paper_id", ""),
        "search_top_title": item.get("search_top_title", ""),
        "search_top_first_author": item.get("search_top_first_author", ""),
        "semanticscholar_paper_id": item.get("semanticscholar_paper_id", ""),
        "semanticscholar_title": item.get("semanticscholar_title", ""),
        "semanticscholar_year": item.get("semanticscholar_year", ""),
        "semanticscholar_venue": item.get("semanticscholar_venue", ""),
        "semanticscholar_publication_types": join_list(item.get("semanticscholar_publication_types")),
        "semanticscholar_fields_of_study": join_list(item.get("semanticscholar_fields_of_study")),
        "semanticscholar_citation_count": item.get("semanticscholar_citation_count", ""),
        "semanticscholar_reference_count": item.get("semanticscholar_reference_count", ""),
        "semanticscholar_is_open_access": str(bool(item.get("semanticscholar_is_open_access"))).lower()
        if item.get("semanticscholar_is_open_access") is not None
        else "",
        "semanticscholar_open_access_pdf": item.get("semanticscholar_open_access_pdf", ""),
        "semanticscholar_url": item.get("semanticscholar_url", ""),
        "semanticscholar_external_ids": to_json(item.get("semanticscholar_external_ids")),
        "semanticscholar_arxiv_id": item.get("semanticscholar_arxiv_id", ""),
        "semanticscholar_doi": item.get("semanticscholar_doi", ""),
        "semanticscholar_corpus_id": item.get("semanticscholar_corpus_id", ""),
        "semanticscholar_tldr": item.get("semanticscholar_tldr", ""),
        "semanticscholar_authors": join_list(item.get("semanticscholar_authors")),
        "error": item.get("error", ""),
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Match COLM papers to Semantic Scholar metadata")
    parser.add_argument(
        "--csv",
        default="colm2025.csv",
        help="Path to the COLM CSV file (default: colm2025.csv)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=10,
        help="Number of papers to process (default: 10)",
    )
    parser.add_argument(
        "--year",
        type=int,
        default=2025,
        help="Year hint to pass when searching Semantic Scholar",
    )
    parser.add_argument(
        "--sleep",
        type=float,
        default=DEFAULT_SLEEP_SEC,
        help="Seconds to sleep between API requests (default matches DEFAULT_SLEEP_SEC)",
    )
    parser.add_argument(
        "--output",
        default="colm_to_semanticscholar_matches.csv",
        help="Path to write the CSV output (default: colm_to_semanticscholar_matches.csv)",
    )
    parser.add_argument(
        "--json-output",
        help="Optional secondary JSON output path for debugging",
    )
    args = parser.parse_args(argv)

    records = load_colm_records(args.csv, limit=args.limit)
    total = len(records)
    if total == 0:
        print("No records to process.")
        return 0

    start_time = time.time()

    def progress_cb(idx: int, total_count: int, stats: Dict[str, int]) -> None:
        elapsed = time.time() - start_time
        avg = elapsed / idx if idx else 0.0
        remaining = total_count - idx
        eta = int(remaining * avg)
        sys.stdout.write(
            (
                f"\r[{idx}/{total_count}] matched={stats['matched']} "
                f"(title={stats['title']}, author={stats['author']}) ETA {eta}s"
            )
        )
        sys.stdout.flush()

    print(f"Processing {total} COLM titles...")
    results, stats = enrich_records(
        records,
        year_hint=args.year,
        sleep_sec=args.sleep,
        progress_cb=progress_cb,
    )

    sys.stdout.write("\n")

    fieldnames = [
        "colm_title",
        "colm_first_author",
        "colm_authors",
        "colm_author_affiliations",
        "colm_keywords",
        "colm_tldr",
        "colm_pdf_link",
        "semanticscholar_matched",
        "semanticscholar_match_rule",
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
        "error",
    ]

    with open(args.output, "w", newline="", encoding="utf-8") as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()
        for item in results:
            writer.writerow(build_csv_row(item))

    if args.json_output:
        with open(args.json_output, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2, ensure_ascii=False)

    elapsed = time.time() - start_time
    print(
        "Done. Wrote "
        f"{total} rows to {args.output} | matched={stats['matched']}"
        f" (title={stats['title']}, author={stats['author']}) in {elapsed:.1f}s"
    )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
