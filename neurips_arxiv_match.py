#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
neurips_arxiv_match.py

Match NeurIPS 2025 accepted papers (from NeurIPS “miniconf” JSON or a plain
list of event dicts) to arXiv by title and collect rich arXiv metadata.

Matching rule (first arXiv hit wins):
- MATCH if normalized titles are equal (case-insensitive, collapsed spaces), OR
- MATCH if the arXiv first author name starts with the NeurIPS first author name
  (prefix match; case-insensitive).

Saved CSV columns include:
- NeurIPS: title, first_author, all_authors, institutions, decision, event_type,
  openreview_url, neurips_uid
- arXiv: abs_url, pdf_url, arxiv_id (canonical), versioned_id, title, authors
  (with affiliations if present), published, updated, primary/other categories,
  doi, journal_ref, comment
- match flags: matched (true/false), match_rule (title|author|none)

Usage:
  python neurips_arxiv_match.py \
    --input neurips2025_miniconf.json \
    --output neurips_to_arxiv_matches.csv \
    --sleep 1.0 \
    --limit 20

Notes:
- arXiv does NOT provide citation counts in its API.
- Please be considerate with request rate (arXiv recommends ~3s delay for long runs).
"""

import argparse
import csv
import json
import re
import sys
import time
import urllib.parse
import xml.etree.ElementTree as ET
from typing import Any, Dict, List, Optional, Tuple
import requests

ARXIV_API = "http://export.arxiv.org/api/query"
ATOM_NS = {
    "atom": "http://www.w3.org/2005/Atom",
    "arxiv": "http://arxiv.org/schemas/atom",
}


# --------------- Utilities ---------------

def norm_space(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "")).strip()


def norm_title(s: str) -> str:
    return norm_space(s).lower()


def safe_get(d: Dict[str, Any], path: str, default=None):
    """
    Like d.get, but supports keys with slashes e.g. "speakers/authors".
    """
    cur = d
    for part in path.split("/"):
        if not isinstance(cur, dict) or part not in cur:
            return default
        cur = cur[part]
    return cur


# --------------- NeurIPS JSON loading & normalization ---------------

def load_neurips(path: str) -> List[Dict[str, Any]]:
    """
    Load NeurIPS JSON in either miniconf format (dict with 'results') or a plain list.
    Returns a list of event dicts.
    """
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    if isinstance(data, dict) and "results" in data and isinstance(data["results"], list):
        return data["results"]
    elif isinstance(data, list):
        return data
    else:
        raise ValueError("Unsupported JSON structure: expected dict with 'results' or a list")


def extract_neurips_fields(item: Dict[str, Any]) -> Dict[str, Any]:
    """
    Normalize NeurIPS record fields across formats.
    Returns dict with title, authors_list, authors_str, first_author, institutions_str, decision, event_type, openreview_url, uid.
    """
    title = item.get("name") or item.get("title") or ""
    uid = item.get("uid") or str(item.get("id") or "")

    # Authors can be:
    # - miniconf: "authors": [{"fullname": "...", "institution": "..."}]
    # - legacy:   "speakers/authors": "A, B, C"
    authors_field = item.get("authors")
    speakers_authors = safe_get(item, "speakers/authors") or item.get("speakers")

    authors_list: List[str] = []
    institutions: List[str] = []

    if isinstance(authors_field, list):
        for a in authors_field:
            if isinstance(a, dict):
                nm = norm_space(a.get("fullname") or a.get("name") or "")
                inst = norm_space(a.get("institution") or "")
                if nm:
                    authors_list.append(nm)
                if inst:
                    institutions.append(inst)
            else:
                s = norm_space(str(a))
                if s:
                    authors_list.append(s)
    elif isinstance(speakers_authors, str) and speakers_authors.strip():
        authors_list = [norm_space(x) for x in speakers_authors.split(",") if x.strip()]
    elif speakers_authors:
        s = norm_space(str(speakers_authors))
        if s:
            authors_list = [s]

    authors_str = ", ".join(authors_list)
    institutions_str = " | ".join(institutions) if institutions else ""
    first_author = authors_list[0] if authors_list else ""

    decision = item.get("decision") or ""
    event_type = item.get("event_type") or item.get("eventtype") or ""

    # Try to find an OpenReview URL if present
    openreview_url = item.get("paper_url") or item.get("paper_pdf_url") or ""
    if not openreview_url:
        # miniconf often stores links in "eventmedia" with name "OpenReview"
        em = item.get("eventmedia") or []
        if isinstance(em, list):
            for m in em:
                if (isinstance(m, dict)
                        and str(m.get("name", "")).lower().startswith("openreview")
                        and m.get("uri")):
                    openreview_url = m["uri"]
                    break

    return {
        "title": title,
        "authors_list": authors_list,
        "authors_str": authors_str,
        "first_author": first_author,
        "institutions_str": institutions_str,
        "decision": decision,
        "event_type": event_type,
        "openreview_url": openreview_url,
        "uid": uid,
    }


# --------------- arXiv API query & parsing ---------------

def http_get(url: str, params: Optional[Dict[str, Any]] = None, timeout: float = 30.0) -> requests.Response:
    headers = {
        # arXiv recommends including a descriptive User-Agent
        "User-Agent": "neurips-arxiv-matcher/1.0 (mailto:example@example.com)"
    }
    return requests.get(url, params=params, headers=headers, timeout=timeout)


def sanitize_title_for_query(title: str) -> str:
    """
    Remove characters that cause arXiv field parsing to misinterpret the query.
    """
    cleaned = re.sub(r"[:\"]", " ", title)
    return norm_space(cleaned)


def arxiv_query_first_entry_by_title(title: str) -> Optional[ET.Element]:
    """
    Query arXiv for the given title and return the first <entry> element,
    or None if no results.
    """
    query_variants: List[str] = []

    sanitized = sanitize_title_for_query(title)
    if sanitized:
        query_variants.append(f'ti:"{sanitized}"')
        if sanitized != norm_space(title):
            query_variants.append(f'all:"{sanitized}"')

    query_variants.append(f"all:{title}")

    for query in query_variants:
        params = {
            "search_query": query,
            "start": 0,
            "max_results": 1,
        }
        r = http_get(ARXIV_API, params=params)
        r.raise_for_status()
        root = ET.fromstring(r.text)
        entries = root.findall("atom:entry", ATOM_NS)
        if entries:
            return entries[0]
    return None


def text_or_none(elem: Optional[ET.Element]) -> Optional[str]:
    return elem.text.strip() if (elem is not None and elem.text) else None


def parse_arxiv_entry(entry: ET.Element) -> Dict[str, Any]:
    """
    Extract metadata from a single <entry>.
    """
    # Basic identity
    entry_id = text_or_none(entry.find("atom:id", ATOM_NS))  # e.g., http://arxiv.org/abs/2505.14763v1
    versioned_id = None
    canonical_id = None
    abs_url = None
    pdf_url = None

    if entry_id:
        # Extract versioned arXiv id from abs URL
        # http://arxiv.org/abs/2505.14763v1  -> 2505.14763v1
        m = re.search(r"/abs/([^/]+)$", entry_id)
        if m:
            versioned_id = m.group(1)
            canonical_id = re.sub(r"v\d+$", "", versioned_id)  # strip trailing version

    # Links (alternate = abs page; related title="pdf" = PDF)
    for link in entry.findall("atom:link", ATOM_NS):
        rel = link.attrib.get("rel")
        link_type = link.attrib.get("type")
        title_attr = link.attrib.get("title")
        href = link.attrib.get("href")
        if rel == "alternate" and link_type == "text/html" and href:
            abs_url = href
        if title_attr == "pdf" and href:
            pdf_url = href

    # Title, dates, summary
    title = text_or_none(entry.find("atom:title", ATOM_NS)) or ""
    published = text_or_none(entry.find("atom:published", ATOM_NS))
    updated = text_or_none(entry.find("atom:updated", ATOM_NS))
    summary = text_or_none(entry.find("atom:summary", ATOM_NS))

    # Authors (names + optional <arxiv:affiliation>)
    arxiv_authors: List[str] = []
    arxiv_affils: List[str] = []
    for a in entry.findall("atom:author", ATOM_NS):
        nm = text_or_none(a.find("atom:name", ATOM_NS))
        if nm:
            arxiv_authors.append(nm)
        aff = text_or_none(a.find("arxiv:affiliation", ATOM_NS))
        if aff:
            arxiv_affils.append(aff)

    authors_str = ", ".join(arxiv_authors)
    author_affiliations_str = " | ".join(arxiv_affils) if arxiv_affils else ""

    # Categories
    primary_cat_term = None
    primary_cat = entry.find("arxiv:primary_category", ATOM_NS)
    if primary_cat is not None:
        primary_cat_term = primary_cat.attrib.get("term")

    categories = [c.attrib.get("term") for c in entry.findall("atom:category", ATOM_NS) if c.attrib.get("term")]
    categories_str = " | ".join(categories) if categories else ""

    # Extra arXiv extension elements
    doi = text_or_none(entry.find("arxiv:doi", ATOM_NS))
    journal_ref = text_or_none(entry.find("arxiv:journal_ref", ATOM_NS))
    comment = text_or_none(entry.find("arxiv:comment", ATOM_NS))

    return {
        "arxiv_versioned_id": versioned_id or "",
        "arxiv_id": canonical_id or "",
        "arxiv_abs_url": abs_url or "",
        "arxiv_pdf_url": pdf_url or "",
        "arxiv_title": norm_space(title),
        "arxiv_published": published or "",
        "arxiv_updated": updated or "",
        "arxiv_abstract": norm_space(summary) if summary else "",
        "arxiv_authors": authors_str,
        "arxiv_author_affiliations": author_affiliations_str,
        "arxiv_primary_category": primary_cat_term or "",
        "arxiv_categories": categories_str,
        "arxiv_doi": doi or "",
        "arxiv_journal_ref": journal_ref or "",
        "arxiv_comment": comment or "",
    }


# --------------- Matching logic ---------------

def normalize_person_name(s: str) -> str:
    """
    Simple normalization for person names to reduce false negatives.
    Lowercase, collapse spaces, strip punctuation except letters/spaces.
    """
    s = s.lower()
    s = re.sub(r"[^a-z\s\.\-']", " ", s)
    s = norm_space(s)
    return s


def author_prefix_match(neurips_first: str, arxiv_first: str) -> bool:
    """
    True if arXiv first author starts with NeurIPS first author (prefix match).
    """
    if not neurips_first or not arxiv_first:
        return False
    a = normalize_person_name(arxiv_first)
    n = normalize_person_name(neurips_first)
    return a.startswith(n)


def decide_match(neurips_title: str, neurips_first_author: str, arxiv_meta: Dict[str, Any]) -> Tuple[bool, str]:
    """
    Return (matched?, rule) where rule in {"title", "author", "none"}.
    """
    if not arxiv_meta:
        return False, "none"
    t_match = norm_title(neurips_title) == norm_title(arxiv_meta.get("arxiv_title", ""))
    if t_match:
        return True, "title"
    a_match = author_prefix_match(neurips_first_author, (arxiv_meta.get("arxiv_authors", "").split(",") or [""])[0].strip())
    if a_match:
        return True, "author"
    return False, "none"


# --------------- Main ---------------

def main():
    parser = argparse.ArgumentParser(description="Match NeurIPS 2025 papers to arXiv and collect metadata.")
    parser.add_argument("--input", required=True, help="Path to NeurIPS JSON (miniconf or list).")
    parser.add_argument("--output", required=True, help="Path to output CSV.")
    parser.add_argument(
        "--sleep",
        type=float,
        default=3.0,
        help="Seconds to sleep between arXiv requests (arXiv recommends ~3s).",
    )
    parser.add_argument("--limit", type=int, default=None, help="Limit number of events to process (for testing).")
    args = parser.parse_args()

    events = load_neurips(args.input)
    if not isinstance(events, list):
        raise ValueError("Expected a list of events or a dict with 'results' that is a list.")
    if args.limit:
        events = events[:args.limit]

    fieldnames = [
        "neurips_uid",
        "neurips_title",
        "neurips_first_author",
        "neurips_authors",
        "neurips_institutions",
        "neurips_decision",
        "neurips_event_type",
        "openreview_url",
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
        "arxiv_abstract",
        "arxiv_primary_category",
        "arxiv_categories",
        "arxiv_doi",
        "arxiv_journal_ref",
        "arxiv_comment",
    ]

    # New: batch write every 500 events
    BATCH_SAVE_INTERVAL = 500
    wrote_header = False
    batch_rows: List[Dict[str, Any]] = []

    # Progress counters
    total_events = len(events)
    title_match_count = 0
    author_match_count = 0
    total_matched = 0
    start_time = None
    print(f"Processing {total_events} events...")

    for idx, item in enumerate(events, 1):
        if start_time is None:
            start_time = time.time()
        n = extract_neurips_fields(item)

        # Query arXiv for this title
        arxiv_meta: Dict[str, Any] = {}
        try:
            entry = arxiv_query_first_entry_by_title(n["title"])
            if entry is not None:
                arxiv_meta = parse_arxiv_entry(entry)
        except requests.HTTPError as e:
            # Network or API error; continue
            arxiv_meta = {}
        except Exception:
            arxiv_meta = {}

        matched, rule = decide_match(n["title"], n["first_author"], arxiv_meta)
        meta_for_row = arxiv_meta if matched else {}

        if matched:
            total_matched += 1
            if rule == "title":
                title_match_count += 1
            elif rule == "author":
                author_match_count += 1

        row = {
            "neurips_uid": n["uid"],
            "neurips_title": n["title"],
            "neurips_first_author": n["first_author"],
            "neurips_authors": n["authors_str"],
            "neurips_institutions": n["institutions_str"],
            "neurips_decision": n["decision"],
            "neurips_event_type": n["event_type"],
            "openreview_url": n["openreview_url"],
            "arxiv_matched": str(bool(matched)).lower(),
            "arxiv_match_rule": rule,
            "arxiv_id": meta_for_row.get("arxiv_id", ""),
            "arxiv_versioned_id": meta_for_row.get("arxiv_versioned_id", ""),
            "arxiv_abs_url": meta_for_row.get("arxiv_abs_url", ""),
            "arxiv_pdf_url": meta_for_row.get("arxiv_pdf_url", ""),
            "arxiv_title": meta_for_row.get("arxiv_title", ""),
            "arxiv_authors": meta_for_row.get("arxiv_authors", ""),
            "arxiv_author_affiliations": meta_for_row.get("arxiv_author_affiliations", ""),
            "arxiv_published": meta_for_row.get("arxiv_published", ""),
            "arxiv_updated": meta_for_row.get("arxiv_updated", ""),
            "arxiv_abstract": meta_for_row.get("arxiv_abstract", ""),
            "arxiv_primary_category": meta_for_row.get("arxiv_primary_category", ""),
            "arxiv_categories": meta_for_row.get("arxiv_categories", ""),
            "arxiv_doi": meta_for_row.get("arxiv_doi", ""),
            "arxiv_journal_ref": meta_for_row.get("arxiv_journal_ref", ""),
            "arxiv_comment": meta_for_row.get("arxiv_comment", ""),
        }
        batch_rows.append(row)

        # Progress line with ETA
        elapsed = time.time() - start_time if start_time else 0.0
        avg = elapsed / idx if idx else 0.0
        remaining = total_events - idx
        eta = remaining * avg
        sys.stdout.write(
            f"\r[{idx}/{total_events}] matched={total_matched} "
            f"(title={title_match_count}, author={author_match_count}) "
            f"ETA {int(eta)}s"
        )
        sys.stdout.flush()

        if idx % BATCH_SAVE_INTERVAL == 0:
            mode = "a" if wrote_header else "w"
            with open(args.output, mode, newline="", encoding="utf-8") as csvfile:
                writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
                if not wrote_header:
                    writer.writeheader()
                    wrote_header = True
                writer.writerows(batch_rows)
            batch_rows.clear()

        # Be nice to arXiv
        time.sleep(max(0.0, args.sleep))

    # Write any remaining rows (<500 tail)
    if batch_rows:
        mode = "a" if wrote_header else "w"
        with open(args.output, mode, newline="", encoding="utf-8") as csvfile:
            writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
            if not wrote_header:
                writer.writeheader()
                wrote_header = True
            writer.writerows(batch_rows)
        batch_rows.clear()

    # Finish progress line
    sys.stdout.write("\n")
    print(
        f"Done. Wrote {len(events)} rows to {args.output} | "
        f"matched={total_matched} (title={title_match_count}, author={author_match_count})"
    )


if __name__ == "__main__":
    main()
