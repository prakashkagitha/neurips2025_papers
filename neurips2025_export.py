#!/usr/bin/env python3
"""Export NeurIPS accepted submissions from OpenReview and compute summary stats."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import statistics
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import openreview

VENUE_ID = "NeurIPS.cc/2025/Conference"
BASEURL = "https://api2.openreview.net"


def _first_value(block: Dict[str, Any], key: str) -> Optional[Any]:
    if key not in block:
        return None
    val = block[key]
    if isinstance(val, dict) and "value" in val:
        return val["value"]
    return val


def _safe_list(val: Any) -> List[str]:
    if isinstance(val, list):
        return [str(x) for x in val]
    if val is None:
        return []
    return [str(val)]


def _numeric_value(raw: Any) -> Optional[float]:
    if raw is None:
        return None
    if isinstance(raw, dict):
        return _numeric_value(raw.get("value"))
    if isinstance(raw, (int, float)):
        return float(raw)
    if isinstance(raw, str):
        stripped = raw.strip()
        if not stripped:
            return None
        token = stripped.split()[0]
        token = token.split(":")[0]
        try:
            return float(token)
        except ValueError:
            return None
    return None


def _normalize_affiliation(name: str) -> str:
    cleaned = "".join(ch.lower() if ch.isalnum() or ch.isspace() else " " for ch in name)
    tokens = [tok for tok in cleaned.split() if tok not in {"the", "of", "univ", "inc", "ltd"}]
    if not tokens:
        tokens = cleaned.split()
    return " ".join(tokens).strip()


def _dedupe_affiliation(name: str) -> str:
    parts = [part.strip() for part in name.split(",")]
    seen: List[str] = []
    for part in parts:
        if part and part not in seen:
            seen.append(part)
    return ", ".join(seen) if seen else name.strip()


def _most_recent_institution(profile: openreview.openreview.Profile) -> Optional[str]:
    history = profile.content.get("history") or []
    best = None
    best_end = -math.inf
    for entry in history:
        institution = entry.get("institution")
        if not isinstance(institution, dict):
            continue
        name = institution.get("name")
        if not name:
            continue
        end_year = entry.get("end") or entry.get("start") or 0
        if isinstance(end_year, str):
            try:
                end_year = int(end_year)
            except ValueError:
                end_year = 0
        if end_year is None:
            end_year = 0
        if isinstance(end_year, (int, float)) and math.isnan(end_year):
            end_year = 0
        if not isinstance(end_year, (int, float)):
            end_year = 0
        if end_year >= best_end:
            best = name
            best_end = end_year
    return best


def batched(iterable: Sequence[str], size: int) -> Iterable[List[str]]:
    for i in range(0, len(iterable), size):
        chunk = [item for item in iterable[i : i + size] if item]
        if chunk:
            yield chunk


@dataclass
class ReviewAggregate:
    ratings: List[float]
    confidences: List[float]

    @property
    def rating_mean(self) -> Optional[float]:
        return statistics.fmean(self.ratings) if self.ratings else None

    @property
    def confidence_mean(self) -> Optional[float]:
        return statistics.fmean(self.confidences) if self.confidences else None


def collect_affiliations(
    client: openreview.api.OpenReviewClient,
    author_ids: Sequence[str],
    sleep_sec: float = 0.5,
) -> Dict[str, Optional[str]]:
    resolved: Dict[str, Optional[str]] = {}
    unique_ids = sorted({aid for aid in author_ids if aid and aid.startswith("~")})
    for chunk in batched(unique_ids, 50):
        while True:
            try:
                profiles = client.search_profiles(ids=chunk)
                break
            except openreview.OpenReviewException as exc:
                message = str(exc).lower()
                if "too many requests" in message or "rate" in message:
                    time.sleep(3.0)
                    continue
                raise
        time.sleep(sleep_sec)
        found: Dict[str, openreview.openreview.Profile] = {profile.id: profile for profile in profiles}
        for aid in chunk:
            profile = found.get(aid)
            if not profile:
                resolved[aid] = None
                continue
            inst = _most_recent_institution(profile)
            if inst:
                inst = _dedupe_affiliation(inst)
            resolved[aid] = inst
    return resolved


def normalize_decision_label(raw: Optional[str]) -> Optional[str]:
    if raw is None:
        return None
    if isinstance(raw, dict) and "value" in raw:
        raw = raw["value"]
    lowered = str(raw).lower().strip()
    if not lowered:
        return None
    if "poster" in lowered:
        return "poster"
    if "spotlight" in lowered:
        return "spotlight"
    if "oral" in lowered:
        return "oral"
    if "accept" in lowered:
        return "accept"
    return None


def aggregate_keywords(keyword_lists: List[List[str]]) -> Counter:
    counter: Counter = Counter()
    for kw_list in keyword_lists:
        for kw in kw_list:
            counter[kw.lower()] += 1
    return counter


def aggregate_primary_areas(areas: List[str]) -> Counter:
    counter: Counter = Counter()
    for area in areas:
        if area:
            counter[area.lower()] += 1
    return counter


def aggregate_affiliations(all_affiliations: List[List[str]]) -> Tuple[Counter, Dict[str, str]]:
    counter: Counter = Counter()
    canonical: Dict[str, str] = {}
    for aff_list in all_affiliations:
        for aff in aff_list:
            if not aff:
                continue
            norm = _normalize_affiliation(aff)
            if not norm:
                continue
            if norm not in canonical:
                canonical[norm] = aff
            counter[norm] += 1
    return counter, canonical


def aggregate_author_counts(author_lists: List[List[str]]) -> Counter:
    counter: Counter = Counter()
    for authors in author_lists:
        for author in authors:
            counter[author] += 1
    return counter


def write_csv(path: str, rows: List[Dict[str, Any]], fieldnames: Sequence[str]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_jsonl(path: str, records: Iterable[Dict[str, Any]]) -> None:
    with open(path, "w", encoding="utf-8") as handle:
        for obj in records:
            handle.write(json.dumps(obj, ensure_ascii=False) + "\n")


def write_json(path: str, obj: Dict[str, Any]) -> None:
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(obj, handle, ensure_ascii=False, indent=2)


def main() -> None:
    parser = argparse.ArgumentParser(description="Export NeurIPS 2025 accepted papers with review analytics")
    parser.add_argument("--baseurl", default=BASEURL)
    parser.add_argument("--venue_id", default=VENUE_ID)
    parser.add_argument("--submission_invitation", default=f"{VENUE_ID}/-/Submission")
    parser.add_argument("--decision_invitation", default=f"{VENUE_ID}/-/Decision")
    parser.add_argument("--review_invitation", default=f"{VENUE_ID}/-/Official_Review")
    parser.add_argument("--meta_invitation", default=f"{VENUE_ID}/-/Meta_Review")
    parser.add_argument("--out_csv", default="neurips2025_accepted.csv")
    parser.add_argument("--out_jsonl", default="neurips2025_accepted.jsonl")
    parser.add_argument("--analysis_json", default="neurips2025_accepted_analysis.json")
    parser.add_argument("--analysis_txt", default="neurips2025_accepted_summary.txt")
    parser.add_argument("--limit", type=int, help="Optional cap on number of submissions for debugging")
    parser.add_argument("--username", default=os.getenv("OPENREVIEW_USERNAME"))
    parser.add_argument("--password", default=os.getenv("OPENREVIEW_PASSWORD"))
    parser.add_argument("--token", default=os.getenv("OPENREVIEW_TOKEN"))
    args = parser.parse_args()

    use_api2 = "api2" in args.baseurl
    if use_api2:
        if args.token:
            client = openreview.api.OpenReviewClient(baseurl=args.baseurl, token=args.token)
        else:
            client = openreview.api.OpenReviewClient(
                baseurl=args.baseurl,
                username=args.username,
                password=args.password,
            )
    else:
        client = openreview.Client(
            baseurl=args.baseurl,
            username=args.username,
            password=args.password,
        )

    submissions = client.get_all_notes(invitation=args.submission_invitation, details="replies")
    if args.limit:
        submissions = submissions[: args.limit]

    # Filter accepted papers
    accepted_notes = []
    for note in submissions:
        venue = _first_value(note.content or {}, "venue")
        label = normalize_decision_label(venue)
        if label in {"poster", "spotlight", "oral", "accept"}:
            accepted_notes.append((note, label))

    all_author_ids: List[str] = []
    for note, _label in accepted_notes:
        all_author_ids.extend(_safe_list(_first_value(note.content or {}, "authorids")))
    affiliation_map = collect_affiliations(client, all_author_ids)

    csv_rows: List[Dict[str, Any]] = []
    jsonl_rows: List[Dict[str, Any]] = []

    keyword_lists: List[List[str]] = []
    primary_areas: List[str] = []
    affiliation_lists: List[List[str]] = []
    author_lists: List[List[str]] = []
    first_authors: List[str] = []

    decision_counts = Counter()
    rating_values: List[float] = []
    confidence_values: List[float] = []
    rating_by_decision: Dict[str, List[float]] = defaultdict(list)
    confidence_by_decision: Dict[str, List[float]] = defaultdict(list)

    for note, label in accepted_notes:
        content = note.content or {}
        replies = note.details.get("replies", []) if note.details else []
        decision_note: Optional[Dict[str, Any]] = None
        meta_note: Optional[Dict[str, Any]] = None
        review_ratings: List[float] = []
        review_confidences: List[float] = []

        for reply in replies:
            invitations = reply.get("invitations") or []
            content_block = reply.get("content") or {}
            if any("Decision" in inv for inv in invitations):
                decision_note = content_block
            elif any("Meta_Review" in inv for inv in invitations):
                meta_note = content_block
            elif any("Official_Review" in inv for inv in invitations):
                rating = _numeric_value(_first_value(content_block, "rating"))
                confidence = _numeric_value(_first_value(content_block, "confidence"))
                if rating is not None:
                    review_ratings.append(rating)
                if confidence is not None:
                    review_confidences.append(confidence)

        reviews = ReviewAggregate(review_ratings, review_confidences)
        meta = meta_note or {}
        decisions_forum = decision_note or {}

        authors = _safe_list(_first_value(content, "authors"))
        authorids = _safe_list(_first_value(content, "authorids"))
        affiliations: List[str] = []
        for aid in authorids:
            inst = affiliation_map.get(aid)
            if inst:
                affiliations.append(inst)
        unique_affiliations = list(dict.fromkeys(affiliations))

        keyword_list = _safe_list(_first_value(content, "keywords"))
        keyword_lists.append(keyword_list)
        primary_area = _first_value(content, "primary_area") or ""
        primary_areas.append(str(primary_area) if primary_area else "")
        affiliation_lists.append(unique_affiliations)
        author_lists.append(authors)
        if authors:
            first_authors.append(authors[0])

        avg_rating = reviews.rating_mean
        avg_conf = reviews.confidence_mean
        if reviews.ratings:
            rating_values.extend(reviews.ratings)
            rating_by_decision[label].extend(reviews.ratings)
        if reviews.confidences:
            confidence_values.extend(reviews.confidences)
            confidence_by_decision[label].extend(reviews.confidences)

        decision_counts[label] += 1

        pdf_url = f"https://openreview.net/pdf?id={note.id}"
        forum_url = f"https://openreview.net/forum?id={note.id}"
        supp_url = _first_value(content, "supplementary_material") or _first_value(content, "supplementary")
        if isinstance(supp_url, dict):
            supp_url = supp_url.get("value")

        csv_rows.append(
            {
                "submission_number": note.number,
                "note_id": note.id,
                "title": _first_value(content, "title") or "",
                "decision": label,
                "decision_raw": decisions_forum.get("decision") or "",
                "primary_area": primary_area or "",
                "keywords": "; ".join(keyword_list),
                "authors": "; ".join(authors),
                "author_ids": "; ".join(authorids),
                "affiliations": "; ".join(unique_affiliations),
                "avg_rating": f"{avg_rating:.3f}" if avg_rating is not None else "",
                "ratings_count": len(reviews.ratings),
                "avg_confidence": f"{avg_conf:.3f}" if avg_conf is not None else "",
                "confidence_count": len(reviews.confidences),
                "meta_recommendation": _first_value(meta, "recommendation") or "",
                "tldr": _first_value(content, "TLDR")
                or _first_value(content, "tl;dr")
                or _first_value(content, "TL;DR")
                or "",
                "abstract": _first_value(content, "abstract") or "",
                "openreview_url": forum_url,
                "pdf_url": pdf_url,
                "supplementary_url": supp_url or "",
            }
        )

        jsonl_rows.append(
            {
                "note_id": note.id,
                "submission_number": note.number,
                "title": _first_value(content, "title") or "",
                "decision": label,
                "decision_note": decisions_forum,
                "primary_area": primary_area or "",
                "keywords": keyword_list,
                "authors": authors,
                "author_ids": authorids,
                "affiliations": unique_affiliations,
                "review_ratings": reviews.ratings,
                "review_confidences": reviews.confidences,
                "avg_rating": avg_rating,
                "avg_confidence": avg_conf,
                "meta_review": meta,
                "tldr": _first_value(content, "TLDR")
                or _first_value(content, "tl;dr")
                or _first_value(content, "TL;DR")
                or "",
                "abstract": _first_value(content, "abstract") or "",
                "openreview_url": forum_url,
                "pdf_url": pdf_url,
                "supplementary_url": supp_url or "",
            }
        )

    write_csv(
        args.out_csv,
        csv_rows,
        [
            "submission_number",
            "note_id",
            "title",
            "decision",
            "decision_raw",
            "primary_area",
            "keywords",
            "authors",
            "author_ids",
            "affiliations",
            "avg_rating",
            "ratings_count",
            "avg_confidence",
            "confidence_count",
            "meta_recommendation",
            "tldr",
            "abstract",
            "openreview_url",
            "pdf_url",
            "supplementary_url",
        ],
    )

    write_jsonl(args.out_jsonl, jsonl_rows)

    keyword_counter = aggregate_keywords(keyword_lists)
    primary_counter = aggregate_primary_areas(primary_areas)
    aff_counter, canonical_affs = aggregate_affiliations(affiliation_lists)
    author_counter = aggregate_author_counts(author_lists)
    first_author_counter = Counter(first_authors)

    def summarize_distribution(values: List[float]) -> Dict[str, Any]:
        if not values:
            return {}
        return {
            "count": len(values),
            "mean": statistics.fmean(values),
            "median": statistics.median(values),
            "stdev": statistics.pstdev(values),
            "min": min(values),
            "max": max(values),
            "histogram": Counter(round(v, 1) for v in values),
        }

    analysis = {
        "generated_at": time.time(),
        "total_accepted": len(accepted_notes),
        "decision_counts": dict(decision_counts),
        "ratings_all": summarize_distribution(rating_values),
        "confidence_all": summarize_distribution(confidence_values),
        "ratings_by_decision": {k: summarize_distribution(v) for k, v in rating_by_decision.items()},
        "confidence_by_decision": {k: summarize_distribution(v) for k, v in confidence_by_decision.items()},
        "top_affiliations": [
            {"affiliation": canonical_affs[norm], "count": count}
            for norm, count in aff_counter.most_common(50)
        ],
        "top_authors": author_counter.most_common(50),
        "top_first_authors": first_author_counter.most_common(50),
        "top_keywords": keyword_counter.most_common(50),
        "top_primary_areas": primary_counter.most_common(50),
    }

    write_json(args.analysis_json, analysis)

    summary_lines = [
        f"Total accepted papers: {analysis['total_accepted']}",
        "Decision breakdown:",
    ]
    for decision, count in decision_counts.most_common():
        summary_lines.append(f"  - {decision}: {count}")
    if rating_values:
        summary_lines.extend(
            [
                f"Overall mean rating: {analysis['ratings_all']['mean']:.2f}",
                f"Overall mean confidence: {analysis['confidence_all']['mean']:.2f}",
            ]
        )
    summary_lines.append("Top affiliations:")
    for item in analysis["top_affiliations"][:15]:
        summary_lines.append(f"  - {item['affiliation']}: {item['count']}")
    summary_lines.append("Top authors by accepted papers:")
    for author, count in analysis["top_authors"][:15]:
        summary_lines.append(f"  - {author}: {count}")
    summary_lines.append("Top primary areas:")
    for area, count in analysis["top_primary_areas"][:10]:
        summary_lines.append(f"  - {area}: {count}")

    with open(args.analysis_txt, "w", encoding="utf-8") as handle:
        handle.write("\n".join(summary_lines) + "\n")

    print(f"Exported {len(accepted_notes)} accepted submissions to {args.out_csv} and {args.out_jsonl}")
    print(f"Wrote analytics to {args.analysis_json} and {args.analysis_txt}")


if __name__ == "__main__":
    main()
