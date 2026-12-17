"""Unified offline verification runner for repository matching quality splits."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Any

from pydantic import HttpUrl

from module_agent.code.application.scoring import RepositoryScoringService
from module_agent.code.domain.repository import (
    RepositoryCandidate,
    RepositoryEvidence,
    RepositoryEvidenceType,
    RepositoryOrigin,
)
from module_agent.code.domain.request import CodePaperInput

THRESHOLD = 0.7
ROOT = Path(__file__).resolve().parents[2]
SPLITS = {
    "original_16": ROOT / "eval" / "repository-matches.json",
    "stress_28": ROOT / "eval" / "repo_quality" / "stress_cases.json",
    "independent_12": ROOT / "eval" / "repo_quality" / "independent_cases.json",
}


def build_candidate(row: dict[str, Any]) -> RepositoryCandidate:
    """Construct a domain RepositoryCandidate from a frozen offline fixture row."""
    full_name = row["full_name"]
    evidence: list[RepositoryEvidence] = []
    if mention_url := row.get("mention_url"):
        evidence.append(
            RepositoryEvidence(
                evidence_type=RepositoryEvidenceType.PAPER_URL,
                description="Candidate appeared as a link in the paper or its publisher page",
                source_url=mention_url,
                weight=0.95,
            )
        )
    if impl_source_url := row.get("impl_source_url"):
        evidence.append(
            RepositoryEvidence(
                evidence_type=RepositoryEvidenceType.IMPLEMENTATION_URL,
                description="Candidate appeared as a declared implementation URL in paper document",
                source_url=impl_source_url,
                weight=0.95,
            )
        )
    return RepositoryCandidate(
        full_name=full_name,
        repository_url=HttpUrl(f"https://github.com/{full_name}"),
        owner_login=full_name.split("/", 1)[0],
        description=row.get("description"),
        topics=list(row.get("topics") or []),
        readme_text=row.get("readme_text"),
        archived=bool(row.get("archived", False)),
        evidence=evidence,
    )


def _rate(num: int, den: int) -> float | None:
    return round(num / den, 4) if den else None


def evaluate_split(name: str, path: Path) -> dict[str, Any]:
    """Evaluate Star baseline and production RepositoryScoringService on a split."""
    raw_bytes = path.read_bytes()
    dataset_sha256 = hashlib.sha256(raw_bytes).hexdigest()
    fixtures: list[dict[str, Any]] = json.loads(raw_bytes.decode("utf-8"))
    scorer = RepositoryScoringService()

    star_stats = {
        "correct_select": 0,
        "wrong_select": 0,
        "wrong_select_on_positive": 0,
        "wrong_select_on_negative": 0,
        "correct_abstain": 0,
        "wrong_abstain": 0,
    }
    scorer_stats = {
        "correct_select": 0,
        "wrong_select": 0,
        "wrong_select_on_positive": 0,
        "wrong_select_on_negative": 0,
        "correct_abstain": 0,
        "wrong_abstain": 0,
    }

    positive_cases = 0
    negative_cases = 0
    single_cand_pos = 0
    single_cand_neg = 0
    multi_cand_pos = 0
    multi_cand_neg = 0

    negative_pairs = 0
    false_attributions = 0
    order_invariant_cases = 0
    order_failures: list[str] = []
    provenance_counts: dict[str, int] = {}
    category_breakdown: dict[str, dict[str, int]] = {}
    cases_out: list[dict[str, Any]] = []

    for fixture in fixtures:
        paper = CodePaperInput.model_validate(fixture["paper"])
        raw_candidates = fixture["candidates"]
        expected = fixture["expected_repository"]
        labels = {row["full_name"]: row["label"] for row in raw_candidates}

        prov = fixture.get("provenance", "original_fixture")
        provenance_counts[prov] = provenance_counts.get(prov, 0) + 1
        category = fixture.get("category", "regression")
        cat_bucket = category_breakdown.setdefault(
            category,
            {
                "total": 0,
                "scorer_exact_match": 0,
                "star_exact_match": 0,
                "false_attributions": 0,
            },
        )
        cat_bucket["total"] += 1

        is_single = len(raw_candidates) == 1
        if expected is not None:
            positive_cases += 1
            if is_single:
                single_cand_pos += 1
            else:
                multi_cand_pos += 1
        else:
            negative_cases += 1
            if is_single:
                single_cand_neg += 1
            else:
                multi_cand_neg += 1

        naive_choice = (
            max(raw_candidates, key=lambda r: r.get("stars", 0))["full_name"]
            if raw_candidates
            else None
        )
        if expected is not None:
            if naive_choice == expected:
                star_stats["correct_select"] += 1
            elif naive_choice is None:
                star_stats["wrong_abstain"] += 1
            else:
                star_stats["wrong_select"] += 1
                star_stats["wrong_select_on_positive"] += 1
        else:
            if naive_choice is None:
                star_stats["correct_abstain"] += 1
            else:
                star_stats["wrong_select"] += 1
                star_stats["wrong_select_on_negative"] += 1

        domain_candidates = [build_candidate(row) for row in raw_candidates]
        scored = scorer.score_many(paper, domain_candidates)
        selected = (
            scored[0].full_name
            if scored and scored[0].confidence >= THRESHOLD
            else None
        )

        # Verify candidate order invariance under list reversal.
        reversed_scored = scorer.score_many(paper, list(reversed(domain_candidates)))
        forward_ranking = [(c.full_name, c.confidence, str(c.origin)) for c in scored]
        reverse_ranking = [
            (c.full_name, c.confidence, str(c.origin)) for c in reversed_scored
        ]
        is_order_invariant = forward_ranking == reverse_ranking
        if is_order_invariant:
            order_invariant_cases += 1
        else:
            order_failures.append(fixture["id"])

        if expected is not None:
            if selected == expected:
                scorer_stats["correct_select"] += 1
            elif selected is None:
                scorer_stats["wrong_abstain"] += 1
            else:
                scorer_stats["wrong_select"] += 1
                scorer_stats["wrong_select_on_positive"] += 1
        else:
            if selected is None:
                scorer_stats["correct_abstain"] += 1
            else:
                scorer_stats["wrong_select"] += 1
                scorer_stats["wrong_select_on_negative"] += 1

        if selected == expected:
            cat_bucket["scorer_exact_match"] += 1
        if naive_choice == expected:
            cat_bucket["star_exact_match"] += 1

        case_false_attr = 0
        for candidate in scored:
            if labels[candidate.full_name] != "official":
                negative_pairs += 1
                if candidate.origin in {
                    RepositoryOrigin.AUTHOR,
                    RepositoryOrigin.OFFICIAL,
                }:
                    false_attributions += 1
                    case_false_attr += 1
        cat_bucket["false_attributions"] += case_false_attr

        cases_out.append(
            {
                "id": fixture["id"],
                "category": category,
                "provenance": prov,
                "expected": expected,
                "naive_top_star": naive_choice,
                "scorer_selected": selected,
                "scorer_correct": selected == expected,
                "star_correct": naive_choice == expected,
                "order_invariant": is_order_invariant,
                "case_false_attributions": case_false_attr,
                "candidates": [
                    {
                        "repository": c.full_name,
                        "confidence": round(c.confidence, 4),
                        "origin": str(c.origin),
                        "label": labels[c.full_name],
                        "evidence_types": [str(e.evidence_type) for e in c.evidence],
                    }
                    for c in scored
                ],
            }
        )

    total = len(fixtures)
    scorer_exact = scorer_stats["correct_select"] + scorer_stats["correct_abstain"]
    star_exact = star_stats["correct_select"] + star_stats["correct_abstain"]

    return {
        "split": name,
        "dataset_path": str(path.relative_to(ROOT)),
        "dataset_sha256": dataset_sha256,
        "total_cases": total,
        "positive_cases": positive_cases,
        "negative_cases": negative_cases,
        "structure_breakdown": {
            "single_candidate_positive": single_cand_pos,
            "multi_candidate_positive": multi_cand_pos,
            "single_candidate_negative": single_cand_neg,
            "multi_candidate_negative": multi_cand_neg,
        },
        "provenance_counts": provenance_counts,
        "negative_candidate_pairs": negative_pairs,
        "false_author_or_official_attributions": false_attributions,
        "order_invariant_cases": f"{order_invariant_cases}/{total}",
        "order_invariance_failures": order_failures,
        "star_baseline": {
            **star_stats,
            "exact_match": f"{star_exact}/{total}",
            "exact_match_rate": _rate(star_exact, total),
            "positive_select_rate": _rate(star_stats["correct_select"], positive_cases),
            "negative_abstain_rate": _rate(star_stats["correct_abstain"], negative_cases),
        },
        "scorer": {
            **scorer_stats,
            "exact_match": f"{scorer_exact}/{total}",
            "exact_match_rate": _rate(scorer_exact, total),
            "positive_select_rate": _rate(scorer_stats["correct_select"], positive_cases),
            "negative_abstain_rate": _rate(scorer_stats["correct_abstain"], negative_cases),
            "false_attribution_rate": _rate(false_attributions, negative_pairs),
        },
        "category_breakdown": category_breakdown,
        "cases": cases_out,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=["baseline", "post_fix"], required=True)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    payload = {
        "phase": args.phase,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "confidence_threshold": THRESHOLD,
        "splits": {
            name: evaluate_split(name, path) for name, path in SPLITS.items()
        },
    }
    text = json.dumps(payload, ensure_ascii=False, indent=2)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
