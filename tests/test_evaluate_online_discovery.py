import asyncio
import json
import runpy
import sys
from pathlib import Path

import httpx
import pytest

from module_agent.code.application.scoring import RepositoryScoringService
from module_agent.code.domain.repository import RepositoryCandidate


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "evaluate_online_discovery.py"


def test_offline_validate_checks_the_full_holdout_without_network(
    monkeypatch, capsys
) -> None:
    def fail_if_online(*args, **kwargs):
        pytest.fail("offline validation created an HTTP client")

    monkeypatch.setattr(httpx, "AsyncClient", fail_if_online)
    monkeypatch.setattr(sys, "argv", [str(SCRIPT), "--offline-validate", "--limit", "1"])
    monkeypatch.chdir(ROOT.parent)

    runpy.run_path(str(SCRIPT), run_name="__main__")

    assert json.loads(capsys.readouterr().out) == {
        "mode": "offline-validate",
        "paper_cases": 20,
        "positive_cases": 16,
        "negative_cases": 4,
    }
    holdout = json.loads((ROOT / "eval" / "holdout-papers.json").read_text(encoding="utf-8"))
    fixed = json.loads((ROOT / "eval" / "repository-matches.json").read_text(encoding="utf-8"))
    assert {row["title"].casefold() for row in holdout}.isdisjoint(
        row["paper"]["title"].casefold() for row in fixed
    )


@pytest.mark.parametrize(
    "bad_fields",
    [
        {"expected_repository": "https://github.com/team/code"},
        {"arxiv_id": None, "landing_page_url": None},
        {"doi": "invalid"},
    ],
)
def test_offline_validate_rejects_an_invalid_dataset(tmp_path, capsys, bad_fields) -> None:
    main = runpy.run_path(str(SCRIPT))["main"]
    dataset = tmp_path / "papers.json"
    paper = {
        "title": "Example",
        "authors": ["Alice Chen"],
        "doi": "10.1000/example",
        "arxiv_id": "2501.00001",
        "expected_repository": None,
    }
    dataset.write_text(json.dumps([paper | bad_fields]), encoding="utf-8")

    with pytest.raises(SystemExit) as exc:
        main(["--offline-validate", "--dataset", str(dataset)])

    assert exc.value.code == 2
    assert "Invalid holdout dataset" in capsys.readouterr().err


def test_metrics_distinguish_recall_recommendations_abstentions_and_errors(tmp_path) -> None:
    harness = runpy.run_path(str(SCRIPT))
    dataset = tmp_path / "papers.json"
    dataset.write_text(
        json.dumps(
            [
                {
                    "title": f"Example method {index}",
                    "authors": ["Alice Chen"],
                    "doi": f"10.1000/example{index}",
                    "arxiv_id": f"2501.{index:05}",
                    "expected_repository": label,
                }
                for index, label in enumerate(
                    ["Team/Right", "team/weak", None, "team/error"], start=1
                )
            ]
        ),
        encoding="utf-8",
    )

    class TestSearcher:
        async def search(self, paper, *, limit):
            assert limit == 10
            assert "expected_repository" not in paper.model_dump()
            if paper.paper_id == 4:
                raise httpx.ConnectError("GitHub unavailable")
            full_name = {1: "team/right", 2: "team/weak", 3: "team/wrong"}[paper.paper_id]
            description = paper.title if paper.paper_id == 2 else f"{paper.title} {paper.doi}"
            return [
                RepositoryCandidate.model_validate(
                    {
                        "full_name": full_name,
                        "repository_url": f"https://github.com/{full_name}",
                        "owner_login": "team",
                        "description": description,
                    }
                )
            ]

    summary = asyncio.run(
        harness["evaluate"](
            harness["load_holdout"](dataset),
            TestSearcher(),
            RepositoryScoringService(),
            k=5,
            threshold=0.7,
            search_limit=10,
        )
    )

    assert summary["recall_at_k"] == 0.6667
    assert summary["recommendation_precision"] == 0.5
    assert summary["abstention_rate"] == 0.25
    assert summary["discovery_errors"] == 1
    assert summary["cases"][-1]["error"] == "GitHub unavailable"
    assert summary["p95_latency_ms"] == max(case["latency_ms"] for case in summary["cases"])


def test_agent_evaluation_uses_verified_decision_even_below_old_threshold():
    from module_agent.code.application.discovery import RepositoryDiscoveryResult
    from module_agent.code.domain.artifact import DiscoveryAudit

    harness = runpy.run_path(str(SCRIPT))
    papers = harness["load_holdout"](harness["HOLDOUT"])[:2]
    papers[0].expected_repository = "team/right"
    papers[0].objective = "Run the published training script"
    candidate = RepositoryCandidate(
        full_name="team/right", owner_login="team",
        repository_url="https://github.com/team/right", confidence=0.35,
    )

    class FakeAgent:
        async def discover(self, paper, limit, *, code_requirements=None):
            assert "expected_repository" not in paper.model_dump()
            assert code_requirements == papers[paper.paper_id-1].objective
            selected = paper.paper_id == 1
            return RepositoryDiscoveryResult(
                scored_candidates=[candidate], trusted_candidates=[candidate] if selected else [],
                best_candidate=candidate, trusted_found=selected,
                audit=DiscoveryAudit(decision="recommend" if selected else "incomplete",
                                     events=[], issues=[] if selected else ["github:ReadTimeout"]),
            )

    result = asyncio.run(harness["evaluate"](
        papers, None, RepositoryScoringService(), k=5, threshold=0.7, search_limit=10, agent=FakeAgent(),
    ))
    assert result["correct_recommendations"] == 1
    assert result["discovery_errors"] == 1
    assert result["abstentions"] == 0
