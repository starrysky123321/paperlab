import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest

from module_agent.bootstrap.factories.code_agent import build_code_agent
from module_agent.code.adapters.github import GitHubRepositorySearcher
from module_agent.code.adapters.repository_web import Page, search_web
from module_agent.code.application.repository_agent import RepositoryAgent
from module_agent.code.application.scoring import RepositoryScoringService
from module_agent.code.domain.request import CodePaperInput, CodeAgentRequest
from module_agent.shared.config import app_settings

TITLE = "GloVe: Global Vectors for Word Representation"
NAME = "stanfordnlp/GloVe"
HOME = "https://nlp.stanford.edu/projects/glove/"
PAPER = CodePaperInput(
    paper_id=1,
    source="test",
    source_id="case",
    title=TITLE,
    authors=["Jeffrey Pennington"],
)
INSPECT = ("read_readme", NAME)


def submit(
    repo=NAME,
    source="s1",
    quote="our original source",
    ownership="official",
    kind="implementation",
    supports=True,
    blocker=None,
):
    return (
        "",
        json.dumps(
            dict(
                tool="submit_result",
                argument=repo,
                reason="Author release",
                assessment=dict(
                    ownership=ownership,
                    implementation_type=kind,
                    supports_requested_reproduction=supports,
                    execution_blocker=blocker,
                ),
                citations=[dict(source=source, quote=quote)],
            )
        ),
    )


SUBMIT = submit()
STOP = (
    "",
    '{"tool":"submit_result","argument":"","reason":"insufficient information"}',
)


def payload(name=NAME, home=HOME):
    return dict(
        full_name=name,
        html_url="https://github.com/" + name,
        owner={"login": name.split("/")[0]},
        homepage=home,
        description=TITLE,
    )


def run_case(
    *actions,
    turns=None,
    home=HOME,
    readme=TITLE,
    abstract=None,
    offline=False,
    initially_missing=False,
    requests=None,
    goal=None,
    private=False,
    missing=False,
    seconds=3,
):
    page = Page(home)
    page.feed(
        f'{TITLE} Jeffrey Pennington <a href="https://github.com/{NAME}">code</a>'
    )

    def handle(request):
        if requests is not None:
            requests.append(request.url.path)
        if offline:
            raise httpx.ConnectTimeout("do not expose")
        if request.url.path == "/search/repositories":
            assert "sort" not in request.url.params
            if initially_missing and not request.url.params["q"].startswith(
                "more results"
            ):
                return httpx.Response(
                    200, json={"items": [payload("mirror/copy", None)]}
                )
            return httpx.Response(
                200, json={"items": [payload("mirror/copy", None), payload(home=home)]}
            )
        if request.url.path.endswith("/readme"):
            return httpx.Response(200, text=readme)
        if request.url.path.endswith("/contents"):
            return httpx.Response(200, json=[{"name": "README.md"}, {"name": "data"}])
        if missing:
            return httpx.Response(404)
        return httpx.Response(200, json={**payload(home=home), "private": private})

    async def run():
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(handle), base_url="https://api.github.com"
        ) as client:
            decide = AsyncMock(
                side_effect=[
                    json.dumps({"tool": t, "argument": a}) if t else a
                    for t, a in actions
                ]
            )

            async def decide_and_record(system, ctx):
                if turns is not None:
                    turns.append(json.loads(ctx))
                return await decide(system, ctx)

            agent = RepositoryAgent(
                GitHubRepositorySearcher(client),
                decide_and_record,
                steps=len(actions),
                seconds=seconds,
                read_page=AsyncMock(return_value=page),
                search_web=AsyncMock(return_value=[home]),
            )
            return await agent.discover(
                PAPER.model_copy(update={"abstract": abstract}),
                10,
                code_requirements=goal,
            )

    return asyncio.run(run())


def test_no_rules_or_priority_override(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("Legacy scoring ran")

    monkeypatch.setattr(RepositoryScoringService, "score_many", forbidden)
    monkeypatch.setattr(GitHubRepositorySearcher, "search", forbidden)
    r = run_case(INSPECT, SUBMIT, readme="We publish our original source here.")
    assert r.trusted_found, r.audit
    assert r.scored_candidates[0].full_name == "mirror/copy"
    assert r.best_candidate.full_name == NAME
    assert r.best_candidate.evidence[0].description == "our original source"
    assert r.audit.reason == "Author release"
    assert r.audit.sources == ["https://github.com/" + NAME]


@pytest.mark.parametrize(
    "action",
    [
        submit(quote="invented statement"),
        submit(source="s44"),
        submit(repo="fake/fake"),
        submit(repo="mirror/copy"),
        submit(quote=""),
    ],
)
def test_forged_submission(action):
    r = run_case(INSPECT, action, readme="We publish our original source here.")
    assert not r.trusted_found
    assert r.audit.decision == "incomplete"


def test_feedback_and_correction():
    turns = []
    r = run_case(
        INSPECT,
        submit(quote="fake"),
        submit(quote="fake"),
        SUBMIT,
        turns=turns,
        readme="our original source",
    )
    assert "Quote missing" in turns[2]["feedback"]
    assert "Repeated" in turns[3]["feedback"]
    assert r.trusted_found


def test_explicit_abstention_and_failure_are_distinct():
    assert run_case(STOP).audit.decision == "review"
    r = run_case(STOP, offline=True)
    assert r.audit.decision == "review" and r.audit.issues == ["github:ConnectTimeout"]
    assert run_case(STOP, seconds=0).audit.decision == "incomplete"
    assert run_case(("", "invalid")).audit.decision == "incomplete"


def test_web_search_and_page_ids():
    turns = []
    r = run_case(
        ("read_webpage", "https://made.up"),
        ("search_web", "project homepage"),
        ("read_webpage", "p1"),
        STOP,
        turns=turns,
    )
    assert "page ID" in turns[1]["feedback"]
    assert TITLE in turns[3]["sources"]["s1"]["text"]
    assert not r.trusted_found


def test_cannot_use_paper_quote_for_unrelated_repo():
    r = run_case(INSPECT, SUBMIT, abstract="our original source")
    assert not r.trusted_found


def test_search_results(monkeypatch):
    monkeypatch.setattr(
        "module_agent.code.adapters.repository_web.download_text",
        AsyncMock(
            return_value='<a class="result__a" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fexample.org">project</a>'
        ),
    )
    assert asyncio.run(search_web("test")) == ["https://example.org"]


def test_factory_does_not_clone_or_generate_on_abstention(tmp_path):
    async def run():
        manager = MagicMock()
        create = AsyncMock(
            return_value=SimpleNamespace(
                usage=None,
                choices=[SimpleNamespace(message=SimpleNamespace(content=STOP[1]))],
            )
        )
        manager.get_client.return_value.chat.completions.create = create
        async with httpx.AsyncClient(
            base_url="https://api.github.com",
            transport=httpx.MockTransport(
                lambda r: httpx.Response(200, json={"items": []})
            ),
        ) as client:
            agent = build_code_agent(
                github_client=client,
                qwen_client_manager=manager,
                qwen_model="test",
                workspace_root=tmp_path,
                discovery_settings=app_settings.model_copy(
                    update={"code_repository_strategy": "agent"}
                ),
            )
            assert agent.scorer is None and agent.evidence_harness is None
            agent.fetcher = AsyncMock()
            (artifact,) = await agent.run(
                CodeAgentRequest(
                    literature_run_id=1,
                    papers=[PAPER],
                    code_requirements="Run the model on CPU",
                )
            )
            assert artifact.discovery_audit.decision == "review", artifact
            assert artifact.status == "failed"
            assert not agent.fetcher.mock_calls
            create.assert_awaited_once()
            ctx = json.loads(create.await_args.kwargs["messages"][1]["content"])
            assert ctx["code_requirements"] == "Run the model on CPU"

    asyncio.run(run())


def test_inspect_again_after_search_discovers_previously_unknown_repo():
    turns = []
    result = run_case(
        ("get_repo_info", NAME),
        ("search_github", "more results"),
        INSPECT,
        ("get_repo_info", NAME),
        SUBMIT,
        turns=turns,
        readme="our original source",
        initially_missing=True,
    )
    assert "s1" in turns[1]["sources"]
    assert turns[3]["sources"]["s1"]["repo"] == NAME.casefold()
    assert "Repeated" in turns[4]["feedback"]
    assert result.trusted_found


def test_direct_lookup_without_search_hit():
    requests = []
    result = run_case(
        INSPECT,
        SUBMIT,
        initially_missing=True,
        requests=requests,
        readme="our original source",
    )
    assert result.trusted_found
    assert requests == [
        "/search/repositories",
        f"/repos/{NAME}",
        f"/repos/{NAME}/readme",
        f"/repos/{NAME}/contents",
    ]


@pytest.mark.parametrize(
    "name",
    [
        "https://github.com/owner/repo",
        "owner/repo#main",
        "owner/repo?key=x",
        "owner/repo/path",
        "org/..",
        "org/%2Ftest",
        "name",
        "org/./repo",
    ],
)
def test_direct_lookup_rejects_urls_and_paths(name):
    requests = []
    r = run_case(("get_repo_info", name), STOP, requests=requests)
    assert not r.trusted_found
    assert requests == ["/search/repositories"]


@pytest.mark.parametrize("kw", [dict(private=True), dict(missing=True)])
def test_unavailable_repo_never_read_or_submitted(kw):
    requests = []
    r = run_case(INSPECT, SUBMIT, requests=requests, initially_missing=True, **kw)
    assert not r.trusted_found
    assert requests == ["/search/repositories", f"/repos/{NAME}"]


@pytest.mark.parametrize(
    "goal,supports",
    [("Run the original model", False), ("Locate the published data", True)],
)
def test_repository_suitability_is_separate_from_ownership(goal, supports):
    turns = []
    result = run_case(
        INSPECT,
        submit(
            quote="README.md, data", kind="supplementary_material", supports=supports
        ),
        goal=goal,
        turns=turns,
    )
    assert all(turn["code_requirements"] == goal for turn in turns)
    assert result.trusted_found is supports
    assert result.audit.assessed_repository == NAME
    assert result.audit.assessment.ownership == "official"
    assert result.audit.assessment.implementation_type == "supplementary_material"
    assert result.audit.assessment.supports_requested_reproduction is supports
    assert result.audit.sources == ["https://github.com/" + NAME]
    assert result.audit.decision == ("recommend" if supports else "review")


def test_third_party_implementation_not_official_even_if_usable():
    result = run_case(
        INSPECT, submit(ownership="third_party"), readme="our original source"
    )
    assert not result.trusted_found
    assert not result.trusted_candidates
    assert result.audit.assessment.ownership == "third_party"


def test_official_materials_keep_evidence_without_checkout(tmp_path):
    result = run_case(
        INSPECT,
        submit(quote="README.md, data", kind="supplementary_material", supports=False),
    )

    async def run():
        async with httpx.AsyncClient() as client:
            agent = build_code_agent(
                github_client=client,
                qwen_client_manager=MagicMock(),
                qwen_model="test",
                workspace_root=tmp_path,
            )
            agent.repository_agent = AsyncMock()
            agent.repository_agent.discover.return_value = result
            agent.fetcher = AsyncMock()
            agent.planner = AsyncMock()
            (artifact,) = await agent.run(
                CodeAgentRequest(
                    literature_run_id=1,
                    papers=[PAPER],
                    code_requirements="Run model inference",
                )
            )
            assert artifact.abstention_reason == "task_unsupported"
            assert artifact.repository_url is None
            assert artifact.best_candidate_url == result.best_candidate.repository_url
            assert (
                artifact.discovery_audit.assessment.supports_requested_reproduction
                is False
            )
            assert artifact.evidence == result.best_candidate.evidence
            agent.repository_agent.discover.assert_awaited_once_with(
                PAPER, agent.search_limit, code_requirements="Run model inference"
            )
            assert not agent.fetcher.mock_calls
            assert not agent.planner.mock_calls

    asyncio.run(run())


@pytest.mark.parametrize(
    "supports,blocker",
    [(False, None), (True, "需要额外的文本编码器权重，任务禁止下载。")],
)
def test_identified_implementation_survives_blocked_run(tmp_path, supports, blocker):
    from module_agent.code.domain.artifact import CodeArtifact
    from module_agent.validation.application.agent import ValidationAgent
    from module_agent.validation.domain.request import ValidationRequest
    from module_agent.workflow.report import render_verification_report_markdown

    result = run_case(
        INSPECT,
        submit(supports=supports, blocker=blocker),
        readme="our original source",
    )
    assert result.audit.decision == "recommend"
    assert result.trusted_found and result.trusted_candidates[0].full_name == NAME
    assert result.abstention_reason is None
    assert result.reproduction_blocker == (blocker or result.audit.reason)

    async def run():
        async with httpx.AsyncClient() as client:
            agent = build_code_agent(
                github_client=client,
                qwen_client_manager=MagicMock(),
                qwen_model="test",
                workspace_root=tmp_path,
            )
            agent.repository_agent = AsyncMock()
            agent.repository_agent.discover.return_value = result
            agent.fetcher = AsyncMock()
            agent.planner = AsyncMock()
            (artifact,) = await agent.run(
                CodeAgentRequest(literature_run_id=1, papers=[PAPER])
            )
            assert not agent.fetcher.mock_calls and not agent.planner.mock_calls
            artifact = CodeArtifact.model_validate_json(artifact.model_dump_json())
            assert artifact.status == "reproduction_blocked"
            assert artifact.origin == "official"
            assert str(artifact.repository_url) == "https://github.com/" + NAME
            assert artifact.reproduction_blocker == result.reproduction_blocker
            assert (
                not artifact.commit_sha
                and not artifact.local_path
                and not artifact.error
            )
            validator = ValidationAgent(AsyncMock(), sandbox_runner=AsyncMock())
            for mode in ("static", "sandbox"):
                request = ValidationRequest.model_validate(
                    dict(
                        literature_run_id=1, artifacts=[artifact], policy={"mode": mode}
                    )
                )
                (report,) = await validator.run(request)
                assert (
                    report.status == "partial" and report.checks[0].status == "skipped"
                )
                assert not report.code_executed
                markdown = render_verification_report_markdown(PAPER, artifact, report)
                assert (
                    "Recommended repository" in markdown
                    and str(artifact.repository_url) in markdown
                )
                assert (
                    "Reproduction blocked" in markdown
                    and "Pinned commit SHA**" not in markdown
                )
            assert not validator.static_validator.mock_calls
            assert not validator.sandbox_runner.mock_calls

    asyncio.run(run())


@pytest.mark.parametrize(
    "target,number,accepted",
    [
        ("/repositories/123", 123, True),
        ("/repositories/123", 999, False),
        ("https://example.org/repositories/123", 123, False),
        ("/repos/other/name", 123, False),
        (None, 123, False),
    ],
)
def test_moved_repository_needs_verified_github_id(target, number, accepted):
    visited = []

    def handle(request):
        visited.append(str(request.url))
        if request.url.path == "/repos/old/project" and target:
            return httpx.Response(301, headers={"Location": target})
        if request.url.path.endswith("/contents"):
            return httpx.Response(200, json=[])
        if request.url.path.endswith("/readme"):
            return httpx.Response(200, text="our original source")
        if request.url.path == "/search/repositories":
            return httpx.Response(200, json={"items": []})
        return httpx.Response(200, json={**payload(), "id": number})

    async def run():
        async with httpx.AsyncClient(
            base_url="https://api.github.com",
            follow_redirects=True,
            transport=httpx.MockTransport(handle),
        ) as client:
            decide = AsyncMock(
                side_effect=[
                    '{"tool":"get_repo_info","argument":"old/project"}',
                    SUBMIT[1],
                ]
            )
            result = await RepositoryAgent(
                GitHubRepositorySearcher(client), decide, steps=2
            ).discover(PAPER, 10)
            assert result.trusted_found is accepted
            if accepted:
                assert result.trusted_candidates[0].full_name == NAME
                assert f"redirect:old/project->{NAME}" in result.audit.events
            assert all(url.startswith("https://api.github.com/") for url in visited)

    asyncio.run(run())
