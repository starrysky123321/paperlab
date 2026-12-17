import asyncio
from pathlib import Path

from module_agent.code.application.discovery import (
    RepositoryDiscoveryResult,
    discover_and_score_repositories,
)
from module_agent.code.application.harness import BoundedRepositoryEvidenceHarness
from module_agent.code.application.repository_agent import RepositoryAgent
from module_agent.code.application.scoring import RepositoryScoringService
from module_agent.code.domain.artifact import (
    CodeAvailabilityStatus,
    CodeArtifact,
    CodeArtifactOrigin,
    CodeArtifactStatus,
    RepositoryAbstentionReason,
)
from module_agent.code.domain.ports import (
    CodeWorkspace,
    RepositoryAnalyzer,
    RepositoryFetcher,
    RepositorySearcher,
    ReproductionBuilder,
    ReproductionPlanner,
    ReproductionCodeGenerator,
    WorkspaceBudgetGuard,
)
from module_agent.code.domain.request import CodeAgentRequest, CodePaperInput
from module_agent.code.domain.repository import (
    RepositoryCandidate,
    RepositoryOrigin,
)
from module_agent.shared.llm.call import capture_model_calls
from module_agent.shared.redaction import redact_sensitive_text


class _RepositoryFetchFailed(RuntimeError):
    """The fetcher could not produce a checkout for this candidate."""


class CodeAgent:
    """为选中论文获取可信仓库，或回退为复现计划。"""

    def __init__(
        self,
        *,
        searcher: RepositorySearcher,
        fetcher: RepositoryFetcher,
        planner: ReproductionPlanner,
        workspace: CodeWorkspace,
        analyzer: RepositoryAnalyzer | None = None,
        reproduction_builder: ReproductionBuilder | None = None,
        reproduction_code_generator: ReproductionCodeGenerator | None = None,
        scorer: RepositoryScoringService | None = None,
        confidence_threshold: float = 0.7,
        search_limit: int = 10,
        workspace_budget: WorkspaceBudgetGuard | None = None,
        max_concurrent_papers: int = 2,
        evidence_harness: BoundedRepositoryEvidenceHarness | None = None,
        repository_agent: RepositoryAgent | None = None,
    ) -> None:
        """注入仓库搜索、获取、规划和工作区能力。"""
        if confidence_threshold < 0 or confidence_threshold > 1:
            raise ValueError("confidence_threshold 必须在 0 到 1 之间")
        if search_limit <= 0:
            raise ValueError("search_limit 必须大于 0")
        if max_concurrent_papers < 1:
            raise ValueError("max_concurrent_papers 必须大于 0")
        if repository_agent is None and scorer is None:
            scorer = RepositoryScoringService()
        
        self.searcher = searcher  # 发现仓库候选。
        self.fetcher = fetcher  # 安全浅克隆可信仓库。
        self.planner = planner  # 无可信仓库时生成复现计划。
        self.workspace = workspace  # 分配隔离的本地目录。
        self.analyzer = analyzer  # 静态识别仓库依赖和入口。
        self.reproduction_builder = reproduction_builder  # 生成复现骨架。
        self.reproduction_code_generator = reproduction_code_generator
        self.scorer = scorer  # 根据证据计算候选可信度。
        self.confidence_threshold = confidence_threshold  # 最低可信门槛。
        self.search_limit = search_limit  # 每篇论文最多搜索数量。
        self.workspace_budget = workspace_budget
        self.max_concurrent_papers = max_concurrent_papers
        self.evidence_harness = evidence_harness
        self.repository_agent = repository_agent
    
    
    async def run(self, request: CodeAgentRequest) -> list[CodeArtifact]:
        """并发处理请求中的所有已选论文。"""
        if request.workspace_limit_mb is not None:
            if self.workspace_budget is None:
                raise ValueError("Workspace budget enforcement is not configured")
            return await self.workspace_budget.run(
                request.literature_run_id,
                request.workspace_limit_mb,
                lambda: self._run_papers(request),
            )
        return await self._run_papers(request)

    async def _run_papers(self, request: CodeAgentRequest) -> list[CodeArtifact]:
        """Run all selected papers inside one shared workspace budget."""
        semaphore = asyncio.Semaphore(self.max_concurrent_papers)
        async def process(paper: CodePaperInput) -> CodeArtifact:
            async with semaphore:
                return await self._process_paper_safely(request, paper)

        artifacts = await asyncio.gather(
            *(
                process(paper)
                for paper in request.papers
            )
        )
        
        return list(artifacts)


    async def _build_reproduction_artifact(
        self,
        paper: CodePaperInput,
        code_requirements: str | None = None,
        *,
        literature_run_id: int | None = None,
        generate_code: bool = True,
    ) -> CodeArtifact:
        """生成没有可信仓库时的结构化复现产物。"""
        plan = await self.planner.plan(paper, code_requirements=code_requirements)

        local_path: str | None = None
        file_manifest: list[str] = []
        warnings = list(plan.warnings)
        implementation = None
        if generate_code and self.reproduction_code_generator is not None:
            try:
                implementation = (
                    await self.reproduction_code_generator.generate(
                        paper,
                        plan,
                        code_requirements=code_requirements,
                    )
                )
                warnings.extend(implementation.warnings)
            except Exception as exc:
                message = str(exc).strip() or type(exc).__name__
                warnings.append(
                    f"Candidate implementation generation failed: {message}"
                )
        if (
            generate_code
            and self.reproduction_builder is not None
            and literature_run_id is not None
        ):
            try:
                scaffold = await self.reproduction_builder.build(
                    self.workspace.reproduction_path(
                        literature_run_id,
                        paper.paper_id,
                    ),
                    paper,
                    plan,
                    implementation=implementation,
                )
                local_path = scaffold.local_path
                file_manifest = scaffold.files
                warnings.append(
                    "Generated files are an unverified reproduction scaffold, "
                    "not a completed implementation of the paper"
                )
            except Exception as exc:
                message = str(exc).strip() or type(exc).__name__
                warnings.append(
                    f"Reproduction scaffold generation failed: {message}"
                )
        
        return CodeArtifact(
            paper_id=paper.paper_id,
            origin=CodeArtifactOrigin.REPRODUCTION_PLAN,
            status=CodeArtifactStatus.REPRODUCTION_PLANNED,
            reproduction_plan=plan,
            implementation_generated=implementation is not None,
            local_path=local_path,
            file_manifest=file_manifest,
            code_availability=CodeAvailabilityStatus.NOT_FOUND,
            warnings=list(dict.fromkeys(warnings)),
        )
        
    async def _build_repository_artifact(
        self,
        *,
        literature_run_id: int,
        paper: CodePaperInput,
        candidate: RepositoryCandidate,
        code_requirements: str | None = None,
    ) -> CodeArtifact:
        """拉取可信仓库并转换为可追踪的代码产物。"""
        destination = self.workspace.repository_path(literature_run_id, paper.paper_id)
        try:
            checkout = await self.fetcher.fetch(candidate, destination)
        except Exception as exc:
            raise _RepositoryFetchFailed(str(exc).strip() or type(exc).__name__) from exc

        analysis = None
        warnings: list[str] = []
        if self.analyzer is not None:
            try:
                analysis = await self.analyzer.analyze(
                    Path(checkout.local_path),
                    paper,
                    code_requirements=code_requirements,
                )
                warnings.extend(analysis.warnings)
            except Exception as exc:
                message = str(exc).strip() or type(exc).__name__
                warnings.append(f"Repository analysis failed: {message}")
        
        if candidate.origin is RepositoryOrigin.OFFICIAL:
            artifact_origin = CodeArtifactOrigin.OFFICIAL
        elif candidate.origin is RepositoryOrigin.AUTHOR:
            artifact_origin = CodeArtifactOrigin.AUTHOR
        else:
            artifact_origin = CodeArtifactOrigin.THIRD_PARTY


        return CodeArtifact(
            paper_id=paper.paper_id,
            origin=artifact_origin,
            status=CodeArtifactStatus.REPOSITORY_READY,
            repository_url=checkout.repository_url,
            commit_sha=checkout.commit_sha,
            default_branch=candidate.default_branch,
            license_spdx=candidate.license_spdx,
            local_path=checkout.local_path,
            confidence=candidate.confidence,
            evidence=candidate.evidence,
            code_availability=(
                CodeAvailabilityStatus.OPEN_SOURCE
                if candidate.license_spdx
                else CodeAvailabilityStatus.SOURCE_AVAILABLE
            ),
            repository_analysis=analysis,
            warnings=warnings,
        )
        
    
    async def discover_repository(
        self, paper: CodePaperInput, code_requirements: str | None = None
    ) -> RepositoryDiscoveryResult:
        """仅查找并评估仓库，不下载源码或创建工作区。"""
        if self.repository_agent is not None:
            return await self.repository_agent.discover(
                paper, self.search_limit, code_requirements=code_requirements
            )
        assert self.scorer is not None
        return await discover_and_score_repositories(
            paper,
            searcher=self.searcher,
            scorer=self.scorer,
            confidence_threshold=self.confidence_threshold,
            search_limit=self.search_limit,
            evidence_harness=self.evidence_harness,
        )

    async def _process_paper(
        self,
        request: CodeAgentRequest,
        paper: CodePaperInput,
    ) -> CodeArtifact:
        """由配置的检索策略选择仓库。"""
        discovery = await self.discover_repository(paper, request.code_requirements)
        harness_trace = discovery.harness_trace
        best = discovery.best_candidate
        if best and (blocker := discovery.reproduction_blocker):
            return CodeArtifact(
                paper_id=paper.paper_id,
                origin=CodeArtifactOrigin(best.origin.value),
                status=CodeArtifactStatus.REPRODUCTION_BLOCKED,
                reproduction_blocker=blocker,
                repository_url=best.repository_url if discovery.trusted_found else None,
                best_candidate_url=best.repository_url,
                code_availability=CodeAvailabilityStatus.SOURCE_AVAILABLE
                if discovery.trusted_found
                else CodeAvailabilityStatus.UNKNOWN,
                evidence=best.evidence,
                discovery_audit=discovery.audit,
                abstention_reason=discovery.abstention_reason,
            )
        if discovery.audit and not discovery.trusted_found:
            incomplete = (
                discovery.abstention_reason
                == RepositoryAbstentionReason.DISCOVERY_INCOMPLETE
            )
            return CodeArtifact(
                paper_id=paper.paper_id,
                origin=CodeArtifactOrigin.UNKNOWN,
                status=CodeArtifactStatus.FAILED,
                best_candidate_url=best.repository_url if best else None,
                confidence=best.confidence if best else 0,
                evidence=best.evidence if best else [],
                discovery_audit=discovery.audit,
                abstention_reason=discovery.abstention_reason,
                error=(
                    "Repository discovery incomplete. Retry or review manually."
                    if incomplete
                    else discovery.audit.reason
                    or "Repository suitability unverified. Manual review required."
                ),
            )
        if not discovery.trusted_found or best is None:
            try:
                artifact = await self._build_reproduction_artifact(
                    paper,
                    request.code_requirements,
                    literature_run_id=request.literature_run_id,
                    generate_code=request.generate_reproduction_code,
                )
            except Exception as exc:
                artifact = CodeArtifact(
                    paper_id=paper.paper_id,
                    origin=CodeArtifactOrigin.UNKNOWN,
                    status=CodeArtifactStatus.FAILED,
                    error=redact_sensitive_text(str(exc).strip() or type(exc).__name__),
                )
            artifact.abstention_reason = (
                discovery.abstention_reason
                or RepositoryAbstentionReason.INSUFFICIENT_EVIDENCE
            )
            artifact.evidence_harness_trace = harness_trace
            artifact.warnings.append(
                f"insufficient_evidence: No repository candidate met the "
                f"confidence threshold ({self.confidence_threshold:g})"
            )
            if best is not None:
                artifact.best_candidate_url = best.repository_url
                artifact.confidence = best.confidence
                artifact.evidence = best.evidence
            return artifact

        fetch_warnings: list[str] = []
        for candidate in discovery.trusted_candidates:
            try:
                artifact = await self._build_repository_artifact(
                    literature_run_id=request.literature_run_id,
                    paper=paper,
                    candidate=candidate,
                    code_requirements=request.code_requirements,
                )
            except _RepositoryFetchFailed as exc:
                fetch_warnings.append(
                    f"fetch_failed: {candidate.repository_url} "
                    f"(confidence {candidate.confidence:g}): {exc}"
                )
                continue
            artifact.discovery_audit = discovery.audit
            artifact.warnings = [*fetch_warnings, *artifact.warnings]
            artifact.evidence_harness_trace = harness_trace
            return artifact

        return CodeArtifact(
            paper_id=paper.paper_id,
            origin=CodeArtifactOrigin.UNKNOWN,
            status=CodeArtifactStatus.FAILED,
            best_candidate_url=best.repository_url,
            confidence=best.confidence,
            evidence=best.evidence,
            abstention_reason=RepositoryAbstentionReason.FETCH_FAILED,
            evidence_harness_trace=harness_trace,
            discovery_audit=discovery.audit,
            warnings=fetch_warnings,
            error=f"fetch_failed: Git could not fetch any of "
            f"{len(fetch_warnings)} trusted repository candidate(s)",
        )


    async def _process_paper_safely(
        self,
        request: CodeAgentRequest,
        paper: CodePaperInput,
    ) -> CodeArtifact:
        """隔离单篇论文异常，避免影响同批其他论文。"""
        with capture_model_calls() as calls:
            try:
                artifact = await self._process_paper(request, paper)
            except Exception as exc:
                artifact = CodeArtifact(paper_id=paper.paper_id,origin=CodeArtifactOrigin.UNKNOWN,status=CodeArtifactStatus.FAILED,error=redact_sensitive_text(str(exc).strip() or type(exc).__name__))
            return artifact.model_copy(update={"llm_metrics":list(calls),"warnings":[redact_sensitive_text(warning) for warning in artifact.warnings]})
