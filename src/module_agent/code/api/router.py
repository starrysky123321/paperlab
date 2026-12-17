from typing import Annotated, Literal

from fastapi import APIRouter, Depends, Path

from pydantic import BaseModel, Field

from module_agent.auth.api.dependencies import CurrentUser
from module_agent.code.application.agent import CodeAgent
from module_agent.code.domain.request import CodePaperInput, PaperMetadata
from module_agent.bootstrap.api_dependencies import (
    get_code_agent,
    get_code_run_service,
    get_module_workflow_service,
)
from module_agent.code.domain.artifact import CodeArtifact
from module_agent.workflow.service import ModuleWorkflowService
from module_agent.code.application.run import CodeRunService
from module_agent.code.domain import CodeRun


code_router = APIRouter(
    prefix="/code",
    tags=["code-agent"],
)


@code_router.get(
    "/runs/{run_id}/artifacts",
    response_model=list[CodeArtifact],
)
async def get_code_artifacts(
    run_id: Annotated[int, Path(gt=0)],
    workflow_service: Annotated[
        ModuleWorkflowService,
        Depends(get_module_workflow_service),
    ],
) -> list[CodeArtifact]:
    """获取对应记录。"""
    return await workflow_service.get_code_artifacts(run_id)


@code_router.get(
    "/executions/{execution_id}",
    response_model=CodeRun,
)
async def get_code_run(
    execution_id: Annotated[int, Path(gt=0)],
    service: Annotated[
        CodeRunService,
        Depends(get_code_run_service),
    ],
) -> CodeRun:
    """获取对应记录。"""
    return await service.get_run(execution_id)


@code_router.get(
    "/runs/{run_id}/executions",
    response_model=list[CodeRun],
)
async def list_code_runs(
    run_id: Annotated[int, Path(gt=0)],
    service: Annotated[
        CodeRunService,
        Depends(get_code_run_service),
    ],
) -> list[CodeRun]:
    """列出符合条件的记录。"""
    return await service.list_runs(run_id)


class DiscoveryPaper(PaperMetadata):
    # 单篇预览仅用请求内序号，不查询或写入论文表。
    paper_id: Literal[1] = 1
    title: str = Field(min_length=1, max_length=2000, pattern=r"\S")
    source: str = Field(default="manual", min_length=1, max_length=100)
    source_id: str = Field(default="preview", min_length=1, max_length=2048)
    method_profile: None = None


class DiscoveryPreview(BaseModel):
    repository_url: str | None
    candidates: list[str]
    reason: str
    sources: list[str]


@code_router.post("/discover")
async def preview_repository(
    paper: DiscoveryPaper,
    _user: CurrentUser,
    agent: Annotated[CodeAgent, Depends(get_code_agent)],
) -> DiscoveryPreview:
    """预览仓库匹配结果。证据不足或存在执行障碍时仅供人工核对。"""
    result = await agent.discover_repository(CodePaperInput(**paper.model_dump()))
    best = result.best_candidate
    blocker = result.reproduction_blocker
    recommended = best if result.trusted_found and not blocker else None
    audit = result.audit
    return DiscoveryPreview(
        repository_url=str(recommended.repository_url) if recommended else None,
        candidates=[str(item.repository_url) for item in result.scored_candidates[:10]],
        reason=blocker or (audit.reason if audit else ""),
        sources=audit.sources[:5] if audit else [],
    )
