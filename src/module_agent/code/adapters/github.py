import asyncio
import re
from typing import Any

import httpx
from pypdf.errors import PyPdfError

from module_agent.code.adapters.paper_links import PaperLinkRepositorySearcher
from module_agent.code.adapters.pdf_repository import (
    PdfRepositorySearcher, download, extract_pdf_links,
    get_github_repository,
)
from module_agent.code.domain.errors import (
    PdfDownloadError,
    PdfParseError,
    RepositoryEvidenceLookupError,
)
from module_agent.code.domain.repository import (
    RepositoryCandidate,
    RepositoryEvidence,
    RepositoryEvidenceType,
)
from module_agent.code.domain.request import CodePaperInput
from module_agent.code.domain.github_links import declared_implementation_links, valid_repository_name
from module_agent.shared.logging import logger


class GitHubRepositorySearcher:
    """搜索 GitHub，并加载评分所需的仓库元数据。"""

    def __init__(
        self,
        client: httpx.AsyncClient,
        *,
        token: str = "",
        api_version: str = "2022-11-28",
        pdf_max_bytes: int = 25 * 1024 * 1024,
        pdf_timeout_seconds: float = 30.0,
        pdf_parse_timeout_seconds: float = 15.0,
        pdf_max_pages: int = 200,
        pdf_parse_memory_bytes: int = 512 * 1024 * 1024,
        landing_page_max_bytes: int = 2 * 1024 * 1024,
    ) -> None:
        """保存 GitHub HTTP 客户端和鉴权配置。"""
        self.client = client
        self.token = token.strip()
        self.api_version = api_version.strip()
        self.pdf_max_bytes = pdf_max_bytes
        self.pdf_timeout_seconds = pdf_timeout_seconds
        self.pdf_parse_timeout_seconds = pdf_parse_timeout_seconds
        self.pdf_max_pages = pdf_max_pages
        self.pdf_parse_memory_bytes = pdf_parse_memory_bytes
        self.landing_page_max_bytes = landing_page_max_bytes
        if not self.api_version:
            raise ValueError("GitHub API version cannot be empty")
        if (
            self.pdf_max_bytes <= 0
            or self.pdf_timeout_seconds <= 0
            or self.pdf_parse_timeout_seconds <= 0
            or self.pdf_max_pages <= 0
            or self.pdf_parse_memory_bytes <= 0
            or self.landing_page_max_bytes <= 0
        ):
            raise ValueError("Repository discovery limits must be positive")

    async def search(
        self,
        paper: CodePaperInput,
        *,
        limit: int = 10,
    ) -> list[RepositoryCandidate]:
        """按论文标题搜索仓库，并为每个候选读取 README。"""
        if not 1 <= limit <= 100:
            raise ValueError("GitHub repository search limit must be between 1 and 100")

        # 1. 文档内优先：先查论文摘要声明、PDF 正文声明与论文页，避免被 GitHub 全站噪音淹没。
        candidates: list[RepositoryCandidate] = []
        has_declared_in_document = False
        for url in declared_implementation_links(paper.abstract or "")[:limit]:
            try:
                item = await get_github_repository(
                    self.client, url, headers=self._headers()
                )
                candidate = self._parse_candidate(item)
                if candidate is not None:
                    readme = await self._get_readme(candidate.full_name)
                    candidates.append(
                        candidate.model_copy(update={"readme_text": readme})
                    )
                    has_declared_in_document = True
            except httpx.HTTPError as exc:
                logger.warning(
                    "Declared repository lookup failed ({})", type(exc).__name__
                )

        if paper.pdf_url is not None:
            try:
                pdf_searcher = PdfRepositorySearcher(
                    self.client,
                    headers=self._headers(),
                    max_bytes=self.pdf_max_bytes,
                    timeout_seconds=self.pdf_timeout_seconds,
                    parse_timeout_seconds=self.pdf_parse_timeout_seconds,
                    max_pages=self.pdf_max_pages,
                    max_memory_bytes=self.pdf_parse_memory_bytes,
                )
                pdf_items = await pdf_searcher.search_github_links_with_declarations(
                    paper=paper,
                    limit=limit,
                )
            except (
                httpx.HTTPError,
                PdfDownloadError,
                PdfParseError,
                PyPdfError,
            ) as exc:
                logger.warning(
                    "PDF repository discovery failed for paper {} ({}): {}",
                    paper.source_id,
                    type(exc).__name__,
                    str(exc),
                )
                pdf_items = []

            parsed_pdf: list[tuple[RepositoryCandidate, bool]] = []
            for item, is_declared in pdf_items:
                candidate = self._parse_candidate(item)
                if candidate is not None:
                    parsed_pdf.append((candidate, is_declared))
            readmes = await self._fetch_readmes_concurrently(
                [candidate.full_name for candidate, _ in parsed_pdf]
            )
            for (candidate, is_declared), readme in zip(parsed_pdf, readmes, strict=True):
                if is_declared:
                    has_declared_in_document = True
                    direct_evidence = RepositoryEvidence.model_validate(
                        {
                            "evidence_type": RepositoryEvidenceType.IMPLEMENTATION_URL,
                            "description": "论文 PDF 正文明确声明此仓库为自身实现地址",
                            "weight": 0.95,
                            "source_url": paper.pdf_url,
                        }
                    )
                else:
                    direct_evidence = RepositoryEvidence.model_validate(
                        {
                            "evidence_type": RepositoryEvidenceType.PAPER_URL,
                            "description": "Repository URL found in paper PDF",
                            "weight": 0.10,
                            "source_url": paper.pdf_url,
                        }
                    )
                candidates.append(
                    candidate.model_copy(
                        update={
                            "readme_text": readme,
                            "evidence": [
                                *candidate.evidence,
                                direct_evidence,
                            ],
                        }
                    )
                )

        if paper.landing_page_url or paper.supplementary_urls:
            try:
                linked_repositories = await PaperLinkRepositorySearcher(
                    self.client,
                    headers=self._headers(),
                    max_bytes=self.landing_page_max_bytes,
                    timeout_seconds=self.pdf_timeout_seconds,
                ).search_github_links_with_declarations(paper, limit=limit)
            except (httpx.HTTPError, PdfDownloadError) as exc:
                logger.warning(
                    "Paper page repository discovery failed for paper {} ({}): {}",
                    paper.source_id,
                    type(exc).__name__,
                    str(exc),
                )
                linked_repositories = []

            parsed_links: list[tuple[RepositoryCandidate, str, bool]] = []
            for item, source_url, is_declared in linked_repositories:
                candidate = self._parse_candidate(item)
                if candidate is not None:
                    parsed_links.append((candidate, source_url, is_declared))
            link_readmes = await self._fetch_readmes_concurrently(
                [candidate.full_name for candidate, _, _ in parsed_links]
            )
            for (candidate, source_url, is_declared), readme in zip(
                parsed_links, link_readmes, strict=True
            ):
                if is_declared:
                    has_declared_in_document = True
                    evidence = RepositoryEvidence.model_validate(
                        {
                            "evidence_type": RepositoryEvidenceType.IMPLEMENTATION_URL,
                            "description": "论文落地页明确声明此仓库为自身实现地址",
                            "weight": 0.95,
                            "source_url": source_url,
                        }
                    )
                else:
                    evidence = RepositoryEvidence.model_validate(
                        {
                            "evidence_type": RepositoryEvidenceType.PAPER_URL,
                            "description": (
                                "Repository URL found on a paper or "
                                "supplementary-material page"
                            ),
                            "weight": 0.10,
                            "source_url": source_url,
                        }
                    )
                candidates.append(
                    candidate.model_copy(
                        update={
                            "readme_text": readme,
                            "evidence": [*candidate.evidence, evidence],
                        }
                    )
                )

        # 2. 兜底搜索：仅当文档内未发现明确声明的实现地址时，再回退到 GitHub 全站标题搜索。
        if not has_declared_in_document:
            try:
                candidates.extend(
                    await self._search_by_query(f'"{paper.title}"', limit=limit)
                )
            except httpx.HTTPError:
                if not candidates:
                    raise
                logger.warning(
                    "Title repository search failed; retaining in-document repositories"
                )

        return self._deduplicate_candidates(candidates)

    async def search_by_query(
        self, query: str, *, limit: int
    ) -> list[RepositoryCandidate]:
        """Search GitHub metadata and README without crawling paper links."""
        if not 1 <= limit <= 100:
            raise ValueError("GitHub repository search limit must be between 1 and 100")
        try:
            return await self._search_by_query(query, limit=limit)
        except (httpx.HTTPError, ValueError) as exc:
            logger.warning("Targeted repository lookup failed ({})", type(exc).__name__)
            raise RepositoryEvidenceLookupError("GitHub lookup failed") from exc

    async def _search_by_query(
        self, query: str, *, limit: int, metadata_only: bool = False
    ) -> list[RepositoryCandidate]:
        response = await self.client.get(
            "/search/repositories",
            params={
                "q": f"{query} in:name,description,readme",
                "per_page": limit,
                **({} if metadata_only else {"sort": "stars", "order": "desc"}),
            },
            headers=self._headers(),
        )
        response.raise_for_status()
        payload = response.json()
        items = payload.get("items", []) if isinstance(payload, dict) else None
        if not isinstance(items, list):
            raise ValueError("GitHub repository search returned an invalid items array")
        parsed = [
            candidate
            for item in items[:limit]
            if not (
                metadata_only
                and isinstance(item, dict)
                and (
                    item.get("private") or item.get("visibility", "public") != "public"
                )
            )
            if (candidate := self._parse_candidate(item)) is not None
        ]
        if metadata_only:
            return parsed
        readmes = await self._fetch_readmes_concurrently(
            [candidate.full_name for candidate in parsed]
        )
        return [
            candidate.model_copy(update={"readme_text": readme})
            for candidate, readme in zip(parsed, readmes, strict=True)
        ]

    async def _fetch_readmes_concurrently(
        self, full_names: list[str], *, max_concurrency: int = 5
    ) -> list[str | None]:
        """并发拉取候选仓库 README，避免串行放大延迟。"""
        if not full_names:
            return []
        semaphore = asyncio.Semaphore(max_concurrency)

        async def _load(name: str) -> str | None:
            async with semaphore:
                return await self._get_readme(name)

        return list(await asyncio.gather(*(_load(name) for name in full_names)))

    @staticmethod
    def _deduplicate_candidates(
        candidates: list[RepositoryCandidate],
    ) -> list[RepositoryCandidate]:
        """按仓库全名去重，并合并不同搜索途径提供的证据。"""
        unique: dict[str, RepositoryCandidate] = {}

        for candidate in candidates:
            key = candidate.full_name.casefold()
            existing = unique.get(key)
            if existing is None:
                unique[key] = candidate
                continue

            evidence = list(existing.evidence)
            for item in candidate.evidence:
                if item not in evidence:
                    evidence.append(item)

            unique[key] = existing.model_copy(
                update={
                    "readme_text": (existing.readme_text or candidate.readme_text),
                    "evidence": evidence,
                }
            )

        return list(unique.values())

    async def _get_readme(self, full_name: str) -> str | None:
        """读取仓库 README；不存在时返回 None。"""
        try:
            response = await self.client.get(
                f"/repos/{full_name}/readme",
                headers={
                    **self._headers(),
                    "Accept": "application/vnd.github.raw+json",
                },
            )
            if response.status_code == 404:
                return None
            response.raise_for_status()
        except httpx.HTTPError as error:
            logger.warning(
                "Repository README unavailable | repository={} error_type={}",
                full_name,
                type(error).__name__,
            )
            return None
        return response.text

    async def pdf_links(self, url: str, limit: int) -> list[str]:
        content = await download(
            url, max_bytes=self.pdf_max_bytes, timeout_seconds=self.pdf_timeout_seconds
        )
        return await extract_pdf_links(
            content,
            timeout_seconds=self.pdf_parse_timeout_seconds,
            max_pages=self.pdf_max_pages,
            max_links=limit,
            max_memory_bytes=self.pdf_parse_memory_bytes,
        )

    async def find_candidates(
        self, query: str, limit: int
    ) -> list[RepositoryCandidate]:
        return await self._search_by_query(query, limit=limit, metadata_only=True)

    async def inspect_repository(self, name: str) -> RepositoryCandidate:
        if not valid_repository_name(name):
            raise ValueError("Invalid GitHub repository name")
        response = await self.client.get(
            f"/repos/{name}", headers=self._headers(), follow_redirects=False
        )
        moved_id = None
        if response.status_code in (301, 308):
            # Only GitHub's permanent redirect to an immutable repository ID.
            target = response.url.join(response.headers.get("location", ""))
            match = re.fullmatch(r"/repositories/([1-9][0-9]*)", target.path)
            if not match or target != response.url.copy_with(path=target.path):
                raise ValueError("Unexpected GitHub repository redirect")
            moved_id = int(match[1])
            response = await self.client.get(
                target, headers=self._headers(), follow_redirects=False
            )
        response.raise_for_status()
        item = response.json()
        if (
            not isinstance(item, dict)
            or (moved_id is not None and item.get("id") != moved_id)
            or item.get("private")
            or item.get("visibility", "public") != "public"
        ):
            raise ValueError("Public repository not found")
        candidate = self._parse_candidate(item)
        if candidate is None or not valid_repository_name(candidate.full_name):
            raise ValueError("Invalid GitHub repository identity")
        if moved_id is not None:
            candidate.redirected_from = name
        elif candidate.full_name.casefold() != name.casefold():
            raise ValueError("GitHub repository identity mismatch")
        response = await self.client.get(
            f"/repos/{candidate.full_name}/readme",
            headers={**self._headers(), "Accept": "application/vnd.github.raw+json"},
        )
        if response.status_code != 404:
            response.raise_for_status()
            candidate.readme_text = response.text[:64000]
        # Only top-level names. Do not download any files from the repository.
        try:
            listing = await self.client.get(
                f"/repos/{candidate.full_name}/contents",
                headers=self._headers(),
                timeout=4,
            )
            if listing.status_code == 200 and isinstance(
                entries := listing.json(), list
            ):
                candidate.root_entries = [
                    entry["name"][:120]
                    for entry in entries[:80]
                    if isinstance(entry, dict) and isinstance(entry.get("name"), str)
                ]
        except (httpx.HTTPError, ValueError):
            logger.debug("Optional repository root listing unavailable")
        return candidate

    def _headers(self) -> dict[str, str]:
        """构造 GitHub API 版本和可选 Token 请求头。"""
        headers = {
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": self.api_version,
        }
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        return headers

    @staticmethod
    def _parse_candidate(item: Any) -> RepositoryCandidate | None:
        """把 GitHub API 条目转换为仓库候选。"""
        if not isinstance(item, dict):
            return None

        owner = item.get("owner")
        owner_login = owner.get("login") if isinstance(owner, dict) else None
        full_name = item.get("full_name")
        repository_url = item.get("html_url")
        if not full_name or not repository_url or not owner_login:
            return None

        license_data = item.get("license")
        license_spdx = (
            license_data.get("spdx_id") if isinstance(license_data, dict) else None
        )

        return RepositoryCandidate(
            provider="github",
            full_name=full_name,
            repository_url=repository_url,
            owner_login=owner_login,
            description=item.get("description"),
            homepage=item.get("homepage") or None,
            topics=item.get("topics") or [],
            default_branch=item.get("default_branch"),
            archived=bool(item.get("archived", False)),
            license_spdx=(
                license_spdx if license_spdx and license_spdx != "NOASSERTION" else None
            ),
        )
