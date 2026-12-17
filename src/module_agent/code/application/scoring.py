import re
import unicodedata
from collections.abc import Sequence

from module_agent.code.domain.github_links import (
    declared_implementation_links,
    repository_key,
)
from module_agent.code.domain.repository import (
    RepositoryCandidate,
    RepositoryEvidence,
    RepositoryEvidenceType,
    RepositoryOrigin,
)
from module_agent.code.domain.request import CodePaperInput


TITLE_WEIGHT = 0.35
DOI_WEIGHT = 0.55
AUTHOR_WEIGHT = 0.15
DIRECT_URL_WEIGHT = 0.95
MENTION_URL_WEIGHT = 0.10
UNCORROBORATED_LINK_MAX = 0.65
UNCORROBORATED_CITATION_MAX = 0.60
IMPLEMENTATION_CLAIM_WEIGHT = 0.4
MAX_KEYWORD_WEIGHT = 0.15
ARCHIVED_PENALTY = 0.8

STOP_WORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "for",
        "from",
        "in",
        "of",
        "on",
        "the",
        "to",
        "with",
    }
)

_ORIGIN_PRIORITY = {
    RepositoryOrigin.OFFICIAL: 0,
    RepositoryOrigin.AUTHOR: 1,
    RepositoryOrigin.UNKNOWN: 2,
    RepositoryOrigin.THIRD_PARTY: 3,
}

_NON_AUTHOR_OWNER_TOKENS = frozenset(
    {
        "awesome",
        "benchmark",
        "benchmarks",
        "clone",
        "community",
        "demo",
        "eval",
        "evals",
        "fans",
        "fork",
        "forks",
        "mirror",
        "notes",
        "party",
        "reading",
        "survey",
        "third",
        "toy",
        "tutorial",
        "tutorials",
        "unofficial",
    }
)

_DISQUALIFYING_OFFICIAL_PREFIX_WORDS = frozenset(
    {
        "adapt",
        "adapted",
        "adapting",
        "against",
        "aren",
        "baseline",
        "baselines",
        "based",
        "benchmark",
        "build",
        "building",
        "built",
        "check",
        "compare",
        "compared",
        "compares",
        "comparing",
        "evaluate",
        "evaluated",
        "evaluates",
        "evaluating",
        "follow",
        "following",
        "follows",
        "fork",
        "forked",
        "forking",
        "from",
        "inspired",
        "isn",
        "neither",
        "never",
        "no",
        "non",
        "not",
        "port",
        "ported",
        "porting",
        "reimplement",
        "reimplemented",
        "reproduce",
        "reproduced",
        "reproduces",
        "reproducing",
        "see",
        "than",
        "unlike",
        "unofficial",
        "visit",
        "wasn",
        "without",
    }
)

_CLAUSE_SPLIT_PATTERN = re.compile(r"[.!?;。\n]+")


class RepositoryScoringService:
    """使用确定性规则为仓库候选生成可解释评分。"""

    def score(
        self,
        paper: CodePaperInput,
        candidate: RepositoryCandidate,
    ) -> RepositoryCandidate:
        """计算一个候选仓库的证据、来源和置信度。"""
        trusted_document_sources = {
            str(url).strip()
            for url in (paper.pdf_url, paper.landing_page_url, *paper.supplementary_urls)
            if url
        }
        # 旧候选也可能带 0.95 的普通页面链接，必须在评分边界重新限权；
        # 仅保留来自当前论文 PDF/落地页正文声明的 IMPLEMENTATION_URL。
        evidence: list[RepositoryEvidence] = []
        for item in candidate.evidence:
            if item.evidence_type is RepositoryEvidenceType.PAPER_URL:
                evidence.append(
                    item.model_copy(
                        update={"weight": min(item.weight, MENTION_URL_WEIGHT)}
                    )
                )
            elif item.evidence_type is RepositoryEvidenceType.IMPLEMENTATION_URL:
                if (
                    item.source_url is not None
                    and str(item.source_url).strip() in trusted_document_sources
                ):
                    evidence.append(
                        item.model_copy(update={"weight": DIRECT_URL_WEIGHT})
                    )
            elif item.evidence_type is not RepositoryEvidenceType.IMPLEMENTATION_CLAIM:
                evidence.append(item)
        raw_text = "\n".join(
            value
            for value in (
                candidate.full_name,
                candidate.description,
                " ".join(candidate.topics),
                candidate.readme_text,
            )
            if value
        )
        normalized_text = _normalize_text(raw_text)

        if _paper_declares_implementation(paper, candidate):
            evidence.append(
                RepositoryEvidence(
                    evidence_type=RepositoryEvidenceType.IMPLEMENTATION_URL,
                    description="论文元数据明确声明此仓库为自身实现地址，非仅正文或网页提及",
                    weight=DIRECT_URL_WEIGHT,
                    source_url=candidate.repository_url,
                )
            )

        normalized_doi = _normalize_doi(paper.doi)
        doi_from_text = bool(
            normalized_doi and _contains_doi(raw_text, normalized_doi)
        )
        if doi_from_text:
            evidence.append(
                RepositoryEvidence(
                    evidence_type=RepositoryEvidenceType.DOI,
                    description="Repository metadata or README contains the paper DOI",
                    weight=DOI_WEIGHT,
                    source_url=candidate.repository_url,
                )
            )

        normalized_title = _normalize_text(paper.title)
        title_from_text = _contains_normalized_phrase(normalized_text, normalized_title)
        if title_from_text:
            evidence.append(
                RepositoryEvidence(
                    evidence_type=RepositoryEvidenceType.TITLE,
                    description="Repository metadata or README contains the paper title",
                    weight=TITLE_WEIGHT,
                    source_url=candidate.repository_url,
                )
            )

        has_declared_impl_url = _has_evidence(
            evidence, RepositoryEvidenceType.IMPLEMENTATION_URL
        )
        non_official_disclaimer = (
            not has_declared_impl_url
            and _has_non_official_disclaimer(normalized_title, candidate)
        )

        if not non_official_disclaimer and _repository_claims_implementation(
            paper.title, candidate.readme_text or ""
        ):
            evidence.append(
                RepositoryEvidence(
                    evidence_type=RepositoryEvidenceType.IMPLEMENTATION_CLAIM,
                    description="仓库 README 明确声称实现该论文；此证据不代表作者或官方身份",
                    weight=IMPLEMENTATION_CLAIM_WEIGHT,
                    source_url=candidate.repository_url,
                )
            )

        if not non_official_disclaimer and _owner_matches_author(
            candidate.owner_login, paper.authors
        ):
            evidence.append(
                RepositoryEvidence(
                    evidence_type=RepositoryEvidenceType.AUTHOR,
                    description="Repository owner matches a paper author",
                    weight=AUTHOR_WEIGHT,
                    source_url=candidate.repository_url,
                )
            )

        keyword_coverage = _title_keyword_coverage(
            paper.title,
            normalized_text,
        )
        if keyword_coverage >= 0.4 and not _has_evidence(
            evidence,
            RepositoryEvidenceType.TITLE,
        ):
            evidence.append(
                RepositoryEvidence(
                    evidence_type=RepositoryEvidenceType.KEYWORD,
                    description=(
                        "Repository metadata matches "
                        f"{keyword_coverage:.0%} of significant title terms"
                    ),
                    weight=round(MAX_KEYWORD_WEIGHT * keyword_coverage, 4),
                    source_url=candidate.repository_url,
                )
            )

        evidence = _deduplicate_evidence(evidence)
        # 同一类链接出现在 PDF、落地页和摘要中，不是三份独立的身份佐证。
        weights: dict[RepositoryEvidenceType, float] = {}
        for item in evidence:
            weights[item.evidence_type] = max(
                weights.get(item.evidence_type, 0.0), item.weight
            )
        confidence = min(1.0, sum(weights.values()))
        identity_types = {
            RepositoryEvidenceType.TITLE,
            RepositoryEvidenceType.DOI,
            RepositoryEvidenceType.AUTHOR,
        }
        if (
            RepositoryEvidenceType.IMPLEMENTATION_URL in weights
            and not identity_types.intersection(weights)
        ):
            confidence = min(confidence, UNCORROBORATED_LINK_MAX)
        ownership_or_claim_types = {
            RepositoryEvidenceType.IMPLEMENTATION_URL,
            RepositoryEvidenceType.AUTHOR,
            RepositoryEvidenceType.IMPLEMENTATION_CLAIM,
        }
        description_text = candidate.description or ""
        title_and_doi_in_description = bool(
            normalized_title
            and normalized_doi
            and _contains_normalized_phrase(
                _normalize_text(description_text), normalized_title
            )
            and _contains_doi(description_text, normalized_doi)
        )
        if (
            doi_from_text
            and title_from_text
            and not ownership_or_claim_types.intersection(weights)
            and not title_and_doi_in_description
        ) or non_official_disclaimer:
            # 仅有 README 引用（如 BibTeX 标题+DOI）或仓库明确声明非官方/第三方/论文列表时，封顶低于推荐门槛；
            # 仅当仓库简介本身同时给出论文标题与 DOI 且无非官方声明时，才免于 README 引用封顶。
            confidence = min(confidence, UNCORROBORATED_CITATION_MAX)
        if candidate.archived:
            confidence *= ARCHIVED_PENALTY
        confidence = round(confidence, 4)

        origin = _classify_origin(evidence)
        if non_official_disclaimer:
            origin = RepositoryOrigin.UNKNOWN

        return candidate.model_copy(
            update={
                "origin": origin,
                "confidence": confidence,
                "evidence": evidence,
            }
        )

    def score_many(
        self,
        paper: CodePaperInput,
        candidates: Sequence[RepositoryCandidate],
    ) -> list[RepositoryCandidate]:
        """评分全部候选，并按可信度、来源归属与证据强度确定性排序。"""
        scored = [self.score(paper, candidate) for candidate in candidates]
        return sorted(
            scored,
            key=lambda candidate: (
                -candidate.confidence,
                _ORIGIN_PRIORITY[candidate.origin],
                candidate.archived,
                -sum(item.weight for item in candidate.evidence),
                candidate.full_name.casefold(),
            ),
        )


def _normalize_text(value: str) -> str:
    """统一文本的 Unicode、大小写、标点和空白。"""
    normalized = unicodedata.normalize("NFKC", value).casefold()
    normalized = re.sub(r"[^a-z0-9]+", " ", normalized)
    return " ".join(normalized.split())


def _contains_normalized_phrase(normalized_text: str, normalized_phrase: str) -> bool:
    """在已分词规整的文本上按词边界精确匹配短语。"""
    if not normalized_phrase or not normalized_text:
        return False
    return f" {normalized_phrase} " in f" {normalized_text} "


def _contains_doi(raw_text: str, normalized_doi: str) -> bool:
    """按标识符边界匹配 DOI，避免短 DOI 误命中更长后缀的后续论文 DOI。"""
    if not normalized_doi or not raw_text:
        return False
    pattern = (
        rf"(?<![a-z0-9]){re.escape(normalized_doi)}(?![a-z0-9/_-])(?!(?:\.[a-z0-9]))"
    )
    return re.search(pattern, raw_text.casefold()) is not None


def _has_non_official_disclaimer(
    normalized_title: str, candidate: RepositoryCandidate
) -> bool:
    """检测仓库名称、描述或 README 开头是否明确声明非官方/第三方/论文收录列表。"""
    owner_slug, _, repo_slug = candidate.full_name.casefold().partition("/")
    if (
        owner_slug.startswith(("awesome-", "awesome_"))
        or repo_slug.startswith(("awesome-", "awesome_"))
    ) and "awesome" not in normalized_title:
        return True

    parts = [
        candidate.description or "",
        " ".join(candidate.topics),
        (candidate.readme_text or "")[:2500],
    ]
    self_claim_disqualifier = re.compile(
        r"(?<!\bnot )(?<!\bnot an )(?<!\bnot the )(?<!\bunlike )\bunofficial\b"
        r"|\bnon\s+official\b"
        r"|(?<!\bunlike )\bthird\s+party\s+(?:implementation|reimplementation|code|port|repo|repository|version)\b"
        r"|\bnot\s+(?:the\s+|an?\s+)?official\s+(?:implementation|code|repo|repository)\b"
        r"|\bindependent\s+(?:[a-z0-9]+\s+){0,2}(?:port|reimplementation|implementation|version)\b"
        r"|\b(?:pytorch|tensorflow|jax|keras|mlx|toy|minimal)\s+(?:reimplementation|port|replica)\b"
    )
    aggregator_pattern = re.compile(
        r"\b(?:curated\s+list\s+of(?:\s+[a-z0-9]+){0,3}\s+papers?"
        r"|reading\s+notes|paper\s+notes|reading\s+group\s+summary|collection\s+of\s+papers)\b"
    )
    allow_aggregator_check = not any(
        term in normalized_title for term in ("awesome", "curated", "reading")
    )
    for raw_part in parts:
        for raw_clause in _CLAUSE_SPLIT_PATTERN.split(raw_part):
            clause = _normalize_text(raw_clause)
            if not clause:
                continue
            if self_claim_disqualifier.search(clause):
                return True
            if allow_aggregator_check and aggregator_pattern.search(clause):
                return True
    return False


def _repository_claims_implementation(title: str, readme: str) -> bool:
    """只接受近距离的自身实现声明，不把引用列表或对比引用中的论文标题当实现。"""
    normalized_title = _normalize_text(title)
    if not normalized_title:
        return False
    escaped_title = re.escape(normalized_title)
    self_declaration = re.compile(
        r"\bthis (?:is|repository (?:contains|provides|is)|repo (?:contains|provides|is)) "
        r"(?:(?!not\b|no\b|non\b|never\b|unofficial\b|independent\b|third\b|party\b"
        r"|community\b|toy\b|minimal\b|clone\b|fork\b|replica\b|reimplementation\b"
        r"|reproduction\b)[a-z0-9]+ ){0,4}(?:implementation|code) (?:of|for) "
        r"(?:the |our |paper |method |algorithm |titled )*"
        + escaped_title
        + r"(?![a-z0-9])"
    )
    official_declaration = re.compile(
        r"\bofficial (?:[a-z0-9]+ ){0,4}(?:implementation|code) (?:of|for) "
        r"(?:the |our |paper |method |algorithm |titled )*"
        + escaped_title
        + r"(?![a-z0-9])"
    )
    for raw_clause in _CLAUSE_SPLIT_PATTERN.split(readme[:12000]):
        clause = _normalize_text(raw_clause)
        if not clause:
            continue
        if self_declaration.search(clause):
            return True
        for match in official_declaration.finditer(clause):
            prefix_words = set(clause[: match.start()].split())
            if not prefix_words.intersection(_DISQUALIFYING_OFFICIAL_PREFIX_WORDS):
                return True
    return False


def _normalize_doi(value: str | None) -> str | None:
    """去掉 DOI URL 前缀并转成小写。"""
    if not value:
        return None
    normalized = value.strip().casefold()
    for prefix in (
        "https://doi.org/",
        "http://doi.org/",
        "https://dx.doi.org/",
        "http://dx.doi.org/",
    ):
        if normalized.startswith(prefix):
            return normalized[len(prefix) :]
    return normalized


def _paper_declares_implementation(
    paper: CodePaperInput,
    candidate: RepositoryCandidate,
) -> bool:
    """严格比较仓库身份，不把 URL 子串和参考链接当成官方声明。"""
    key = repository_key(str(candidate.repository_url))
    if key is None:
        return False
    direct = [paper.landing_page_url, *paper.supplementary_urls]
    if any(url and repository_key(url) == key for url in direct):
        return True
    return any(
        repository_key(url) == key
        for url in declared_implementation_links(paper.abstract or "")
    )


def _owner_matches_author(owner_login: str, authors: Sequence[str]) -> bool:
    """判断仓库账号是否与任一论文作者匹配，避免短姓氏子串与首字母冲突误命中。"""
    normalized_owner = _normalize_identifier(owner_login)
    if not normalized_owner:
        return False
    owner_tokens = [
        tok for tok in re.split(r"[^a-z0-9]+", owner_login.casefold()) if tok
    ]
    owner_has_non_author_token = bool(set(owner_tokens) & _NON_AUTHOR_OWNER_TOKENS)

    for author in authors:
        author_parts = _normalize_text(author).split()
        if not author_parts:
            continue
        normalized_author = "".join(author_parts)
        if normalized_owner == normalized_author:
            return True
        if len(author_parts) < 2 or owner_has_non_author_token:
            continue

        first = author_parts[0]
        surname = author_parts[-1]
        first_initial = first[0]
        if normalized_owner == f"{first}{surname}":
            return True
        if len(surname) >= 3 and normalized_owner in {
            f"{first_initial}{surname}",
            f"{surname}{first_initial}",
        }:
            return True
        if len(first + surname) >= 6 and f"{first}{surname}" in normalized_owner:
            return True
        if len(surname) >= 4 and surname in owner_tokens:
            surname_index = owner_tokens.index(surname)
            if surname_index > 0:
                prev_token = owner_tokens[surname_index - 1]
                if len(prev_token) == 1 and prev_token != first_initial:
                    continue
                if len(prev_token) >= 3 and prev_token != first and prev_token not in {
                    "dr",
                    "prof",
                    "lab",
                    "group",
                }:
                    continue
            return True
        if len(surname) >= 4 and normalized_owner in {
            f"{surname}lab",
            f"{surname}group",
            f"{surname}ai",
            f"{surname}ml",
            f"{surname}research",
        }:
            return True
    return False


def _normalize_identifier(value: str) -> str:
    """移除标识中的非字母数字字符。"""
    return re.sub(r"[^a-z0-9]", "", value.casefold())


def _title_keyword_coverage(title: str, normalized_text: str) -> float:
    """计算仓库文本覆盖论文有效标题词的比例。"""
    title_terms = {
        term
        for term in _normalize_text(title).split()
        if len(term) >= 3 and term not in STOP_WORDS
    }
    if not title_terms:
        return 0.0
    repository_terms = set(normalized_text.split())
    return len(title_terms & repository_terms) / len(title_terms)


def _has_evidence(
    evidence: Sequence[RepositoryEvidence],
    evidence_type: RepositoryEvidenceType,
) -> bool:
    """判断证据列表是否已经包含指定类型。"""
    return any(item.evidence_type is evidence_type for item in evidence)


def _deduplicate_evidence(
    evidence: Sequence[RepositoryEvidence],
) -> list[RepositoryEvidence]:
    """根据类型和描述去除重复证据。"""
    result: list[RepositoryEvidence] = []
    seen: set[tuple[RepositoryEvidenceType, str]] = set()
    for item in evidence:
        key = (item.evidence_type, item.description)
        if key in seen:
            continue
        seen.add(key)
        result.append(item)
    return result


def _classify_origin(
    evidence: Sequence[RepositoryEvidence],
) -> RepositoryOrigin:
    """根据证据组合判断仓库归属。"""
    evidence_types = {item.evidence_type for item in evidence}
    if (
        RepositoryEvidenceType.IMPLEMENTATION_URL in evidence_types
        and evidence_types
        & {
            RepositoryEvidenceType.DOI,
            RepositoryEvidenceType.TITLE,
            RepositoryEvidenceType.AUTHOR,
        }
    ):
        return RepositoryOrigin.OFFICIAL
    if RepositoryEvidenceType.AUTHOR in evidence_types and evidence_types & {
        RepositoryEvidenceType.DOI,
        RepositoryEvidenceType.TITLE,
    }:
        return RepositoryOrigin.AUTHOR
    # 仓库自身声明只能支持实现关联，不能证明作者身份，也不能反向证明它属于第三方。
    return RepositoryOrigin.UNKNOWN
