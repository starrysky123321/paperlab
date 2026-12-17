import re
from datetime import UTC, datetime

from module_agent.digest.domain.models import DigestItem, DigestPaperCandidate
from module_agent.literature.domain.normalization import normalize_arxiv_id, normalize_doi, normalize_title
from module_agent.memory.domain.long_term import FeedbackAction, PaperFeedbackRecord


TOPIC_ALIASES = {
    "rag": ("retrieval augmented generation",),
    "检索增强生成": ("retrieval augmented generation", "RAG"),
    "rag 评测": ("RAG evaluation", "retrieval augmented generation evaluation"),
    "大语言模型": ("large language model", "LLM"),
    "智能体": ("language model agent", "LLM agent"),
    "llm agent": ("language model agent", "agentic workflow"),
    "代码生成": ("code generation",),
    "多模态": ("multimodal learning", "vision language model"),
    "强化学习": ("reinforcement learning",),
    "目标检测": ("object detection",),
    "时间序列": ("time series",),
}


def distinct(values: list[str]) -> list[str]:
    return list({value.casefold(): value for value in values if value.strip()}.values())


def matches(term: str, text: str) -> bool:
    normalized = normalize_title(term)
    if not normalized:
        return False
    if re.search(r"[\u3400-\u9fff]", normalized):
        return normalized in text
    return bool(re.search(r"(?<!\w)" + re.escape(normalized) + r"(?!\w)", text))


def aware(date: datetime) -> datetime:
    return date if date.tzinfo is not None else date.replace(tzinfo=UTC)


def paper_keys(paper: DigestPaperCandidate | DigestItem) -> set[str]:
    keys = {f"id:{paper.arxiv_id.casefold()}"}
    identifier = normalize_arxiv_id(paper.arxiv_id) or normalize_arxiv_id(paper.landing_page_url)
    doi = normalize_doi(paper.doi)
    if identifier:
        keys.add(f"id:{identifier}")
    if doi:
        keys.add(f"doi:{doi.casefold()}")
    title = normalize_title(paper.title)
    if len(title) >= 12 and paper.authors:
        surname = normalize_title(paper.authors[0]).split()
        if surname:
            keys.add(f"title:{title}|{surname[-1]}")
    if isinstance(paper, DigestItem):
        keys.update(paper.paper_keys)
    return keys


def merge_candidates(
    batches: list[list[DigestPaperCandidate]],
) -> tuple[dict[str, DigestPaperCandidate], dict[str, set[str]], list[set[str]]]:
    groups: dict[str, tuple[DigestPaperCandidate, set[str], set[int]]] = {}
    index: dict[str, str] = {}
    for topic_index, papers in enumerate(batches):
        for paper in papers:
            keys = paper_keys(paper)
            old_ids = {index[key] for key in keys if key in index}
            candidates = [paper]
            topics = {topic_index}
            for old_id in sorted(old_ids):
                previous, old_keys, old_topics = groups.pop(old_id)
                keys.update(old_keys)
                topics.update(old_topics)
                candidates.append(previous)
            formal = sorted(candidates, key=lambda p: (p.formally_published, p.source == "openalex", len(p.abstract)), reverse=True)[0]
            arxiv = next((p for p in candidates if p.source == "arxiv"), None)
            merged_id = arxiv.arxiv_id if arxiv else formal.arxiv_id
            merged = formal.model_copy(update={
                "arxiv_id": merged_id,
                "abstract": max((p.abstract for p in candidates), key=len),
                "pdf_url": formal.pdf_url or next((p.pdf_url for p in candidates if p.pdf_url), None),
                "github_urls": distinct([url for p in candidates for url in p.github_urls]),
                "institutions": distinct([name for p in candidates for name in p.institutions]),
                "withdrawn": any(p.withdrawn for p in candidates),
            })
            groups[merged_id] = (merged, keys, topics)
            index.update(dict.fromkeys(keys, merged_id))
    per_topic: list[set[str]] = [set() for _ in batches]
    for identifier, (_, _, topics) in groups.items():
        for topic_index in topics:
            per_topic[topic_index].add(identifier)
    return (
        {key: value[0] for key, value in groups.items()},
        {key: value[1] for key, value in groups.items()},
        per_topic,
    )


def preference_signals(feedback: list[PaperFeedbackRecord], now: datetime) -> dict[str, float]:
    signals: dict[str, float] = {}
    weights = {
        FeedbackAction.SEARCHED: 0.25, FeedbackAction.LIKED: 1.5, FeedbackAction.SELECTED: 2.0,
        FeedbackAction.SELECTED_FOR_REPRO: 3.0, FeedbackAction.OBJECTIVE_VERIFIED: 1.0,
        FeedbackAction.REPRODUCED: 3.0, FeedbackAction.DISMISSED: -0.2,
    }
    for event in feedback:
        age = max(0, (now - aware(event.created_at)).days)
        weight = weights[event.action] * 0.5 ** (age / 30)
        terms = list(event.keywords)
        if event.action != FeedbackAction.SEARCHED:
            terms.append(event.title)
        for normalized in dict.fromkeys(map(normalize_title, terms)):
            if len(normalized) >= 3:
                signals[normalized] = signals.get(normalized, 0.0) + weight
    return signals


def quality_score(paper: DigestPaperCandidate) -> float:
    abstract = normalize_title(paper.abstract)
    score = 0.0
    if paper.formally_published:
        score += 0.18
    if paper.github_urls:
        score += 0.28
    if re.search(r"\b(?:evaluat\w*|benchmark\w*|experiment\w*)\b|实验|评测", abstract):
        score += 0.12
    if re.search(r"\b(?:baselines?|ablation|control group|cross validation|held out)\b|对照组|消融|交叉验证", abstract):
        score += 0.22
    if re.search(
        r"\b(?:on|across|using) (?:\d+|two|three|four|five|multiple|public|open|real world)"
        r"(?: \w+){0,4} (?:datasets?|benchmarks?|cohorts?)\b|公开数据集|多组数据",
        abstract,
    ):
        score += 0.18
    if re.search(r"\d+(?:\.\d+)?\s*%|\bconfidence intervals?\b|置信区间|百分点", paper.abstract.casefold()):
        score += 0.24
    return score
