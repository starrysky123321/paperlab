import inspect
import logging
import math
import re
from collections import Counter
from typing import Any, Callable
from uuid import NAMESPACE_URL, uuid5
from module_agent.memory.domain.long_term import (MemoryRepository, UserResearchProfile, PaperFeedbackRecord, EpisodicMemoryEntry, FeedbackAction, utcnow)

logger = logging.getLogger(__name__)

_EXCEPTION_MESSAGE = re.compile(r'\b\w*(?:Error|Exception):[ \t]*([^\n]+)', re.IGNORECASE)
_MISSING_MODULE = re.compile(r'''no module named ['"]([^'"]+)['"]''', re.IGNORECASE)
_ASCII_WORD_RE = re.compile(r'[a-z0-9_]+')
_CJK_RUN_RE = re.compile(r'[\u4e00-\u9fff\u3400-\u4dbf]+')
_STOPWORDS: frozenset[str] = frozenset({
    'a', 'an', 'the', 'is', 'are', 'was', 'were', 'be', 'been',
    'in', 'on', 'at', 'of', 'for', 'to', 'and', 'or', 'with',
    'by', 'from', 'as', 'that', 'this', 'it', 'not', 'no', 'if',
    'into', 'than', 'line', 'file', 'most', 'recent', 'call', 'last',
})
_GENERIC_TERMS: frozenset[str] = frozenset({
    'error', 'errors', 'exception', 'failed', 'failure', 'fail',
    'traceback', 'module', 'object', 'value', 'type', 'runtime',
    '报错', '失败', '错误', '异常', '问题', '模型',
})


def _tokenize_bilingual(text: str) -> set[str]:
    lowered = text.casefold()
    tokens: set[str] = set()
    for match in _ASCII_WORD_RE.findall(lowered):
        tokens.add(match)
        if '_' in match:
            for part in match.split('_'):
                if len(part) >= 2:
                    tokens.add(part)
    for run in _CJK_RUN_RE.findall(lowered):
        if len(run) == 1:
            tokens.add(run)
        else:
            for i in range(len(run) - 1):
                tokens.add(run[i:i + 2])
            for ch in run:
                tokens.add(ch)
    return tokens


def _trigrams(text: str) -> set[str]:
    collapsed = ' '.join(text.casefold().split())
    return {collapsed[i:i + 3] for i in range(max(0, len(collapsed) - 2))}


def _sanitize_vector(vec: Any) -> list[float] | None:
    if vec is None or isinstance(vec, (str, bytes)):
        return None
    try:
        items = list(vec)
    except TypeError:
        return None
    if not items:
        return None
    floats: list[float] = []
    for item in items:
        if isinstance(item, bool):
            return None
        try:
            val = float(item)
        except (TypeError, ValueError):
            return None
        if not math.isfinite(val):
            return None
        floats.append(val)
    return floats


def _cosine_similarity(a: list[float] | None, b: list[float] | None) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    norm_a = sum(x * x for x in a)
    norm_b = sum(x * x for x in b)
    if norm_a <= 0.0 or norm_b <= 0.0:
        return 0.0
    denom = math.sqrt(norm_a * norm_b)
    if not math.isfinite(denom) or denom <= 0.0:
        return 0.0
    raw = sum(x * y for x, y in zip(a, b, strict=True)) / denom
    if not math.isfinite(raw):
        return 0.0
    return max(0.0, min(1.0, raw))


class MemoryService:
    def __init__(self, repository: MemoryRepository, embedder: Callable | None = None):
        self.repository = repository
        self.embedder = embedder

    async def _embed(self, text: str) -> list[float] | None:
        if self.embedder is None:
            return None
        try:
            result = self.embedder(text)
            raw = await result if inspect.isawaitable(result) else result
        except Exception as exc:
            logger.warning('Optional memory embedder failed (%s); falling back to lexical recall', type(exc).__name__)
            return None
        return _sanitize_vector(raw)

    async def get_or_create_profile(self, user_id: str) -> UserResearchProfile:
        return await self.repository.get_profile(user_id) or await self.repository.save_profile(UserResearchProfile(user_id=user_id))

    async def update_profile(self, user_id: str, **changes: Any) -> UserResearchProfile:
        profile = await self.repository.get_profile(user_id, for_update=True)
        profile = profile or UserResearchProfile(user_id=user_id)
        allowed = set(UserResearchProfile.model_fields) - {"user_id", "updated_at"}
        if set(changes) - allowed:
            raise ValueError("Unknown profile fields")
        data = profile.model_dump() | changes | {"updated_at": utcnow()}
        return await self.repository.save_profile(UserResearchProfile.model_validate(data))

    async def record_feedback(
        self, user_id: str, paper_source_id: str, title: str, action: FeedbackAction,
        keywords: list[str] | None = None, note: str | None = None, event_key: str | None = None,
    ) -> PaperFeedbackRecord:
        tags = list(dict.fromkeys(
            term.strip()[:120] for term in keywords or [] if term.strip()
        ))[:24]
        record = PaperFeedbackRecord(
            user_id=user_id, paper_source_id=paper_source_id, title=title[:500],
            action=action, keywords=tags, note=note, event_key=event_key,
        )
        profile = await self.repository.get_profile(user_id, for_update=True)
        if profile is not None and not profile.personalization_enabled and action != FeedbackAction.DISMISSED:
            return record
        return await self.repository.add_feedback(record)

    async def record_verified_objective(
        self, user_id: str, source_id: str, title: str, protocol: str, trace_id: str,
    ) -> None:
        """Use only the account's existing selection metadata, never model-supplied tags."""
        profile = await self.repository.get_profile(user_id, for_update=True)
        if not profile or not profile.personalization_enabled:
            return
        history = await self.repository.list_feedback(user_id)
        selection = next((
            event for event in reversed(history)
            if event.action == FeedbackAction.SELECTED_FOR_REPRO
            and event.paper_source_id == source_id and event.title == title.strip()
        ), None)
        if selection is None:
            return
        await self.record_feedback(
            user_id, source_id, selection.title, FeedbackAction.OBJECTIVE_VERIFIED,
            keywords=selection.keywords, note=f"{protocol} trace={trace_id}",
            event_key=f"verified:{protocol}:{uuid5(NAMESPACE_URL, source_id)}",
        )

    async def clear_feedback(self, user_id: str) -> None:
        await self.repository.get_profile(user_id, for_update=True)
        await self.repository.clear_feedback(user_id)

    async def remember_episode(self, **values: Any) -> EpisodicMemoryEntry:
        episode = EpisodicMemoryEntry(**values)
        if episode.embedding is not None:
            episode.embedding = _sanitize_vector(episode.embedding)
        if episode.embedding is None:
            episode.embedding = await self._embed(' '.join([episode.paper_title, episode.error_signature, episode.error_category, episode.root_cause, episode.fix_strategy, *episode.tags]))
        return await self.repository.add_episode(episode)

    async def recall_verified_episodes(
        self, query: str, error_category: str | None = None, limit: int = 5,
    ) -> list[EpisodicMemoryEntry]:
        """Recall only verified episodic fixes (safe entrypoint for autonomous agents)."""
        return await self.recall_episodes(
            query=query,
            error_category=error_category,
            limit=limit,
            verified_only=True,
        )

    async def recall_episodes(
        self,
        query: str,
        error_category: str | None = None,
        limit: int = 5,
        *,
        verified_only: bool = False,
    ) -> list[EpisodicMemoryEntry]:
        if limit <= 0 or not query or not query.strip():
            return []
        q_norm = ' '.join(query.casefold().split())
        q_tokens = _tokenize_bilingual(query)
        q_trigrams = _trigrams(query)
        q_non_stop = q_tokens - _STOPWORDS
        if not q_non_stop and not q_trigrams:
            return []

        all_episodes = await self.repository.list_episodes()
        episodes = [e for e in all_episodes if e.verified] if verified_only else list(all_episodes)
        if not episodes:
            return []

        embedding = await self._embed(query)
        n_docs = len(episodes)
        doc_freq: Counter[str] = Counter()
        doc_cache: list[tuple[EpisodicMemoryEntry, set[str], set[str], set[str], set[str]]] = []
        for ep in episodes:
            sig_toks = _tokenize_bilingual(' '.join([ep.error_signature, ep.error_category, *ep.tags]))
            fix_toks = _tokenize_bilingual(' '.join([ep.root_cause, ep.fix_strategy]))
            title_toks = _tokenize_bilingual(ep.paper_title)
            all_toks = sig_toks | fix_toks | title_toks
            doc_freq.update(all_toks)
            doc_cache.append((ep, sig_toks, fix_toks, title_toks, all_toks))

        def token_base_weight(tok: str) -> float:
            if tok in _STOPWORDS:
                return 0.05
            if tok in _GENERIC_TERMS:
                return 0.25
            if len(tok) == 1 and '\u4e00' <= tok <= '\u9fff':
                return 0.45
            return 1.0

        q_weights: dict[str, float] = {
            tok: token_base_weight(tok) * (math.log((n_docs + 1.0) / (doc_freq.get(tok, 0) + 1.0)) + 1.0)
            for tok in q_tokens
        }
        q_weight_total = sum(q_weights.values())
        q_specific_tokens = q_tokens - _STOPWORDS - _GENERIC_TERMS
        # The exception class alone often matches unrelated failures. Compare the
        # final diagnostic line separately from traceback frames and titles.
        messages = _EXCEPTION_MESSAGE.findall(query)
        diagnostic = (_tokenize_bilingual(messages[-1]) - _STOPWORDS - _GENERIC_TERMS) if messages else set()
        missing = _MISSING_MODULE.search(messages[-1] if messages else query)
        clean_category = error_category.strip().casefold() if error_category and error_category.strip() else None

        scored: list[tuple[tuple[bool, float, int, Any], EpisodicMemoryEntry]] = []
        for ep, sig_toks, fix_toks, title_toks, all_toks in doc_cache:
            if verified_only:
                prior_missing = _MISSING_MODULE.search(ep.error_signature)
                if missing and prior_missing:
                    if missing[1] != prior_missing[1]:
                        continue
                elif diagnostic and len(diagnostic & sig_toks) * 2 < len(diagnostic):
                    continue
            matched_weight = 0.0
            for tok, w in q_weights.items():
                if tok in sig_toks:
                    matched_weight += w * 1.0
                elif tok in fix_toks:
                    matched_weight += w * 0.75
                elif tok in title_toks:
                    matched_weight += w * 0.35
            weighted_coverage = matched_weight / q_weight_total if q_weight_total > 0.0 else 0.0

            core_text = ' '.join([ep.error_signature, ep.error_category, ep.root_cause, ep.fix_strategy, *ep.tags])
            core_tri = _trigrams(core_text)
            tri_sim = (len(q_trigrams & core_tri) / len(q_trigrams | core_tri)) if (q_trigrams and core_tri) else 0.0

            sig_norm = ' '.join(ep.error_signature.casefold().split())
            phrase_bonus = 0.0
            if q_specific_tokens and len(sig_norm) >= 6 and (sig_norm in q_norm or q_norm in sig_norm):
                phrase_bonus = 0.30

            lexical = 0.75 * weighted_coverage + 0.35 * tri_sim + phrase_bonus
            e_vec = _sanitize_vector(ep.embedding)
            cosine = _cosine_similarity(embedding, e_vec)

            specific_overlap = len(q_specific_tokens & all_toks)
            is_relevant = (
                cosine >= 0.30
                or phrase_bonus > 0.0
                or (specific_overlap >= 1 and lexical >= 0.14)
            )
            if not is_relevant:
                continue

            cat_boost = 0.25 if (clean_category and ep.error_category.strip().casefold() == clean_category) else 0.0
            total_score = lexical + cosine + cat_boost
            scored.append(((bool(ep.verified), total_score, ep.hit_count, ep.created_at), ep))

        scored.sort(key=lambda item: item[0], reverse=True)
        return [ep for _, ep in scored[:limit]]
