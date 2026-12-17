import json
from datetime import datetime, timezone
from typing import Any, Callable, Literal

from pydantic import BaseModel, Field, PrivateAttr, model_validator


def estimate_text_tokens(text: str) -> int:
    """Estimate token count heuristically without a model tokenizer.

    ASCII characters use ~4 chars/token while non-ASCII characters (such as CJK)
    count as 1 token each, ensuring mixed/Chinese text stays bounded and
    satisfying ``len(text) <= 4 * estimate_text_tokens(text)``.
    """
    if not text:
        return 0
    ascii_chars = sum(1 for ch in text if ord(ch) < 128)
    non_ascii_chars = len(text) - ascii_chars
    return (ascii_chars + 3) // 4 + non_ascii_chars


def _dedupe_facts(facts: list[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for raw in facts:
        fact = raw.strip()
        if fact and fact not in seen:
            seen.add(fact)
            result.append(fact)
    return result


def _truncate_to_tokens(text: str, max_tokens: int, *, suffix: str = '...[truncated]') -> str:
    if max_tokens <= 0 or not text:
        return ''
    if estimate_text_tokens(text) <= max_tokens:
        return text
    effective_suffix = suffix if suffix and estimate_text_tokens(suffix) < max_tokens else ''
    target = max_tokens - estimate_text_tokens(effective_suffix)
    if target <= 0:
        return ''
    lo, hi = 0, len(text)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if estimate_text_tokens(text[:mid]) <= target:
            lo = mid
        else:
            hi = mid - 1
    return text[:lo] + effective_suffix


def _compact_observation_text(observation: str, max_tokens: int) -> str:
    if max_tokens <= 0 or not observation:
        return ''
    if estimate_text_tokens(observation) <= max_tokens:
        return observation
    lines = [line.strip() for line in observation.splitlines() if line.strip()]
    if len(lines) >= 3:
        head = lines[0]
        tail_lines = [
            line for line in lines[1:]
            if any(k in line.lower() for k in ('error', 'assert', 'exception', 'failed', 'passed', 'traceback', 'exit_code'))
        ]
        if lines[-1] not in tail_lines:
            tail_lines.append(lines[-1])
        candidate = ' | '.join([head, '...', *tail_lines[-2:]])
        if estimate_text_tokens(candidate) <= max_tokens:
            return candidate
    if max_tokens >= 16:
        half = max(4, (max_tokens - 3) // 2)
        head_part = _truncate_to_tokens(observation, half, suffix='')
        rev_tail = _truncate_to_tokens(observation[::-1], max_tokens - estimate_text_tokens(head_part) - 3, suffix='')[::-1]
        if head_part and rev_tail:
            combined = f'{head_part}...{rev_tail}'
            if estimate_text_tokens(combined) <= max_tokens:
                return combined
    return _truncate_to_tokens(observation, max_tokens)


def _trim_summary_to_tokens(summary: str, max_tokens: int) -> str:
    if max_tokens <= 0 or not summary.strip():
        return ''
    if estimate_text_tokens(summary) <= max_tokens:
        return summary
    lines = [line for line in summary.splitlines() if line.strip()]
    kept: list[str] = []
    marker = '...[earlier compacted]'
    marker_tok = estimate_text_tokens(marker)
    budget_for_lines = max_tokens - (marker_tok + 1 if len(lines) > 1 and max_tokens > marker_tok + 4 else 0)
    used = 0
    for line in reversed(lines):
        line_cost = estimate_text_tokens(line) + (1 if kept else 0)
        if used + line_cost <= budget_for_lines:
            kept.append(line)
            used += line_cost
        else:
            break
    if not kept:
        return _truncate_to_tokens(lines[-1], max_tokens)
    kept.reverse()
    if len(kept) < len(lines) and max_tokens > marker_tok + 4:
        result = marker + '\n' + '\n'.join(kept)
        if estimate_text_tokens(result) <= max_tokens:
            return result
    return '\n'.join(kept)


class ReactStepRecord(BaseModel):
    step: int
    thought: str
    action_name: str | None = None
    action_args: dict[str, Any] = Field(default_factory=dict)
    observation: str
    status: Literal['ok', 'error', 'final']
    token_estimate: int = Field(ge=0)
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class WorkingMemory(BaseModel):
    objective: str
    pinned_facts: list[str] = Field(default_factory=list)
    compressed_summary: str = ''
    recent_steps: list[ReactStepRecord] = Field(default_factory=list)
    max_token_budget: int = Field(default=6000, gt=0)
    keep_recent_steps: int = Field(default=4, ge=0)
    _summarizer: Callable[[list[ReactStepRecord]], str] | None = PrivateAttr(default=None)

    def __init__(self, *, summarizer: Callable[[list[ReactStepRecord]], str] | None = None, **data: Any):
        super().__init__(**data)
        self._summarizer = summarizer

    @model_validator(mode='after')
    def _normalize_pinned_facts(self) -> 'WorkingMemory':
        self.pinned_facts = _dedupe_facts(self.pinned_facts)
        return self

    def add_pinned_fact(self, fact: str) -> bool:
        cleaned = fact.strip()
        if not cleaned or cleaned in self.pinned_facts:
            return False
        self.pinned_facts.append(cleaned)
        return True

    def add_step(self, record: ReactStepRecord) -> None:
        self.recent_steps.append(record)
        self.compact_if_needed()

    def _estimate(self) -> int:
        facts = _dedupe_facts(self.pinned_facts)
        fixed_text = (
            f'Objective: {self.objective}\n\nPinned facts:\n'
            + '\n'.join(f'- {f}' for f in facts)
            + '\n\nPrevious steps:\n'
            + self.compressed_summary
            + '\n\nRecent steps:\n'
        )
        steps_tokens = sum(
            max(s.token_estimate, estimate_text_tokens(s.model_dump_json()))
            for s in self.recent_steps
        )
        return estimate_text_tokens(fixed_text) + steps_tokens

    def compact_if_needed(self) -> None:
        if self._estimate() <= self.max_token_budget:
            return
        count = max(0, len(self.recent_steps) - self.keep_recent_steps)
        if count:
            old, self.recent_steps = self.recent_steps[:count], self.recent_steps[count:]
            if self._summarizer:
                summary = self._summarizer(old)
            else:
                per_line_budget = max(24, min(80, self.max_token_budget // max(2, len(old) + 1)))
                lines = []
                for s in old:
                    compact_obs = _compact_observation_text(s.observation, per_line_budget)
                    lines.append(f'Step {s.step} [{s.status}] action={s.action_name or "none"}: {compact_obs}')
                summary = '\n'.join(lines)
            combined = '\n'.join(filter(None, [self.compressed_summary, summary]))
            summary_cap = max(64, self.max_token_budget)
            self.compressed_summary = _trim_summary_to_tokens(combined, summary_cap)

    def _render_prefix(self, max_tokens: int) -> str:
        facts = _dedupe_facts(self.pinned_facts)
        obj_header = 'Objective: '
        facts_header = '\n\nPinned facts:\n'
        base_overhead = estimate_text_tokens(obj_header + facts_header)
        if max_tokens <= base_overhead:
            return _truncate_to_tokens(
                f'Objective: {self.objective}\n\nPinned facts:\n' + '\n'.join(f'- {f}' for f in facts),
                max_tokens,
                suffix='',
            )
        obj_budget = max(8, max_tokens - base_overhead)
        if facts:
            obj_budget = max(8, min(estimate_text_tokens(self.objective), max(12, max_tokens // 2)))
        obj_text = _truncate_to_tokens(self.objective, obj_budget)
        prefix = f'Objective: {obj_text}\n\nPinned facts:'
        used = estimate_text_tokens(prefix)
        for fact in facts:
            line = f'\n- {fact}'
            line_tokens = estimate_text_tokens(line)
            if used + line_tokens <= max_tokens:
                prefix += line
                used += line_tokens
            else:
                rem = max_tokens - used
                if rem >= 6:
                    trimmed = _truncate_to_tokens(fact, rem - 2)
                    if trimmed:
                        prefix += f'\n- {trimmed}'
                break
        return prefix

    def _compact_step_json(self, step: ReactStepRecord, max_tokens: int) -> str:
        raw_json = step.model_dump_json()
        if estimate_text_tokens(raw_json) <= max_tokens:
            return raw_json
        # First try full ReactStepRecord JSON only when observation still fits meaningfully.
        empty_step = step.model_copy(update={'observation': '', 'thought': ''}).model_dump_json()
        base_cost = estimate_text_tokens(empty_step)
        if base_cost < max_tokens:
            avail = max_tokens - base_cost
            thought_cap = min(estimate_text_tokens(step.thought), max(6, avail // 4))
            obs_cap = max(0, avail - thought_cap)
            obs_tokens = estimate_text_tokens(step.observation)
            if obs_tokens == 0 or obs_cap >= min(16, obs_tokens):
                compact_step = step.model_copy(
                    update={
                        'thought': _truncate_to_tokens(step.thought, thought_cap),
                        'observation': _compact_observation_text(step.observation, obs_cap),
                    }
                )
                candidate = compact_step.model_dump_json()
                if estimate_text_tokens(candidate) <= max_tokens:
                    return candidate
        # Compact valid JSON record omitting verbose metadata (created_at/token_estimate/empty args) for tight budgets.
        shell = json.dumps({'step': step.step, 'status': step.status, 'action': step.action_name, 'obs': ''}, ensure_ascii=False, separators=(',', ':'))
        shell_cost = estimate_text_tokens(shell)
        if shell_cost <= max_tokens:
            obs_cap = max(0, max_tokens - shell_cost)
            compact_obs = _compact_observation_text(step.observation, obs_cap)
            compact_json = json.dumps(
                {'step': step.step, 'status': step.status, 'action': step.action_name, 'obs': compact_obs},
                ensure_ascii=False,
                separators=(',', ':'),
            )
            if estimate_text_tokens(compact_json) <= max_tokens:
                return compact_json
            return shell
        return ''

    def render_prompt_context(self) -> str:
        total_budget = self.max_token_budget
        has_recent = bool(self.recent_steps)
        prefix_cap = max(24, int(total_budget * 0.45)) if has_recent and total_budget >= 40 else total_budget
        prefix = self._render_prefix(prefix_cap)

        summary_label = '\n\nPrevious steps:\n'
        recent_label = '\n\nRecent steps:\n'
        shell_tokens = estimate_text_tokens(prefix + summary_label + recent_label)
        remaining = max(0, total_budget - shell_tokens)

        has_summary = bool(self.compressed_summary.strip())
        summary_reserve = (
            min(estimate_text_tokens(self.compressed_summary), max(8, remaining // 6))
            if (has_summary and remaining >= 48)
            else 0
        )
        steps_budget = max(0, remaining - summary_reserve)

        rendered_steps: list[str] = []
        used_step_tokens = 0
        n_recent = len(self.recent_steps)
        for idx, step in enumerate(reversed(self.recent_steps)):
            avail = steps_budget - used_step_tokens
            if avail <= 0:
                break
            steps_left = n_recent - idx
            if steps_left > 1 and avail >= 36:
                per_sibling_floor = min(28, avail // steps_left)
                step_cap = max(per_sibling_floor, avail - per_sibling_floor * (steps_left - 1))
            else:
                step_cap = avail
            step_json = self._compact_step_json(step, step_cap)
            if not step_json:
                break
            step_cost = estimate_text_tokens(('\n' if rendered_steps else '') + step_json)
            if used_step_tokens + step_cost <= steps_budget:
                rendered_steps.append(step_json)
                used_step_tokens += step_cost
            else:
                break

        rendered_steps.reverse()
        recent_body = '\n'.join(rendered_steps)

        used_without_summary = estimate_text_tokens(prefix + summary_label + recent_label + recent_body)
        summary_budget = max(0, total_budget - used_without_summary)
        summary_body = _trim_summary_to_tokens(self.compressed_summary, summary_budget) if has_summary else ''

        rendered = prefix + summary_label + summary_body + recent_label + recent_body
        if estimate_text_tokens(rendered) > total_budget:
            return _truncate_to_tokens(rendered, total_budget, suffix='')
        return rendered

    def to_checkpoint_dict(self) -> dict[str, Any]:
        return self.model_dump(mode='json')

    @classmethod
    def from_checkpoint_dict(cls, data: dict[str, Any], *, summarizer: Callable[[list[ReactStepRecord]], str] | None = None) -> 'WorkingMemory':
        return cls(summarizer=summarizer, **data)
