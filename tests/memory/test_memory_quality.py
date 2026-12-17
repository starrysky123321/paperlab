from __future__ import annotations

import json
import math
from typing import Any

import pytest

from module_agent.memory.adapters.database.repository import InMemoryMemoryRepository
from module_agent.memory.application.service import MemoryService
from module_agent.memory.domain.working_memory import (
    ReactStepRecord,
    WorkingMemory,
    estimate_text_tokens,
)
from module_agent.react.adapters.tools import RecallMemoryTool


@pytest.fixture
def anyio_backend() -> str:
    return 'asyncio'


def _assert_recent_steps_valid_json(rendered: str) -> list[dict[str, Any]]:
    marker = '\n\nRecent steps:\n'
    assert marker in rendered
    tail = rendered.split(marker, 1)[1].strip()
    if not tail:
        return []
    parsed: list[dict[str, Any]] = []
    for line in tail.splitlines():
        parsed.append(json.loads(line))
    return parsed


def test_working_memory_cjk_budget_and_compaction() -> None:
    cjk_obs = '错误：张量设备不一致，预期 cuda:0 实际为 cpu，请检查数据加载器和模型参数设备映射逻辑。' * 4
    memory = WorkingMemory(
        objective='修复中英文混合设备报错 CUDA device mismatch',
        pinned_facts=['关键事实：tests/ 只读', 'CUDA target=cuda:0'],
        max_token_budget=180,
        keep_recent_steps=2,
    )
    for idx in range(1, 6):
        memory.add_step(
            ReactStepRecord(
                step=idx,
                thought=f'第{idx}步排查设备映射',
                action_name='run_in_sandbox',
                observation=f'STEP_{idx}_TAG ' + cjk_obs,
                status='error' if idx < 5 else 'ok',
                token_estimate=30,
            )
        )
    rendered = memory.render_prompt_context()
    assert estimate_text_tokens(rendered) <= 180
    assert len(rendered) <= 180 * 4
    assert '关键事实：tests/ 只读' in rendered
    assert 'STEP_5_TAG' in rendered
    parsed = _assert_recent_steps_valid_json(rendered)
    assert any(item.get('step') == 5 for item in parsed)


def test_working_memory_ultra_long_step_preserves_newest_and_valid_json() -> None:
    huge = 'TRACEBACK_HEAD: AssertionError\n' + ('verbose_noise_line ' * 30 + '\n') * 20 + 'TRACEBACK_TAIL: line 42'
    memory = WorkingMemory(
        objective='Fix assertion',
        pinned_facts=['Python 3.13'],
        max_token_budget=200,
        keep_recent_steps=2,
    )
    memory.add_step(ReactStepRecord(step=1, thought='list', action_name='list_dir', observation='OLD_1', status='ok', token_estimate=20))
    memory.add_step(ReactStepRecord(step=2, thought='run', action_name='run_in_sandbox', observation=huge, status='error', token_estimate=1500))
    memory.add_step(ReactStepRecord(step=3, thought='read', action_name='read_file', observation='NEWEST_STEP_3_OK', status='ok', token_estimate=20))

    rendered = memory.render_prompt_context()
    assert estimate_text_tokens(rendered) <= 200
    assert len(rendered) <= 800
    assert 'Python 3.13' in rendered
    assert 'NEWEST_STEP_3_OK' in rendered
    assert 'TRACEBACK_HEAD' in rendered
    parsed = _assert_recent_steps_valid_json(rendered)
    assert [item['step'] for item in parsed] == [2, 3]


def test_working_memory_deduplicates_pinned_facts_and_handles_small_budget() -> None:
    memory = WorkingMemory(
        objective='Fix config',
        pinned_facts=['Fact A', 'Fact A', '  Fact A  ', '', 'Fact B', 'Fact B'],
        max_token_budget=85,
        keep_recent_steps=2,
    )
    assert memory.pinned_facts == ['Fact A', 'Fact B']
    assert memory.add_pinned_fact('Fact A') is False
    assert memory.add_pinned_fact('Fact C') is True
    # Even if an external caller mutates pinned_facts directly, render deduplicates.
    memory.pinned_facts.append('Fact B')

    memory.add_step(ReactStepRecord(step=1, thought='step1', action_name='read_file', observation='OBS_1', status='ok', token_estimate=20))
    memory.add_step(ReactStepRecord(step=2, thought='step2', action_name='edit_file', observation='OBS_2', status='ok', token_estimate=20))
    memory.add_step(ReactStepRecord(step=3, thought='step3', action_name='run_acceptance', observation='OBS_3_NEWEST', status='ok', token_estimate=20))

    rendered = memory.render_prompt_context()
    assert estimate_text_tokens(rendered) <= 85
    assert rendered.count('- Fact A') == 1
    assert rendered.count('- Fact B') == 1
    assert 'OBS_3_NEWEST' in rendered
    _assert_recent_steps_valid_json(rendered)


def test_working_memory_checkpoint_recovery_with_extra_metadata_and_summarizer() -> None:
    called: list[int] = []

    def custom_summarizer(old: list[ReactStepRecord]) -> str:
        called.append(len(old))
        return f'CUSTOM_SUMMARY:{len(old)}'

    memory = WorkingMemory(
        objective='Restore checkpoint',
        pinned_facts=['Fact 1'],
        max_token_budget=120,
        keep_recent_steps=1,
        summarizer=custom_summarizer,
    )
    for i in range(1, 5):
        memory.add_step(
            ReactStepRecord(step=i, thought='check', action_name='run_in_sandbox', observation=f'RUN_{i}_OUT ' + ('x' * 120), status='error', token_estimate=60)
        )
    assert called
    assert 'CUSTOM_SUMMARY:' in memory.compressed_summary

    ckpt = memory.to_checkpoint_dict()
    ckpt['verification'] = {'verified': False, 'status': 'unverified'}
    restored = WorkingMemory.from_checkpoint_dict(ckpt, summarizer=custom_summarizer)
    assert restored == memory
    assert restored.render_prompt_context() == memory.render_prompt_context()


@pytest.mark.anyio
async def test_long_term_unverified_does_not_crowd_out_verified_and_distinguishes_modes() -> None:
    svc = MemoryService(InMemoryMemoryRepository())
    await svc.remember_episode(
        paper_title='YAML Paper',
        error_signature="ModuleNotFoundError: No module named 'yaml'",
        error_category='dependency',
        root_cause='Missing PyYAML dependency',
        fix_strategy='Add pyyaml to dependencies',
        verified=True,
        tags=['yaml', 'pyyaml'],
    )
    for idx in range(6):
        await svc.remember_episode(
            paper_title=f'Unverified YAML attempt {idx}',
            error_signature="ModuleNotFoundError: No module named 'yaml'",
            error_category='dependency',
            root_cause='Unverified guess',
            fix_strategy=f'Unverified fix {idx}',
            verified=False,
            tags=['yaml', 'pyyaml', 'modulenotfounderror'],
        )

    # Generic recall_episodes returns verified first, then relevant unverified within limit
    generic = await svc.recall_episodes("ModuleNotFoundError: No module named 'yaml'", error_category='dependency', limit=5)
    assert generic and generic[0].verified is True and generic[0].root_cause == 'Missing PyYAML dependency'
    assert any(not ep.verified for ep in generic)

    # Strict verified-only entrypoint excludes all unverified entries
    verified_only = await svc.recall_verified_episodes("ModuleNotFoundError: No module named 'yaml'", error_category='dependency', limit=5)
    assert len(verified_only) == 1
    assert verified_only[0].verified is True

    # Agent RecallMemoryTool sees the verified match without crowding out
    tool = RecallMemoryTool(svc)
    tool_res = await tool.execute({'query': "ModuleNotFoundError: No module named 'yaml'", 'error_category': 'dependency', 'limit': 5})
    assert tool_res.success
    assert 'Missing PyYAML dependency' in tool_res.output
    assert 'Unverified fix' not in tool_res.output


@pytest.mark.anyio
async def test_long_term_only_unverified_matches_generic_vs_verified_only() -> None:
    svc = MemoryService(InMemoryMemoryRepository())
    await svc.remember_episode(
        paper_title='Tentative',
        error_signature='ImportError: cannot import name foo',
        error_category='import',
        root_cause='Tentative guess',
        fix_strategy='Untested patch',
        verified=False,
    )
    generic = await svc.recall_episodes('ImportError: cannot import name foo', limit=5)
    assert len(generic) == 1 and generic[0].verified is False

    verified_only = await svc.recall_episodes('ImportError: cannot import name foo', limit=5, verified_only=True)
    assert verified_only == []

    tool = RecallMemoryTool(svc)
    tool_res = await tool.execute({'query': 'ImportError: cannot import name foo', 'limit': 5})
    assert tool_res.output == 'No verified fixes found.'


@pytest.mark.anyio
async def test_long_term_empty_and_unrelated_queries_return_empty() -> None:
    svc = MemoryService(InMemoryMemoryRepository())
    await svc.remember_episode(
        paper_title='GPU Paper',
        error_signature='RuntimeError: CUDA out of memory',
        error_category='gpu',
        root_cause='Batch size too large',
        fix_strategy='Reduce batch size',
        verified=True,
        tags=['cuda', 'oom'],
    )
    for bad_query in ('', '   ', '\n\t', '--- ??? !!!', 'error', 'of', 'astrophysics telescope optics', 'the module in error failed'):
        assert await svc.recall_episodes(bad_query, limit=5) == []
    # Matching error_category alone with zero overlapping signal must not recall
    assert await svc.recall_episodes('postgresql transaction wraparound', error_category='gpu', limit=5) == []


@pytest.mark.anyio
async def test_long_term_bilingual_cjk_and_distractor_ranking() -> None:
    svc = MemoryService(InMemoryMemoryRepository())
    await svc.remember_episode(
        paper_title='YAML Config Parser Benchmark',
        error_signature="ModuleNotFoundError: No module named 'scipy'",
        error_category='dependency',
        root_cause='Missing scipy package',
        fix_strategy='Install scipy',
        verified=True,
    )
    await svc.remember_episode(
        paper_title='Graph Pipeline',
        error_signature="ModuleNotFoundError: No module named 'yaml'",
        error_category='dependency',
        root_cause='Missing pyyaml package',
        fix_strategy='Install pyyaml',
        verified=True,
        tags=['yaml'],
    )
    await svc.remember_episode(
        paper_title='中文多模态训练',
        error_signature='RuntimeError: Expected tensors on same device',
        error_category='runtime',
        root_cause='输入张量未迁移至模型设备导致显存计算报错',
        fix_strategy='调用 tensor.to(model.device)',
        verified=True,
    )

    res_yaml = await svc.recall_verified_episodes("ModuleNotFoundError: No module named 'yaml'", error_category='dependency', limit=5)
    assert res_yaml and res_yaml[0].fix_strategy == 'Install pyyaml'

    res_cjk = await svc.recall_verified_episodes('模型 设备 迁移 报错', limit=5)
    assert res_cjk and res_cjk[0].error_category == 'runtime'


@pytest.mark.anyio
async def test_long_term_vector_wiring_and_malformed_or_failing_embedder_fallback() -> None:
    # 1. Embedder throws exception -> graceful fallback on remember & recall
    def broken_embedder(text: str) -> list[float]:
        del text
        raise RuntimeError('embedder unreachable')

    svc_broken = MemoryService(InMemoryMemoryRepository(), embedder=broken_embedder)
    ep = await svc_broken.remember_episode(
        paper_title='P',
        error_signature='ValueError: bad shape',
        error_category='shape',
        root_cause='missing transpose',
        fix_strategy='transpose tensor',
        verified=True,
    )
    assert ep.embedding is None
    recalled = await svc_broken.recall_episodes('ValueError: bad shape', limit=5)
    assert len(recalled) == 1

    # 2. Malformed embeddings (NaN / Inf / bool / zero-norm / dimension mismatch) never break sorting or leak NaN
    svc_vec = MemoryService(InMemoryMemoryRepository())
    bad_passed = await svc_vec.remember_episode(
        paper_title='NaN Passed',
        error_signature='KeyError: missing alpha',
        error_category='key',
        root_cause='missing key alpha',
        fix_strategy='add alpha',
        verified=True,
        embedding=[float('nan'), 1.0],
    )
    assert bad_passed.embedding is None

    e_good = await svc_vec.remember_episode(
        paper_title='Valid Vec',
        error_signature='KeyError: missing beta',
        error_category='key',
        root_cause='missing key beta',
        fix_strategy='add beta',
        verified=True,
        embedding=[1.0, 0.0],
    )
    e_inf = await svc_vec.remember_episode(
        paper_title='Inf Vec',
        error_signature='KeyError: missing gamma',
        error_category='key',
        root_cause='missing key gamma',
        fix_strategy='add gamma',
        verified=True,
    )
    e_inf.embedding = [float('inf'), 0.0]
    await svc_vec.repository.save_episode(e_inf)

    e_dim = await svc_vec.remember_episode(
        paper_title='Dim Mismatch',
        error_signature='KeyError: missing delta',
        error_category='key',
        root_cause='missing key delta',
        fix_strategy='add delta',
        verified=True,
        embedding=[1.0, 0.0, 0.0],
    )
    assert e_dim.embedding is not None and math.isfinite(e_dim.embedding[0])

    svc_vec.embedder = lambda q: [1.0, 0.0] if 'beta' in q else [0.0, 1.0]
    vec_res = await svc_vec.recall_episodes('missing beta', limit=5)
    assert vec_res and vec_res[0].id == e_good.id


@pytest.mark.anyio
async def test_agent_distinguishes_missing_modules_and_ignores_traceback_location() -> None:
    svc = MemoryService(InMemoryMemoryRepository())
    await svc.remember_episode(
        paper_title='Training', error_category='dependency',
        error_signature="ModuleNotFoundError: No module named 'pillow_ext'",
        root_cause='Missing package', fix_strategy='Install pillow_ext', verified=True,
    )
    tool = RecallMemoryTool(svc)
    for module, expected in [('pillow_ext', True), ('torch_ext', False)]:
        result = await tool.execute({'query': f"ModuleNotFoundError: No module named '{module}' at src/loader.py:39"})
        assert result.success
        assert ('Install pillow_ext' in result.output) is expected


@pytest.mark.anyio
async def test_agent_distinguishes_different_timeout_causes() -> None:
    svc = MemoryService(InMemoryMemoryRepository())
    await svc.remember_episode(
        paper_title='Training', error_category='timeout',
        error_signature='TimeoutError: worker took too long',
        root_cause='Infinite loop', fix_strategy='Fix loop', verified=True,
    )
    assert not await svc.recall_verified_episodes('TimeoutError: database pool exhausted')
    assert await svc.recall_verified_episodes('TimeoutError: worker took too long (61s)')
