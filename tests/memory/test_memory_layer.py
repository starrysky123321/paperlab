import pytest
from module_agent.memory.domain.working_memory import WorkingMemory, ReactStepRecord
from module_agent.memory.domain.long_term import FeedbackAction
from module_agent.memory.adapters.database.repository import InMemoryMemoryRepository
from module_agent.memory.application.service import MemoryService


def test_working_memory_compacts_and_checkpoints():
    memory = WorkingMemory(objective='fix', pinned_facts=['Python 3.13'], max_token_budget=150, keep_recent_steps=2)
    for i in range(6):
        memory.add_step(ReactStepRecord(step=i, thought='investigate', action_name='search', observation='error signature: missing module', status='error', token_estimate=100))
    assert len(memory.recent_steps) == 2
    assert 'search' in memory.compressed_summary and 'missing module' in memory.compressed_summary
    assert 'Python 3.13' in memory.render_prompt_context()
    assert len(memory.render_prompt_context()) <= 600
    assert WorkingMemory.from_checkpoint_dict(memory.to_checkpoint_dict()) == memory


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.mark.anyio
async def test_profile_feedback_and_recall():
    service = MemoryService(InMemoryMemoryRepository(), embedder=lambda text: [1.0, 0.0] if 'cuda' in text.lower() else [0.0, 1.0])
    assert (await service.get_or_create_profile('u')).digest_enabled
    assert (await service.update_profile('u', research_topics=['ML'])).research_topics == ['ML']
    await service.record_feedback('u', 'p', 'Paper', FeedbackAction.LIKED, ['CUDA', 'cuda'])
    await service.record_feedback('u', 'q', 'Paper', FeedbackAction.DISMISSED, ['biology'])
    profile = await service.get_or_create_profile('u')
    assert profile.keywords == [] and profile.excluded_keywords == []
    assert len(await service.repository.list_feedback('u')) == 2
    await service.update_profile('u', personalization_enabled=False)
    await service.record_feedback('u', 'r', 'Private search', FeedbackAction.SEARCHED, ['gpu'])
    assert len(await service.repository.list_feedback('u')) == 2
    await service.clear_feedback('u')
    assert await service.repository.list_feedback('u') == []
    assert (await service.get_or_create_profile('u')).research_topics == ['ML']
    await service.remember_episode(paper_title='A', error_signature='cuda failure', error_category='gpu', root_cause='driver', fix_strategy='upgrade')
    await service.remember_episode(paper_title='B', error_signature='network failure', error_category='network', root_cause='dns', fix_strategy='retry')
    results = await service.recall_episodes('cuda failure', error_category='gpu')
    assert results[0].paper_title == 'A'


@pytest.mark.anyio
async def test_verified_objective_requires_retained_selection_and_enabled_owner():
    service = MemoryService(InMemoryMemoryRepository())
    for user in ("alice", "bob"):
        await service.get_or_create_profile(user)
    await service.record_feedback("alice", "p", "Paper", FeedbackAction.SELECTED_FOR_REPRO, ["edit distance"])
    await service.record_verified_objective("bob", "p", "Paper", "demo", "1")
    assert not await service.repository.list_feedback("bob")
    await service.record_verified_objective("alice", "p", "Another paper", "demo", "2")
    await service.update_profile("alice", personalization_enabled=False)
    await service.record_verified_objective("alice", "p", "Paper", "demo", "3")
    assert len(await service.repository.list_feedback("alice")) == 1
    await service.update_profile("alice", personalization_enabled=True)
    await service.clear_feedback("alice")
    await service.record_verified_objective("alice", "p", "Paper", "demo", "4")
    assert not await service.repository.list_feedback("alice")
