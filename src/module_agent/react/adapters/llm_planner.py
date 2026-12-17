"""Connect the ReAct JSON planner to the shared Qwen client."""
from module_agent.react.application.engine import JsonLlmReactPlanner
from module_agent.shared.config import app_settings
from module_agent.shared.llm.call import observed_model_call
from module_agent.shared.llm.qwen_client import qwen_client_manager


def build_llm_react_planner(*, stage: str = 'react_planner') -> JsonLlmReactPlanner:
    async def complete(prompt: str) -> str:
        async with observed_model_call(
            stage=stage, model=app_settings.qwen_model,
            timeout_seconds=app_settings.qwen_call_timeout_seconds,
        ):
            response = await qwen_client_manager.get_client().chat.completions.create(
                model=app_settings.qwen_model,
                messages=[{'role': 'user', 'content': prompt}],
                response_format={'type': 'json_object'},
            )
        return response.choices[0].message.content or ''

    return JsonLlmReactPlanner(complete)
