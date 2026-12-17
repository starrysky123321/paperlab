from hmac import compare_digest

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from module_agent.auth.security import InvalidTokenError, decode_access_token
from module_agent.shared.config import AppSettings
from module_agent.api.workbench import is_workbench_public_path


def register_api_auth_middleware(
    application: FastAPI,
    settings: AppSettings,
) -> None:
    """注册生产环境 Bearer Token 鉴权中间件。"""

    @application.middleware("http")
    async def api_auth(request: Request, call_next):
        """校验当前 HTTP 请求是否携带有效凭据。"""
        if not _requires_authentication(request, settings):
            return await call_next(request)

        authorization = request.headers.get("Authorization", "")
        scheme, _, supplied = authorization.partition(" ")
        expected = settings.api_auth_token.strip()
        prefix = f"{settings.api_prefix.rstrip('/')}/v1"
        path = request.url.path
        # Personalized routes also verify the account and resource owner in their handlers.
        root = settings.api_prefix.rstrip("/")
        user_post = request.method == "POST" and path.rstrip("/") in {
            f"{root}/search", f"{root}/literature/search", f"{root}/code/discover",
        }
        user_route = user_post or path in {f"{prefix}/auth/me", f"{prefix}/auth/onboarding", f"{prefix}/memory/episodes", f"{prefix}/memory/episodes/recall"} or path.startswith(
            (f"{prefix}/digest/", f"{prefix}/memory/profiles/", f"{prefix}/react/")
        )
        if scheme.lower() == "bearer" and user_route:
            try:
                decode_access_token(supplied)
            except InvalidTokenError:
                pass
            else:
                request.state.authenticated = True
                return await call_next(request)
        if (
            scheme.lower() != "bearer"
            or not supplied
            or not compare_digest(supplied, expected)
        ):
            return JSONResponse(
                status_code=401,
                content={
                    "detail": "Valid bearer authentication is required",
                    "code": "authentication_required",
                },
                headers={"WWW-Authenticate": "Bearer"},
            )
        request.state.authenticated = True
        return await call_next(request)


def _requires_authentication(
    request: Request,
    settings: AppSettings,
) -> bool:
    if settings.app_env.lower() != "production":
        return False
    if is_workbench_public_path(request.url.path):
        return False
    public_paths = {
        f"{settings.api_prefix.rstrip('/')}/v1/auth/register",
        f"{settings.api_prefix.rstrip('/')}/v1/auth/login",
        f"{settings.api_prefix}/health/",
        f"{settings.api_prefix}/health",
        f"{settings.api_prefix}/health/ready",
        "/docs",
        "/openapi.json",
        "/metrics",
    }
    return request.url.path not in public_paths
