from typing import Annotated

from fastapi import Depends, HTTPException
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy.ext.asyncio import AsyncSession

from module_agent.auth.adapters.database.repository import SqlAlchemyUserRepository
from module_agent.auth.domain.user import AgentUser
from module_agent.auth.security import InvalidTokenError, decode_access_token
from module_agent.shared.database.session import get_database_session


def get_user_repository(
    session: Annotated[AsyncSession, Depends(get_database_session, scope="function")],
) -> SqlAlchemyUserRepository:
    return SqlAlchemyUserRepository(session)


Repository = Annotated[SqlAlchemyUserRepository, Depends(get_user_repository)]
bearer = HTTPBearer(auto_error=False)


def unauthorized() -> HTTPException:
    return HTTPException(status_code=401, detail="Invalid credentials", headers={"WWW-Authenticate": "Bearer"})


async def current_user(
    repository: Repository,
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(bearer)],
) -> AgentUser:
    if credentials is None:
        raise unauthorized()
    try:
        claims = decode_access_token(credentials.credentials)
    except InvalidTokenError:
        raise unauthorized() from None
    user = await repository.get_by_id(claims["sub"])
    if user is None:
        raise unauthorized()
    return user


CurrentUser = Annotated[AgentUser, Depends(current_user)]


def require_owner(user: AgentUser, user_id: str | None) -> None:
    if user_id is not None and user.id != user_id:
        raise HTTPException(status_code=404, detail="Resource not found")
