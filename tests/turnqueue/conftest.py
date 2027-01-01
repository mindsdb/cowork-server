import pytest

from cowork.services import mindshub_teams
from cowork.services.mindshub_client import (
    CallerTtlCache,
    MindsHubAnswer,
    MindsHubReply,
)


@pytest.fixture(autouse=True)
def no_mindshub_reads(monkeypatch):
    """A remote turn reads the caller's ZDR state from MindsHub (``zdr_state_for``) unless the test hands it one.
    Unstubbed, that read went to the public auth host, and a slow answer outlasted a test's own 5 s wait. Here
    MindsHub can't be asked, as when it is down, and each test gets empty caches, so no answer one test stored
    reaches another. A test that needs an answer patches ``get_mindshub_reply`` or ``zdr_state_for`` itself."""

    async def unreachable(path: str, bearer_token: str) -> MindsHubReply:
        return MindsHubReply(MindsHubAnswer.UNREACHABLE)

    monkeypatch.setattr(mindshub_teams, "get_mindshub_reply", unreachable)
    monkeypatch.setattr(mindshub_teams, "_permissions_cache", CallerTtlCache(keep_s=mindshub_teams._MAX_THROTTLED_AGE_S))
    monkeypatch.setattr(mindshub_teams, "_teams_cache", CallerTtlCache(keep_s=mindshub_teams._MAX_THROTTLED_AGE_S))
