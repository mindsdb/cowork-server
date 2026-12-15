"""The usage summary route, which Factory health's Export… saves: a .zip that
holds the signed-in account's usage summary as one JSON file. It reads and
changes nothing, so it asks for no window proof."""

from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError, version

from fastapi import APIRouter, Depends, Response

from cowork.api.v1.endpoints.guards import require_single_user
from cowork.common.settings.app_settings import get_app_settings
from cowork.factory.checkout import read_checkout_revision
from cowork.factory.environment import require_factory_owner
from cowork.factory.schemas import factory_api_digest, factory_api_markers
from cowork.factory.usage_summary import (
    FACTORY_USAGE_SUMMARY_PATH,
    SummaryVersions,
    accepted_version,
    read_usage_summary,
    summary_file_stem,
    usage_summary_zip,
)
from cowork.factory.work_item_cost import read_cost_lines
from cowork.factory.write_path import read_transaction

router = APIRouter(dependencies=[Depends(require_single_user)])


def _anton_version() -> str | None:
    """The installed anton-agent, as /health reports it to the readout."""
    try:
        return version("anton-agent")
    except PackageNotFoundError:
        return None


@router.get(
    FACTORY_USAGE_SUMMARY_PATH,
    response_class=Response,
    responses={
        200: {"content": {"application/zip": {}}, "description": "the usage summary's .zip"},
        401: {"description": "signed_in_account_required: the Factory desktop's window is signed out"},
    },
)
def factory_usage_summary(
    app_version: str | None = None, claude_version: str | None = None, codex_version: str | None = None,
    owner: str = Depends(require_factory_owner),
) -> Response:
    """The signed-in account's usage summary of every local day so far. The
    window sends the versions only it reads; one that doesn't look like a
    version is left out, never refused."""
    markers = factory_api_markers()
    versions = SummaryVersions(
        server_commit=read_checkout_revision().commit, api_digest=factory_api_digest(markers=markers),
        api_markers=list(markers), anton=accepted_version(_anton_version()), app=accepted_version(app_version),
        claude=accepted_version(claude_version), codex=accepted_version(codex_version),
    )
    now = datetime.now(UTC)
    with read_transaction(db_uri=get_app_settings().database.uri) as session:
        summary = read_usage_summary(
            session=session, user_id=owner, now=now, versions=versions, cost_lines=read_cost_lines(session=session),
        )
    return Response(
        content=usage_summary_zip(summary), media_type="application/zip",
        headers={"Content-Disposition": f'attachment; filename="{summary_file_stem(now=now)}.zip"',
                 "Cache-Control": "no-store"},
    )
