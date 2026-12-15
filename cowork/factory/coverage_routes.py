"""The coverage route, which Factory health reads: what Cowork sees of each of
the signed-in account's agents. It reads and changes nothing, so it asks for
no window proof."""

from datetime import UTC, datetime

from fastapi import APIRouter, Depends

from cowork.api.v1.endpoints.guards import require_single_user
from cowork.common.settings.app_settings import get_app_settings
from cowork.factory.coverage import read_factory_coverage
from cowork.factory.environment import require_factory_owner
from cowork.factory.schemas import FACTORY_COVERAGE_PATH, FactoryCoverage
from cowork.factory.write_path import read_transaction

router = APIRouter(dependencies=[Depends(require_single_user)])


@router.get(
    FACTORY_COVERAGE_PATH,
    responses={401: {"description": "signed_in_account_required: the Factory desktop's window is signed out"}},
)
def factory_coverage(owner: str = Depends(require_factory_owner)) -> FactoryCoverage:
    """The coverage groups of the signed-in account's records, its engineers
    per harness, and each of its open sessions' hook share and telemetry state."""
    with read_transaction(db_uri=get_app_settings().database.uri) as session:
        return read_factory_coverage(session=session, user_id=owner, now=datetime.now(UTC))
