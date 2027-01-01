"""The preceding sidecar must be able to read queues and settled records after a rollback."""

import json

import pytest
from alembic import command

from cowork.factory import lineage, otlp_store
from cowork.factory.connection_rules import migration_engine
from cowork.factory.measurement_writer import flush_due_requests
from tests.factory.test_engine_mindshub_total import priced_store
from tests.factory.test_factory_lineage import LIBRARY_FOLDER_ROLLBACK
from tests.factory.test_measurement_timing import when
from tests.factory.test_otlp_store import boundary, launch, request


@pytest.mark.sqlite_only  # It runs the SQLite lineage.
def test_downgrade_waits_for_hosted_evidence_and_converts_personal_queues(priced_store, factory_work_item_project):
    store = priced_store
    personal = launch(store, factory_work_item_project, session_id="personal")
    boundary(store, personal, 1, 1, open_turn=True, prompt="open")
    otlp_store.ingest_logs(capability=personal, observations=[request("personal-call", 3, "open"),
                                                              request("later-call", 3, "unmatched")])
    hosted = launch(store, factory_work_item_project, session_id="hosted", launch_mode="mindshub")
    otlp_store.ingest_logs(capability=hosted, observations=[request("hosted-call", 3, "late")])
    version = "SELECT version_num FROM alembic_version_factory ORDER BY version_num"
    initial = store.rows(sql=version)
    engine = migration_engine(db_uri=store.db_uri)

    def downgrade():
        with engine.begin() as db:
            config = lineage.factory_alembic_config()
            config.attributes["connection"] = db
            # A project's own Library folder rolls back first, as FACTORY.md says: its joins 7a86acf07a58 and
            # e325783e7cd2 build on the base's heads 56c8dfc6713b and 7c3f82a8683d, which the metering rollback drops
            # first, so that rollback alone would leave the Library folder's revision bd938e5909bb as a head.
            # A refused metering rollback undoes it too, in the same write.
            command.downgrade(config, LIBRARY_FOLDER_ROLLBACK)
            command.downgrade(config, "c6835d42ea91@a6e9c78b1510")

    try:
        # An older deployment serialized these optional fields even when null.
        with engine.begin() as db:
            db.exec_driver_sql("""UPDATE factory_pending_requests SET payload = json_set(payload, '$.claude_proxy', NULL)
                                   WHERE session_id = 'personal'""")
        for table in ("factory_pending_claude_observations", "factory_pending_requests"):
            assert store.rows(sql=f"SELECT count(*) FROM {table} WHERE session_id = 'hosted'") == [(1,)]
            with pytest.raises(RuntimeError, match="allow pending measurements to settle"):
                downgrade()
            assert store.rows(sql=version) == initial
            if table == "factory_pending_claude_observations":
                boundary(store, hosted, 1, 1, open_turn=True, prompt="late")
        boundary(store, hosted, 10, 1, open_turn=False, prompt="late")
        flush_due_requests(db_uri=store.db_uri, now=when(60))
        settled = "SELECT model, usd_list, unpriced_reason FROM factory_request_records WHERE request_id = 'hosted-call'"
        assert store.rows(sql=settled) == [("opus", None, "not_proxied")]

        downgrade()
        # The draft PR asks' revision sits on a6e9c78b1510 on its own branch, so the receipt's downgrade leaves it as a
        # head of its own, and the preceding sidecar, which lacks it, needs its own step down that branch. The Inbox
        # read state's join, f8aac905e9d7, sits beside the proxy's revisions and stays.
        assert store.rows(sql=version) == [("3c9ec1715df6",), ("f17cfa212d09",), ("f8aac905e9d7",)]
        with engine.begin() as db:
            config = lineage.factory_alembic_config()
            config.attributes["connection"] = db
            command.downgrade(config, "3c9ec1715df6@-1")
        assert store.rows(sql=version) == [("f17cfa212d09",), ("f8aac905e9d7",)]
        assert store.rows(sql=settled) == [("opus", None, None)]
        assert store.rows(sql="""SELECT json_extract(data, '$.price_source'), json_extract(data, '$.unpriced_reason')
                                   FROM factory_events WHERE kind='usage.request' AND session_id='hosted'""") == [
            ("unpriced", None),
        ]
        (payload,), = store.rows(sql="SELECT payload FROM factory_pending_requests WHERE session_id='personal'")
        assert "claude_proxy" not in json.loads(payload)
        (observation,), = store.rows(sql="SELECT observation FROM factory_pending_claude_observations WHERE session_id='personal'")
        assert json.loads(observation)["attributes"]["request_id"] == "later-call"
        assert not ({"served_model", "proxy_requested_model", "proxy_miss"} & json.loads(observation).keys())
    finally:
        engine.dispose()
