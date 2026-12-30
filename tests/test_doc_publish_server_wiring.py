"""The server starts the doc publish worker with the doc relay and stops it
after the turn drains, alongside the scratchpad closes."""
import inspect

from cowork import server


def test_the_worker_starts_with_the_relay_and_stops_alongside_the_scratchpad_closes():
    source = inspect.getsource(server.lifespan)
    start = source.index("start_doc_publish_worker()")
    assert source.index("start_doc_relay()") < start
    stop = source.index("stop_docs(),")
    # After every turn drain, and in the same gather as the scratchpad closes:
    # the pod's grace period has no room for a wait of its own.
    assert source.index("drain_push_notifications()") < stop
    gather = source.rindex("asyncio.gather(", 0, stop)
    block = source[gather:source.index("\n        )", stop)]
    assert "drain_scratchpad_closes()" in block and "stop_docs()" in block
    # A failing worker stop must not cut the rest of the teardown short.
    assert "return_exceptions=True" in block


def test_queued_edits_are_written_before_what_carries_their_events_stops():
    source = inspect.getsource(server.lifespan)
    writers = source.index('step("writers", stop_doc_writers())')
    relay = source.index('step("relay", stop_doc_relay(')
    worker = source.index('step("publish_worker", stop_doc_publish_worker(')
    assert source.index("registry.shutdown()") < writers < min(relay, worker)
    # The relay's flush takes no time of its own, and neither step's failure stops the other.
    gather = source.rindex("asyncio.gather(", 0, relay)
    assert writers < gather and gather < worker
    assert "return_exceptions=True" in source[gather:source.index("\n            )", worker)]


def test_the_docs_stop_fits_in_the_scratchpad_closes_wait():
    from cowork.common.chat_session import drain_scratchpad_closes
    from cowork.docs import publish_queue, writer
    from cowork.docs.relay import DocRelay

    timeout = inspect.signature(drain_scratchpad_closes).parameters["timeout"].default
    flush_s = inspect.signature(DocRelay.stop).parameters["flush_s"].default
    assert writer.STOP_BUDGET_S + max(flush_s, publish_queue.STOP_BUDGET_S) <= timeout


def test_the_worker_stops_claiming_before_the_teardown_starts():
    source = inspect.getsource(server.lifespan)
    teardown = source.index("finally:", source.index("start_doc_publish_worker()"))
    pause = source.index("pause_doc_publish_worker(", teardown)
    assert pause < source.index("stop_draft_listener(", teardown)
    assert pause < source.index("stop_doc_publish_worker(getattr", teardown)
