import json

from test_client_scope import decision, report


def x1(buffer_ms):
    return buffer_ms / (buffer_ms + 10000.0)


def test_context_mode_registration(services):
    _, _, store = services
    store.register_session("r1", "a", strategy="linucb_client", context_mode="none")
    assert store.get_state("r1")["config"]["context_mode"] == "none"
    store.register_session("r2", "b", strategy="linucb")  # default: no key, behaves as "decision"
    assert "context_mode" not in store.get_state("r2")["config"]
    for strategy, mode in (("ucb1", "none"), ("linucb", "bogus"), ("linucb", True)):
        try:
            store.register_session("bad", "c", strategy=strategy, context_mode=mode)
        except ValueError:
            continue
        raise AssertionError(f"{strategy}/{mode!r} accepted")
    try:
        store.register_session("r1", "d", strategy="linucb_client", context_mode="segment")
    except ValueError:
        pass
    else:
        raise AssertionError("different context mode must be a different run")


def test_none_mode_hides_the_buffer_from_the_policy(services, db):
    client, _, store = services
    store.register_session("run", "a", strategy="linucb_client", context_mode="none")
    _, token = decision(client)
    store.record_cmcd_event(dict(report(token), bl=8000))
    decision(client)
    assert json.loads(db.get("run:run:last_decision"))["context"] == [1.0, 0.0]
    assert float(db.hget("run:run:model:cdn-1", "a11")) == 0.0


def test_decision_mode_uses_the_buffer_in_the_decision(services, db):
    client, _, store = services
    store.register_session("run", "a", strategy="linucb_client", context_mode="decision")
    _, token = decision(client)
    store.record_cmcd_event(dict(report(token), bl=8000))
    decision(client)
    assert abs(json.loads(db.get("run:run:last_decision"))["context"][1] - x1(8000)) < 1e-9
    # the first response is credited with the context of the decision that carried it (buffer 0)
    assert float(db.hget("run:run:model:cdn-1", "a11")) == 0.0


def test_segment_mode_credits_the_segments_own_buffer(services, db):
    client, _, store = services
    store.register_session("run", "a", strategy="linucb_client", context_mode="segment")
    _, token = decision(client)
    assert store.record_cmcd_event(dict(report(token), bl=8000)) == "learned"
    decision(client)
    # decisions still use the session buffer ...
    assert abs(json.loads(db.get("run:run:last_decision"))["context"][1] - x1(8000)) < 1e-9
    # ... but the first segment is credited with its own buffer, not the decision's [1, 0]
    assert abs(float(db.hget("run:run:model:cdn-1", "a11")) - x1(8000) ** 2) < 1e-9
    assert abs(float(db.hget("run:run:sid:a:model:cdn-1", "b1"))
               - float(db.hget("run:run:sid:a:model:cdn-1", "reward_sum")) * x1(8000)) < 1e-9
    # a response without bl falls back to the decision context
    _, token2 = decision(client)
    store.record_cmcd_event(report(token2, sequence=1))  # no bl in this event
    assert db.hget("run:run:model:cdn-1", "n") == "2"
