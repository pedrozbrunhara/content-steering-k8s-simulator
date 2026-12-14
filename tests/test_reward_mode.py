import json
import math

import pytest

import store as telemetry_store
from store import segment_qoe, segment_quality
from test_client_scope import decision, report


def mean_reward(db, key="run:run:model:cdn-1"):
    return float(db.hget(key, "reward_sum")) / float(db.hget(key, "n"))


def qoe_report(token, sequence=0, br=2500, bl=8000, ttlb=100):
    return dict(report(token, duration=ttlb, sequence=sequence), br=br, bl=bl)


def test_quality_follows_the_log_law_of_gama_et_al():
    assert abs(segment_quality(2500) - 5.0) < 0.01  # q(s_max) = a1 ln(a2) = 5
    assert abs(segment_quality(800) - 0.779 * math.log(613.848 * 800 / 2500)) < 1e-9
    assert segment_quality(10) == 1.0 and segment_quality(9999) == 5.0  # clipped to [1, 5]


def test_segment_qoe_subtracts_switch_and_stall():
    assert segment_qoe(5.0, None, 0.0) == 5.0
    assert abs(segment_qoe(4.1, 5.0, 0.0) - 3.2) < 1e-9
    assert abs(segment_qoe(5.0, 5.0, 1.5) - 3.5) < 1e-9
    assert segment_qoe(1.0, 5.0, 3.0) == 0.0


def test_registration_validates_reward_mode(services):
    _, _, store = services
    store.register_session("r1", "a", strategy="ucb1", reward_mode="qoe_ttlb")
    config = store.get_state("r1")["config"]
    assert config["reward_mode"] == "qoe_ttlb" and config["qoe_weight"] == 0.5
    store.register_session("r2", "b", strategy="ucb1")
    assert "reward_mode" not in store.get_state("r2")["config"]
    for kwargs in (dict(reward_mode="bogus"), dict(reward_mode="qoe", qoe_weight=0.3),
                   dict(qoe_weight=0.3), dict(reward_mode="qoe_ttlb", qoe_weight=1.5)):
        with pytest.raises(ValueError):
            store.register_session("bad", "c", strategy="ucb1", **kwargs)
    with pytest.raises(ValueError):  # a different reward is a different run
        store.register_session("r1", "d", strategy="ucb1", reward_mode="qoe")


def test_default_reward_is_unchanged(services, db):
    client, _, store = services
    store.register_session("run", "a", strategy="ucb1")
    _, token = decision(client)
    assert store.record_cmcd_event(qoe_report(token, br=800)) == "learned"
    assert abs(mean_reward(db) - 4000 / (4000 + 5 * 100)) < 1e-9


def test_qoe_reward_uses_bitrate_switch_and_stall(services, db):
    client, _, store = services
    store.register_session("run", "a", strategy="ucb1_client", reward_mode="qoe")
    _, token = decision(client)
    assert store.record_cmcd_event(qoe_report(token, sequence=0, br=2500)) == "learned"
    assert abs(mean_reward(db) - 1.0) < 1e-3
    # switch down to 360p and a download 1.5 s longer than the 500 ms buffer
    assert store.record_cmcd_event(qoe_report(token, sequence=1, br=800, bl=500, ttlb=2000)) == "learned"
    q = segment_quality(800)
    expected = segment_qoe(q, segment_quality(2500), 1.5) / 5
    total = float(db.hget("run:run:model:cdn-1", "reward_sum"))
    assert abs(total - (segment_quality(2500) / 5 + expected)) < 1e-9
    assert abs(float(db.hget("session:a", "last_quality")) - q) < 1e-9
    audit = [json.loads(e[1]["data"]) for e in db.xrange("run:run:observations")]
    updates = [a for a in audit if a["source"] == "learning_update"]
    assert updates[-1]["reward_mode"] == "qoe" and abs(updates[-1]["stall_s"] - 1.5) < 1e-9


def test_empty_buffer_is_startup_not_stall(services, db):
    client, _, store = services
    store.register_session("run", "a", strategy="ucb1", reward_mode="qoe")
    _, token = decision(client)
    assert store.record_cmcd_event(qoe_report(token, br=2500, bl=0, ttlb=900)) == "learned"
    assert abs(mean_reward(db) - segment_quality(2500) / 5) < 1e-9


def test_mixed_reward_weights_qoe_and_delivery_time(services, db):
    client, _, store = services
    store.register_session("run", "a", strategy="linucb", reward_mode="qoe_ttlb", qoe_weight=0.25)
    _, token = decision(client)
    assert store.record_cmcd_event(qoe_report(token, br=2500, ttlb=400)) == "learned"
    expected = 0.25 * segment_quality(2500) / 5 + 0.75 * 4000 / (4000 + 5 * 400)
    assert abs(mean_reward(db) - expected) < 1e-9


def test_qoe_reward_needs_the_bitrate_and_errors_still_score_zero(services, db):
    client, _, store = services
    store.register_session("run", "a", strategy="ucb1", reward_mode="qoe")
    _, token = decision(client)
    assert store.record_cmcd_event(report(token)) == "missing_bitrate"
    assert store.record_cmcd_event(dict(report(token, sequence=1), rc=503)) == "learned"
    assert mean_reward(db) == 0.0


def test_reward_modes_listed_once():
    assert telemetry_store.REWARD_MODES == ("ttlb", "qoe", "qoe_ttlb")
