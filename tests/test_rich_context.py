import json
import random

import pytest

from policies import RICH_FEATURES, _linucb_score, _linucb_score_d, blend_stats, rank_pathways, rich_context
from test_client_scope import decision, report

PATHS = ["cdn-1", "cdn-2", "cdn-3"]


def video(token, pathway="cdn-1", ttlb=100, sequence=0, **cmcd):
    return dict(report(token, pathway=pathway, duration=ttlb, sequence=sequence), **cmcd)


def test_rich_context_is_normalised_and_neutral_when_unmeasured():
    assert rich_context({}, 0.0) == [1.0, 0.0, 0.5, 0.5, 0.5, 0.5, 0.5]
    x = rich_context({"ttlb_ewma:cdn-2": "500", "mtp_kbps": "100000", "br_kbps": "800"}, 10000.0)
    assert len(x) == len(RICH_FEATURES) == 7
    assert x[1] == 0.5 and x[3] == 0.5 and x[2] == 0.5 and x[5] == 0.5 and abs(x[6] - 0.32) < 1e-9
    assert all(0 <= v <= 1 for v in x)


def test_general_linucb_matches_the_two_dimensional_closed_form():
    stats = {"a00": 7, "a01": 2.5, "a11": 1.7, "b0": 5.1, "b1": 1.9}
    general = {"A0_0": 7, "A0_1": 2.5, "A1_1": 1.7, "B0": 5.1, "B1": 1.9}
    for x in ([1.0, 0.0], [1.0, 0.4], [1.0, 0.9]):
        assert abs(_linucb_score(stats, x) - _linucb_score_d(general, x)) < 1e-9


def updates(x, reward, n):
    stats = {"n": n, "reward_sum": reward * n}
    for i, xi in enumerate(x):
        stats[f"B{i}"] = reward * xi * n
        for j in range(i, len(x)):
            stats[f"A{i}_{j}"] = xi * x[j] * n
    return stats


def test_linucb_learns_that_each_cdn_is_good_where_its_ttlb_is_low():
    # Two kinds of clients: one sees cdn-1 fast (low ttlb feature), the other cdn-2.
    near1 = [1.0, 0.3, 0.1, 0.4, 0.4, 0.5, 1.0]
    near2 = [1.0, 0.3, 0.4, 0.1, 0.4, 0.5, 1.0]
    stats = {p: {} for p in PATHS}
    for p, good, bad in (("cdn-1", near1, near2), ("cdn-2", near2, near1)):
        a, b = updates(good, 0.9, 40), updates(bad, 0.4, 40)
        stats[p] = {k: a.get(k, 0) + b.get(k, 0) for k in set(a) | set(b)}
    stats["cdn-3"] = updates([1.0, 0.3, 0.4, 0.4, 0.4, 0.5, 1.0], 0.5, 80)
    first = lambda x: rank_pathways("linucb", PATHS, stats, x, random.Random(1))[0]
    assert first(near1) == "cdn-1" and first(near2) == "cdn-2"


def test_blend_keeps_the_rich_statistics():
    blended = blend_stats({"n": 1, "A2_3": 0.2}, {"n": 10, "A2_3": 1.0, "B4": 3.0}, 5.0)
    assert abs(blended["A2_3"] - 0.7) < 1e-9 and abs(blended["B4"] - 1.5) < 1e-9


def test_rich_mode_end_to_end(services, db):
    client, _, store = services
    store.register_session("run", "a", strategy="linucb", context_mode="rich")
    _, token = decision(client)
    first = json.loads(db.get("run:run:last_decision"))
    assert first["context"] == [1.0, 0.0, 0.5, 0.5, 0.5, 0.5, 0.5]
    assert first["context_features"] == list(RICH_FEATURES)
    assert store.record_cmcd_event(video(token, ttlb=200, bl=4000, br=2500, mtp=50000)) == "learned"
    assert store.record_cmcd_event(video(token, ttlb=400, sequence=1)) == "learned"
    session = db.hgetall("session:a")
    assert abs(float(session["ttlb_ewma:cdn-1"]) - (0.3 * 400 + 0.7 * 200)) < 1e-9
    model = db.hgetall("run:run:model:cdn-1")
    assert float(model["A0_0"]) == 2.0 and float(model["A2_2"]) == 2 * 0.25
    assert "A6_6" in model and "a00" in model  # legacy fields stay for the other modes
    decision(client)
    x = json.loads(db.get("run:run:last_decision"))["context"]
    assert abs(x[2] - 260 / 760) < 1e-9 and x[3] == x[4] == 0.5
    assert abs(x[5] - 50000 / 150000) < 1e-9 and x[6] == 1.0
    (record, _) = store.get_learning_log("run")["records"]
    assert len(record["context"]) == 7 and record["context_features"] == list(RICH_FEATURES)


def test_rich_mode_only_for_linucb(services):
    _, _, store = services
    with pytest.raises(ValueError):
        store.register_session("r", "a", strategy="ucb1", context_mode="rich")
    store.register_session("r", "a", strategy="linucb_client", context_mode="rich")
