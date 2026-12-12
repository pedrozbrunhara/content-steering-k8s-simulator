import json
import random
from urllib.parse import parse_qs, urlsplit

import policies
import store as telemetry_store
from policies import blend_stats, rank_pathways

PATHS = ["cdn-1", "cdn-2", "cdn-3"]


def decision(client, run="run", sid="a"):
    data = client.get(f"/manifest.json?run_id={run}&sid={sid}").get_json()
    return data, parse_qs(urlsplit(data["RELOAD-URI"]).query)["decision_id"][0]


def report(token, sid="a", pathway="cdn-1", duration=100, sequence=0):
    return dict(e="rr", sid=sid, sn=sequence, ts=123456, ot="v", rc=200, ttlb=duration, d=4000,
                url=f"https://{pathway}.default.svc.cluster.local/video/seg-1.m4s?cs_decision={token}")


def seed_model(db, key, means, n):
    for path, mean in means.items():
        db.hset(f"{key}:{path}", mapping={"n": n, "reward_sum": mean * n, "a00": n, "a01": 0,
                                           "a11": 0, "b0": mean * n, "b1": 0})


def test_blend_caps_shared_evidence_at_prior_strength():
    shared = {"n": 20, "reward_sum": 18, "a00": 20, "a01": 0, "a11": 0, "b0": 18, "b1": 0}
    blended = blend_stats({}, shared, 5.0)
    assert blended["n"] == 5 and abs(blended["reward_sum"] - 4.5) < 1e-9
    small = blend_stats({"n": 2, "reward_sum": 1}, {"n": 2, "reward_sum": 2}, 5.0)
    assert small["n"] == 4 and small["reward_sum"] == 3  # small shared model counts in full
    assert blend_stats({"n": 3, "reward_sum": 1}, {}, 5.0)["n"] == 3  # nothing to blend


def test_zero_prior_ignores_the_shared_model():
    shared = {"n": 20, "reward_sum": 18, "a00": 20, "b0": 18}
    blended = blend_stats({"n": 3, "reward_sum": 1}, shared, 0.0)
    assert blended["n"] == 3 and blended["reward_sum"] == 1 and blended["a00"] == 0
    assert blend_stats({}, shared, 0.0)["n"] == 0  # a new player explores every arm


def test_strategy_sets_match_between_services():
    assert policies.STRATEGIES == telemetry_store.STRATEGIES
    assert "ucb1_client" in policies.STRATEGIES and "fixed_client" not in policies.STRATEGIES


def stats(mean, n):
    """Sufficient statistics for n observations of the same reward at context [1, 0]."""
    return {"n": n, "reward_sum": mean * n, "a00": n, "a01": 0, "a11": 0, "b0": mean * n, "b1": 0}


def firsts(strategy, shared, own):
    return [rank_pathways(strategy, PATHS, shared, [1.0, 0.0], random.Random(seed),
                          client_stats=own)[0] for seed in range(40)]


def test_new_client_follows_run_ranking_then_own_evidence_takes_over():
    shared = {"cdn-1": stats(0.9, 20), "cdn-2": stats(0.5, 20), "cdn-3": stats(0.4, 20)}
    own = {"cdn-1": stats(0.2, 30), "cdn-2": stats(0.97, 30), "cdn-3": stats(0.2, 30)}
    for strategy in ("ucb1_client", "linucb_client"):
        assert set(firsts(strategy, shared, {})) == {"cdn-1"}  # cold start = run ranking
        assert set(firsts(strategy, shared, own)) == {"cdn-2"}  # own evidence wins
    # epsilon-greedy explores 20% of the time by design
    assert firsts("epsilon_greedy_client", shared, {}).count("cdn-1") >= 28
    assert firsts("epsilon_greedy_client", shared, own).count("cdn-2") >= 28


def test_each_session_ranks_from_its_own_model(services, db):
    client, _, store = services
    store.register_session("run", "a", strategy="ucb1_client")
    store.register_session("run", "b", strategy="ucb1_client")
    seed_model(db, "run:run:model", {"cdn-1": 0.9, "cdn-2": 0.5, "cdn-3": 0.4}, 20)
    seed_model(db, "run:run:sid:a:model", {"cdn-1": 0.2, "cdn-2": 0.97, "cdn-3": 0.2}, 30)
    first_a, _ = decision(client, sid="a")
    first_b, _ = decision(client, sid="b")
    assert first_a["PATHWAY-PRIORITY"][0] == "cdn-2"
    assert first_b["PATHWAY-PRIORITY"][0] == "cdn-1"
    logged = json.loads(db.get(f"run:run:last_decision"))
    assert logged["client_observations"] == {"cdn-1": 0.0, "cdn-2": 0.0, "cdn-3": 0.0}


def test_global_strategy_ignores_the_session_model(services, db):
    client, _, store = services
    store.register_session("run", "a", strategy="ucb1")
    seed_model(db, "run:run:model", {"cdn-1": 0.9, "cdn-2": 0.5, "cdn-3": 0.4}, 20)
    seed_model(db, "run:run:sid:a:model", {"cdn-1": 0.2, "cdn-2": 0.97, "cdn-3": 0.2}, 30)
    assert decision(client, sid="a")[0]["PATHWAY-PRIORITY"][0] == "cdn-1"


def test_feedback_updates_shared_and_only_that_sessions_model(services, db):
    client, _, store = services
    store.register_session("run", "a", strategy="ucb1_client")
    store.register_session("run", "b", strategy="ucb1_client")
    _, token = decision(client, sid="a")
    assert store.record_cmcd_event(report(token, pathway="cdn-2")) == "learned"
    assert store.record_cmcd_event(report(token, pathway="cdn-2")) == "already_observed"
    assert db.hget("run:run:model:cdn-2", "n") == "1"
    assert db.hget("run:run:sid:a:model:cdn-2", "n") == "1"
    assert db.hget("run:run:sid:a:model:cdn-2", "reward_sum") == db.hget("run:run:model:cdn-2", "reward_sum")
    assert not db.exists("run:run:sid:b:model:cdn-2")
    state = store.get_state("run")
    assert list(state["client_model"]) == ["a"] and state["client_model"]["a"]["cdn-2"]["n"] == "1"


def test_client_strategy_registration_and_prior_strength(services):
    _, _, store = services
    store.register_session("run", "a", strategy="ucb1_client", client_prior_strength=2)
    assert store.get_state("run")["config"]["client_prior_strength"] == 2.0
    try:
        store.register_session("run", "b", strategy="ucb1_client", client_prior_strength=3)
    except ValueError:
        pass
    else:
        raise AssertionError("different prior strength must be a different run")
    for bad in (-1, True, "5", float("nan")):
        try:
            store.register_session(f"bad{abs(hash(str(bad)))}", "c", strategy="linucb_client",
                                   client_prior_strength=bad)
        except ValueError:
            continue
        raise AssertionError(f"{bad!r} accepted")
    store.register_session("zero", "e", strategy="linucb_client", client_prior_strength=0)
    assert store.get_state("zero")["config"]["client_prior_strength"] == 0.0  # 0 disables the prior
    store.register_session("plain", "d", strategy="ucb1")
    assert "client_prior_strength" not in store.get_state("plain")["config"]
