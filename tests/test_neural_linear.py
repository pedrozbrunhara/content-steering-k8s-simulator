import json
import random

import numpy as np
import pytest

import neural_linear as nl
from policies import RICH_FEATURES
from test_client_scope import decision, report


def synthetic(count, seed=0):
    """Rich contexts where each CDN is good exactly when its own ttlb feature is low."""
    rng = np.random.default_rng(seed)
    x = rng.random((count, len(RICH_FEATURES)))
    x[:, 0] = 1.0
    arms = rng.integers(0, 3, count)
    rewards = 0.95 - 0.8 * x[np.arange(count), 2 + arms] + rng.normal(0, 0.02, count)
    return x, arms, rewards


def test_network_learns_which_cdn_is_best_for_each_context():
    x, arms, rewards = synthetic(300)
    model = nl.train(x, arms, rewards, seed=1)
    assert model["train_mse"] < 0.1 * rewards.var()
    test, _, _ = synthetic(200, seed=7)
    hits = sum(max(nl.scores(model, c).items(), key=lambda kv: kv[1])[0] == nl.PATHWAYS[int(np.argmin(c[2:5]))]
               for c in test)
    assert hits / len(test) > 0.85


def test_training_is_reproducible_and_json_serialisable():
    x, arms, rewards = synthetic(60)
    first, second = nl.train(x, arms, rewards, seed=3), nl.train(x, arms, rewards, seed=3)
    assert json.dumps(first) == json.dumps(second)
    assert first["trained_on"] == 60 and sum(a["n"] for a in first["arms"].values()) == 60


def test_unexplored_cdn_gets_an_exploration_bonus():
    x, _, rewards = synthetic(100)
    model = nl.train(x, np.zeros(100, dtype=int), rewards, seed=0)  # only cdn-1 ever served
    values = nl.scores(model, x[0])
    uncertainty = {p: values[p] - float(nl.representation(
        {k: np.asarray(v) for k, v in model["params"].items()}, x[0])[0]
        @ np.linalg.solve(np.asarray(model["arms"][p]["A"]), np.asarray(model["arms"][p]["b"])))
        for p in nl.PATHWAYS}
    assert uncertainty["cdn-2"] > uncertainty["cdn-1"] and uncertainty["cdn-3"] > uncertainty["cdn-1"]


def test_registration_forces_the_rich_context(services):
    _, _, store = services
    store.register_session("r", "a", strategy="neural_linear")
    assert store.get_state("r")["config"]["context_mode"] == "rich"
    with pytest.raises(ValueError):
        store.register_session("r2", "b", strategy="neural_linear", context_mode="none")


def test_falls_back_to_linucb_then_trains_from_the_learning_log(services, db, monkeypatch):
    client, _, store = services
    monkeypatch.setattr(nl, "MIN_OBSERVATIONS", 6)
    monkeypatch.setattr(nl, "RETRAIN_EVERY", 4)
    store.register_session("run", "a", strategy="neural_linear")
    _, token = decision(client)
    first = json.loads(db.get("run:run:last_decision"))
    assert first["neural_trained_on"] is None and len(first["context"]) == len(RICH_FEATURES)
    for sequence in range(6):
        pathway = ("cdn-1", "cdn-2", "cdn-3")[sequence % 3]
        event = dict(report(token, pathway=pathway, duration=100 + 200 * (sequence % 3), sequence=sequence),
                     bl=4000, br=2500, mtp=20000)
        assert store.record_cmcd_event(event) == "learned"
    decision(client)
    trained = json.loads(db.get("run:run:last_decision"))
    assert trained["neural_trained_on"] == 6
    model = json.loads(db.get("run:run:neural"))
    assert model["trained_on"] == 6 and not db.exists("run:run:neural:lock")
    decision(client)  # no new data: the stored model is reused, not retrained
    assert json.loads(db.get("run:run:neural"))["trained_at"] == model["trained_at"]
