"""Policies over per-pathway sufficient statistics.

UCB1: Auer et al. (2002), exploration sqrt(2 log(t) / n).
LinUCB: Li et al. (WWW 2010), disjoint ridge models, alpha=1.
Context: intercept and pre-decision session buffer.

Per-client ("<strategy>_client"): the same policies run on the client's own
statistics blended with the shared run model. The shared model counts for at
most `prior_strength` pseudo-observations per pathway, so a new client starts
from the run-wide ranking and moves to its own evidence as it accumulates.
"""
import math

CLIENT_SUFFIX = "_client"
DEFAULT_PRIOR_STRENGTH = 5.0
_STAT_FIELDS = ("n", "reward_sum", "a00", "a01", "a11", "b0", "b1")

def _rank_fixed(pathways, stats, context, rng):
    return list(pathways)


def _shuffled_pathways(pathways, rng):
    """Randomize equal-score ties without modifying the caller's pathways."""
    order = list(pathways)
    rng.shuffle(order)
    return order


def _rank_random(pathways, stats, context, rng):
    return _shuffled_pathways(pathways, rng)


def _mean_reward(stats):
    count = float(stats.get("n", 0))
    return float(stats.get("reward_sum", 0)) / count if count else float("inf")


def _rank_epsilon_greedy(pathways, stats, context, rng):
    order = _shuffled_pathways(pathways, rng)
    if rng.random() < 0.2:
        return order
    return sorted(order, key=lambda p: _mean_reward(stats.get(p, {})), reverse=True)


def _rank_ucb1(pathways, stats, context, rng):
    order = _shuffled_pathways(pathways, rng)
    counts = {p: float(stats.get(p, {}).get("n", 0)) for p in order}
    total = max(1, sum(counts.values()))

    def score(pathway):
        n = counts[pathway]
        if not n:
            return float("inf")
        return _mean_reward(stats.get(pathway, {})) + math.sqrt(2 * math.log(total) / n)

    return sorted(order, key=score, reverse=True)


def _linucb_score(stats, context):
    """Disjoint LinUCB: x^T A^-1 b + sqrt(x^T A^-1 x), alpha=1."""
    # A = I + sum(x x^T), b = sum(reward x), one model per pathway.
    a = 1 + float(stats.get("a00", 0))
    off = float(stats.get("a01", 0))
    d = 1 + float(stats.get("a11", 0))
    b0, b1 = float(stats.get("b0", 0)), float(stats.get("b1", 0))
    determinant = a * d - off * off
    x0, x1 = context
    v0 = (d * x0 - off * x1) / determinant
    v1 = (a * x1 - off * x0) / determinant
    return v0 * b0 + v1 * b1 + math.sqrt(max(0, x0 * v0 + x1 * v1))


def _rank_linucb(pathways, stats, context, rng):
    order = _shuffled_pathways(pathways, rng)
    return sorted(order, key=lambda p: _linucb_score(stats.get(p, {}), context), reverse=True)


_POLICIES = {
    "fixed": _rank_fixed,
    "random": _rank_random,
    "epsilon_greedy": _rank_epsilon_greedy,
    "ucb1": _rank_ucb1,
    "linucb": _rank_linucb,
}
LEARNING = ("epsilon_greedy", "ucb1", "linucb")
# Keep in sync with STRATEGIES in telemetry-service/src/store.py.
STRATEGIES = set(_POLICIES) | {name + CLIENT_SUFFIX for name in LEARNING}


def is_client_scoped(strategy):
    return strategy.endswith(CLIENT_SUFFIX)


def blend_stats(own, shared, prior_strength):
    """Client statistics plus the shared model, capped at prior_strength observations."""
    shared_n = float(shared.get("n", 0))
    weight = min(1.0, prior_strength / shared_n) if shared_n > 0 else 0.0
    return {f: float(own.get(f, 0)) + weight * float(shared.get(f, 0)) for f in _STAT_FIELDS}


def rank_pathways(strategy, pathways, stats, context, rng,
                  client_stats=None, prior_strength=DEFAULT_PRIOR_STRENGTH):
    """Rank pathways using the run's strategy and explicit random generator.

    `stats` is the shared run model per pathway. For "<strategy>_client" the
    ranking uses `client_stats` (this session's own model) blended with it.
    """
    if strategy not in STRATEGIES:
        raise ValueError("Unknown strategy")
    if is_client_scoped(strategy):
        client_stats = client_stats or {}
        stats = {p: blend_stats(client_stats.get(p, {}), stats.get(p, {}), prior_strength)
                 for p in pathways}
        strategy = strategy[: -len(CLIENT_SUFFIX)]
    return _POLICIES[strategy](pathways, stats, context, rng)
