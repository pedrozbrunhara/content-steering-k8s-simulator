"""Policies over per-pathway sufficient statistics.

UCB1: Auer et al. (2002), exploration sqrt(2 log(t) / n).
LinUCB: Li et al. (WWW 2010), disjoint ridge models, alpha=1.
Context: intercept and pre-decision session buffer, or with context_mode "rich"
the d-dimensional vector of RICH_FEATURES (see rich_context).

Per-client ("<strategy>_client"): the same policies run on the client's own
statistics blended with the shared run model. The shared model counts for at
most `prior_strength` pseudo-observations per pathway, so a new client starts
from the run-wide ranking and moves to its own evidence as it accumulates.
"""
import math

CLIENT_SUFFIX = "_client"
DEFAULT_PRIOR_STRENGTH = 5.0
_STAT_FIELDS = ("n", "reward_sum", "a00", "a01", "a11", "b0", "b1")
PATHWAYS = ("cdn-1", "cdn-2", "cdn-3")
# Context of context_mode "rich", every feature in [0, 1] and measured by the
# player itself (no evaluator labels). A feature the session has not measured
# yet is 0.5, the middle of its range.
RICH_FEATURES = ("bias", "buffer", *(f"ttlb_{p}" for p in PATHWAYS), "throughput", "bitrate")
TTLB_SCALE_MS = 500.0  # ttlb/(ttlb+500): 0.5 at 500 ms
THROUGHPUT_SCALE_KBPS = 100000.0  # mtp/(mtp+100000)
MAX_BITRATE_KBPS = 2500.0  # highest video bitrate of the packaged MPD


def _saturate(raw, scale):
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return 0.5
    return value / (value + scale) if value >= 0 and value == value else 0.5


def rich_context(session, buffer_ms):
    """Decision-time context from the session's own measurements (telemetry writes them)."""
    try:
        bitrate = min(1.0, max(0.0, float(session["br_kbps"]) / MAX_BITRATE_KBPS))
    except (KeyError, TypeError, ValueError):
        bitrate = 0.5
    return [
        1.0,
        buffer_ms / (buffer_ms + 10000.0),
        *(_saturate(session.get(f"ttlb_ewma:{p}"), TTLB_SCALE_MS) for p in PATHWAYS),
        _saturate(session.get("mtp_kbps"), THROUGHPUT_SCALE_KBPS),
        bitrate,
    ]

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


def _solve(matrix, vector):
    """Solve matrix @ result = vector (small, symmetric positive definite) by elimination."""
    size = len(vector)
    rows = [list(map(float, row)) + [float(value)] for row, value in zip(matrix, vector)]
    for col in range(size):
        pivot = max(range(col, size), key=lambda r: abs(rows[r][col]))
        rows[col], rows[pivot] = rows[pivot], rows[col]
        for r in range(size):
            if r != col and rows[r][col]:
                factor = rows[r][col] / rows[col][col]
                rows[r] = [a - factor * b for a, b in zip(rows[r], rows[col])]
    return [rows[i][size] / rows[i][i] for i in range(size)]


def _linucb_score_d(stats, context):
    """Disjoint LinUCB for any dimension, statistics in fields A{i}_{j} (i <= j) and B{i}."""
    size = len(context)
    matrix = [[(1.0 if i == j else 0.0) + float(stats.get(f"A{min(i, j)}_{max(i, j)}", 0))
               for j in range(size)] for i in range(size)]
    b = [float(stats.get(f"B{i}", 0)) for i in range(size)]
    v = _solve(matrix, context)  # A^-1 x; A is symmetric, so x^T A^-1 b = v . b
    return sum(vi * bi for vi, bi in zip(v, b)) + math.sqrt(max(0, sum(x * vi for x, vi in zip(context, v))))


def _linucb_score(stats, context):
    """Disjoint LinUCB: x^T A^-1 b + sqrt(x^T A^-1 x), alpha=1."""
    if len(context) != 2:
        return _linucb_score_d(stats, context)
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
    # The steering server ranks neural_linear with its trained network
    # (neural_linear.py); until there is enough data it falls back to the
    # linear LinUCB on the same rich context.
    "neural_linear": _rank_linucb,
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
    fields = set(_STAT_FIELDS) | set(own) | set(shared)  # includes A{i}_{j}/B{i} of rich contexts
    return {f: float(own.get(f, 0)) + weight * float(shared.get(f, 0)) for f in fields}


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
