"""Neural-Linear contextual bandit (Riquelme, Tucker and Snoek, ICLR 2018).

A small neural network learns a representation phi(x) of the rich context by
predicting the reward of the CDN that served each segment. Exploration is done
by a disjoint LinUCB on top of that representation: for each CDN, a ridge
regression of reward on [phi(x), 1] gives the score

    phi^T theta_a + alpha * sqrt(phi^T A_a^-1 phi).

The network is retrained from the run's whole learning log every
RETRAIN_EVERY new observations; the LinUCB statistics are then recomputed on the
new representation (the representation changes, so old statistics are stale).
Everything here is pure computation: the steering server stores the model in
Redis and decides when to retrain.
"""
import numpy as np

PATHWAYS = ("cdn-1", "cdn-2", "cdn-3")
HIDDEN = 16  # first hidden layer
FEATURES = 8  # last hidden layer = representation phi
MIN_OBSERVATIONS = 30  # below this the steering server falls back to linear LinUCB
RETRAIN_EVERY = 24  # about one segment per player per steering TTL with 6 players
EPOCHS = 300
LEARNING_RATE = 0.01
WEIGHT_DECAY = 1e-4
RIDGE = 1.0  # prior precision of the last-layer regression (A = RIDGE * I + ...)
ALPHA = 1.0  # exploration weight, as in the linear LinUCB


def _forward(params, x):
    h1 = np.tanh(x @ params["w1"] + params["b1"])
    phi = np.tanh(h1 @ params["w2"] + params["b2"])
    return h1, phi, phi @ params["w3"] + params["b3"]


def representation(params, x):
    """[phi(x), 1] for a batch of contexts (bias term for the last-layer regression)."""
    _, phi, _ = _forward(params, np.atleast_2d(np.asarray(x, dtype=float)))
    return np.hstack([phi, np.ones((phi.shape[0], 1))])


def train(contexts, arms, rewards, seed=0):
    """Fit the network on (context, served CDN index, reward) and the per-CDN regressions.

    The network has one output per CDN; only the output of the CDN that served
    the segment receives a gradient (masked mean squared error), trained full
    batch with Adam. Returns a JSON-serialisable model.
    """
    x = np.asarray(contexts, dtype=float)
    a = np.asarray(arms, dtype=int)
    r = np.asarray(rewards, dtype=float)
    rng = np.random.default_rng(seed)
    d, k = x.shape[1], len(PATHWAYS)
    params = {
        "w1": rng.normal(0, 1 / np.sqrt(d), (d, HIDDEN)), "b1": np.zeros(HIDDEN),
        "w2": rng.normal(0, 1 / np.sqrt(HIDDEN), (HIDDEN, FEATURES)), "b2": np.zeros(FEATURES),
        "w3": rng.normal(0, 1 / np.sqrt(FEATURES), (FEATURES, k)), "b3": np.full(k, r.mean()),
    }
    mask = np.zeros((len(a), k))
    mask[np.arange(len(a)), a] = 1.0
    target = mask * r[:, None]
    moments = {name: (np.zeros_like(p), np.zeros_like(p)) for name, p in params.items()}
    for step in range(1, EPOCHS + 1):
        h1, phi, out = _forward(params, x)
        error = (out * mask - target) * 2 / len(a)
        grads = {"w3": phi.T @ error, "b3": error.sum(0)}
        d_phi = (error @ params["w3"].T) * (1 - phi ** 2)
        grads.update(w2=h1.T @ d_phi, b2=d_phi.sum(0))
        d_h1 = (d_phi @ params["w2"].T) * (1 - h1 ** 2)
        grads.update(w1=x.T @ d_h1, b1=d_h1.sum(0))
        for name, grad in grads.items():
            if name.startswith("w"):
                grad = grad + WEIGHT_DECAY * params[name]
            m, v = moments[name]
            m = 0.9 * m + 0.1 * grad
            v = 0.999 * v + 0.001 * grad ** 2
            moments[name] = (m, v)
            m_hat, v_hat = m / (1 - 0.9 ** step), v / (1 - 0.999 ** step)
            params[name] = params[name] - LEARNING_RATE * m_hat / (np.sqrt(v_hat) + 1e-8)
    features = representation(params, x)
    _, _, out = _forward(params, x)
    arms_stats = {}
    for index, pathway in enumerate(PATHWAYS):
        rows = features[a == index]
        matrix = RIDGE * np.eye(features.shape[1]) + rows.T @ rows
        vector = rows.T @ r[a == index]
        arms_stats[pathway] = {"A": matrix.tolist(), "b": vector.tolist(), "n": int(len(rows))}
    return {
        "params": {name: value.tolist() for name, value in params.items()},
        "arms": arms_stats,
        "trained_on": int(len(a)),
        "train_mse": float(((out[np.arange(len(a)), a] - r) ** 2).mean()),
    }


def scores(model, context):
    """UCB score of every CDN for one context."""
    params = {name: np.asarray(value) for name, value in model["params"].items()}
    phi = representation(params, context)[0]
    result = {}
    for pathway, stats in model["arms"].items():
        matrix, vector = np.asarray(stats["A"]), np.asarray(stats["b"])
        inverse_phi = np.linalg.solve(matrix, phi)
        theta_phi = float(inverse_phi @ vector)  # phi^T A^-1 b (A symmetric)
        result[pathway] = theta_phi + ALPHA * float(np.sqrt(max(0.0, phi @ inverse_phi)))
    return result


def rank(model, pathways, context, rng):
    """Pathways by decreasing score; ties broken by the run's random generator."""
    order = list(pathways)
    rng.shuffle(order)
    values = scores(model, context)
    return sorted(order, key=lambda p: values[p], reverse=True)
