"""DASH Content Steering endpoint; all learning state lives in Redis."""
import hashlib
import json
import os
import random
import time
import uuid

import redis
from flask import Flask, jsonify, request

import neural_linear
from dash_parser import DashParser
from policies import DEFAULT_PRIOR_STRENGTH, RICH_FEATURES, is_client_scoped, rank_pathways, rich_context

PATHWAYS = ["cdn-1", "cdn-2", "cdn-3"]


def hash_seed(seed, count):
    """Reproducible network initialisation per (run seed, training size)."""
    return int(hashlib.sha256(f"{seed}:neural:{count}".encode()).hexdigest()[:8], 16)


def create_app(connection=None):
    app = Flask(__name__)
    db = connection or redis.Redis.from_url(
        os.getenv("REDIS_URL", "redis://redis:6379/0"), decode_responses=True,
        socket_connect_timeout=1, socket_timeout=1,
    )
    ttl = int(os.getenv("STEERING_TTL_SECONDS", "5"))
    retention = int(os.getenv("RUN_TTL_SECONDS", "86400"))
    session_ttl = int(os.getenv("SESSION_TTL_SECONDS", "3600"))

    @app.after_request
    def allow_client_origin(response):
        response.headers["Access-Control-Allow-Origin"] = "http://localhost:8080"
        response.headers["Access-Control-Allow-Methods"] = "GET, OPTIONS"
        response.headers["Access-Control-Allow-Headers"] = "CMCD, CMCD-Request, CMCD-Object, CMCD-Status, CMCD-Session"
        return response

    def neural_model(run_id, seed):
        """The run's Neural-Linear model, retrained from the learning log when due.

        One worker retrains under a short Redis lock; the others keep using the
        stored model meanwhile. Returns None until MIN_OBSERVATIONS exist.
        """
        key, log_key = f"run:{run_id}:neural", f"run:{run_id}:learning"
        raw = db.get(key)
        model = json.loads(raw) if raw else None
        count = db.xlen(log_key)
        due = count >= neural_linear.MIN_OBSERVATIONS and (
            model is None or count - model["trained_on"] >= neural_linear.RETRAIN_EVERY)
        if due and db.set(f"{key}:lock", "1", nx=True, ex=30):
            try:
                contexts, arms, rewards = [], [], []
                for _, fields in db.xrange(log_key):
                    record = json.loads(fields["data"])
                    if (record.get("pathway") in PATHWAYS and isinstance(record.get("context"), list)
                            and len(record["context"]) == len(RICH_FEATURES)):
                        contexts.append(record["context"])
                        arms.append(PATHWAYS.index(record["pathway"]))
                        rewards.append(float(record["reward"]))
                if len(arms) >= neural_linear.MIN_OBSERVATIONS:
                    started = time.time()
                    model = neural_linear.train(contexts, arms, rewards, seed=hash_seed(seed, len(arms)))
                    model["trained_at"], model["train_seconds"] = time.time(), time.time() - started
                    db.set(key, json.dumps(model), ex=retention)
            finally:
                db.delete(f"{key}:lock")
        return model

    @app.get("/healthz")
    def health():
        try:
            db.ping()
            return jsonify(status="ok")
        except redis.RedisError:
            return jsonify(status="unavailable"), 503

    @app.get("/manifest.json")
    def steering():
        run_id, sid = request.args.get("run_id", ""), request.args.get("sid", "")
        priority, decision_id = PATHWAYS, None
        try:
            # Registration is optional for playback, required for shared learning.
            session = db.hgetall(f"session:{sid}") if sid else {}
            raw_config = db.get(f"run:{run_id}:config") if run_id else None
            if raw_config and session.get("run_id") == run_id:
                config = json.loads(raw_config)
                sequence = db.incr(f"run:{run_id}:sequence")
                db.expire(f"run:{run_id}:sequence", retention)
                scoped = is_client_scoped(config["strategy"])
                pipe = db.pipeline()
                for pathway in PATHWAYS:
                    pipe.hgetall(f"run:{run_id}:model:{pathway}")
                if scoped:
                    for pathway in PATHWAYS:
                        pipe.hgetall(f"run:{run_id}:sid:{sid}:model:{pathway}")
                models = pipe.execute()
                n = len(PATHWAYS)
                stats = dict(zip(PATHWAYS, models[:n]))
                client_stats = dict(zip(PATHWAYS, models[n:])) if scoped else None
                buffer_ms = max(0.0, float(session.get("buffer_ms", 0)))
                if config.get("context_mode") == "none":
                    context = [1.0, 0.0]  # ablation: no buffer information
                elif config.get("context_mode") == "rich":
                    context = rich_context(session, buffer_ms)
                else:
                    context = [1.0, buffer_ms / (buffer_ms + 10000.0)]
                seed = hashlib.sha256(f"{config['seed']}:{sequence}".encode()).hexdigest()
                model = (neural_model(run_id, config["seed"])
                         if config["strategy"] == "neural_linear" else None)
                if model:
                    priority = neural_linear.rank(model, PATHWAYS, context, random.Random(seed))
                else:
                    priority = rank_pathways(
                        config["strategy"], PATHWAYS, stats,
                        context, random.Random(seed), client_stats=client_stats,
                        prior_strength=float(config.get("client_prior_strength", DEFAULT_PRIOR_STRENGTH)),
                    )
                decision_id = uuid.uuid4().hex
                decision = dict(
                    version=2, id=decision_id, run_id=run_id, sid=sid, sequence=sequence,
                    strategy=config["strategy"], context=context,
                    priority=priority, preferred_pathway=priority[0],
                    created_at=time.time(),
                )
                if config.get("context_mode") == "rich":
                    decision["context_features"] = list(RICH_FEATURES)
                if config["strategy"] == "neural_linear":
                    # None while the linear fallback decides.
                    decision["neural_trained_on"] = model["trained_on"] if model else None
                if scoped:
                    decision["client_observations"] = {
                        p: float(client_stats[p].get("n", 0)) for p in PATHWAYS}
                pipe = db.pipeline()
                pipe.set(f"decision:{decision_id}", json.dumps(decision), ex=session_ttl)
                pipe.set(f"run:{run_id}:last_decision", json.dumps(decision), ex=retention)
                pipe.xadd(f"run:{run_id}:decisions", {"data": json.dumps(decision)}, maxlen=5000)
                pipe.expire(f"run:{run_id}:decisions", retention)
                pipe.expire(f"run:{run_id}:config", retention)
                pipe.execute()
        except redis.RedisError:
            app.logger.warning("Redis unavailable; using fixed playback fallback")
            priority, decision_id = PATHWAYS, None
        params = {k: v for k, v in (("run_id", run_id), ("sid", sid), ("decision_id", decision_id)) if v}
        response = jsonify(DashParser().build(priority, params, ttl))
        response.headers["Cache-Control"] = "no-store"
        return response

    return app


app = create_app()
