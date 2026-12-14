"""CMCD ingestion and shared, cumulative sufficient statistics in Redis."""
import hashlib
import json
import math
import os
import re
import time
from urllib.parse import parse_qs, urlsplit

import redis

from cmcd import cmcd_value, extract_cmcd
PATHWAYS = ["cdn-1", "cdn-2", "cdn-3"]
LEARNING = ("epsilon_greedy", "ucb1", "linucb")
# Keep in sync with STRATEGIES in steering-server/src/policies.py.
STRATEGIES = {"fixed", "random", *LEARNING, *(f"{name}_client" for name in LEARNING), "neural_linear"}
DEFAULT_CLIENT_PRIOR_STRENGTH = 5.0
# How the LinUCB context of a response is chosen (see _learn_response):
#   decision - the context of the steering decision that carried the segment (default)
#   segment  - the buffer level reported by the segment's own CMCD response event
#   none     - constant context; the steering server then ignores the buffer too
#   rich     - the steering server builds a d-dimensional context from the session's
#              own measurements (buffer, recent ttlb per CDN, throughput, bitrate);
#              this store keeps those measurements in the session hash
CONTEXT_MODES = ("decision", "segment", "none", "rich")
TTLB_EWMA_ALPHA = 0.3  # weight of the newest video ttlb in session ttlb_ewma:<pathway>
# Reward of one correlated video response (see _reward):
#   ttlb     - d / (d + 5 * ttlb), delivery time relative to segment duration (default)
#   qoe      - per-segment QoE / 5 after Gama et al. (FGCS 2026), Eq. 1-2:
#              q(br) - |q(br) - q(previous br)| - estimated stall (s), clipped to [0, 5]
#   qoe_ttlb - qoe_weight * qoe + (1 - qoe_weight) * ttlb
REWARD_MODES = ("ttlb", "qoe", "qoe_ttlb")
DEFAULT_QOE_WEIGHT = 0.5
# q(s) = a1 * ln(a2 * s / s_max), Eq. 1 of Gama et al.; q(s_max) = 5. s_max is the
# highest video bitrate of the packaged MPD (720p, 2500 kbps).
QOE_A1, QOE_A2 = 0.779, 613.848
QOE_MAX_BITRATE_KBPS = float(os.getenv("QOE_MAX_BITRATE_KBPS", "2500"))
IDENTIFIER = re.compile(r"^[A-Za-z0-9_-]{1,128}$")
SESSION_TTL = int(os.getenv("SESSION_TTL_SECONDS", "3600"))
# run:<id>:learning keeps one record per model update (the dataset for offline
# analysis and for training other policies). Sized for long multi-client runs,
# unlike the 5,000-record diagnostic streams.
LEARNING_LOG_MAXLEN = int(os.getenv("LEARNING_LOG_MAXLEN", "200000"))
RUN_TTL = int(os.getenv("RUN_TTL_SECONDS", "86400"))


def number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def segment_quality(bitrate_kbps, max_bitrate_kbps=QOE_MAX_BITRATE_KBPS):
    """Perceptual quality q in [1, 5] of one segment from its encoded bitrate."""
    ratio = min(1.0, bitrate_kbps / max_bitrate_kbps)
    return min(5.0, max(1.0, QOE_A1 * math.log(QOE_A2 * ratio)))


def segment_qoe(quality, previous_quality, stall_seconds):
    """Per-segment share of Eq. 2: quality minus switch and stall, clipped to [0, 5]."""
    switch = abs(quality - previous_quality) if previous_quality is not None else 0.0
    return min(5.0, max(0.0, quality - switch - stall_seconds))


SEGMENT_NAME = re.compile(r"chunk-stream(\d+)-(\d+)\.m4s$")


def segment_from_url(url):
    """(representation, segment number) from a packaged media URL, or (None, None)."""
    match = SEGMENT_NAME.search(urlsplit(url).path)
    return (int(match[1]), int(match[2])) if match else (None, None)


def pathway_from_url(url):
    parsed = urlsplit(url)
    match = re.fullmatch(r"(cdn-[123])\.default\.svc\.cluster\.local", parsed.hostname or "")
    if match:
        return match[1]
    return None


class TelemetryStore:
    def __init__(self, connection=None):
        self.redis = connection or redis.Redis.from_url(
            os.getenv("REDIS_URL", "redis://redis:6379/0"), decode_responses=True,
            socket_connect_timeout=1, socket_timeout=1,
        )

    def ping(self):
        return bool(self.redis.ping())

    def register_session(self, run_id, sid, cid="", strategy="ucb1", seed=1,
                         client_prior_strength=None, context_mode=None,
                         reward_mode=None, qoe_weight=None):
        if not all(isinstance(v, str) and IDENTIFIER.fullmatch(v) for v in (run_id, sid)):
            raise ValueError("run_id and sid must contain 1-128 letters, digits, '_' or '-'")
        if strategy not in STRATEGIES or type(seed) is not int:
            raise ValueError("Unknown strategy or invalid seed")
        config = dict(strategy=strategy, seed=seed,
                      policy_version=1, epsilon=0.2, linucb_alpha=1.0,
                      ucb1_bonus="sqrt(2*ln(completed_observations)/arm_observations)")
        if strategy.endswith("_client"):
            strength = DEFAULT_CLIENT_PRIOR_STRENGTH if client_prior_strength is None else client_prior_strength
            if not number(strength) or strength < 0:
                raise ValueError("client_prior_strength must be a non-negative number")
            config["client_prior_strength"] = float(strength)
        if strategy == "neural_linear":
            # The network always reads the rich context (see steering-server neural_linear.py).
            if context_mode not in (None, "rich"):
                raise ValueError("neural_linear always uses context_mode rich")
            context_mode = "rich"
        if context_mode is not None:
            if strategy not in ("linucb", "linucb_client", "neural_linear"):
                raise ValueError("context_mode only applies to the linucb strategies")
            if context_mode not in CONTEXT_MODES:
                raise ValueError(f"context_mode must be one of {', '.join(CONTEXT_MODES)}")
            config["context_mode"] = context_mode
        if reward_mode is not None:
            if reward_mode not in REWARD_MODES:
                raise ValueError(f"reward_mode must be one of {', '.join(REWARD_MODES)}")
            config["reward_mode"] = reward_mode
        if qoe_weight is not None or config.get("reward_mode") == "qoe_ttlb":
            if config.get("reward_mode") != "qoe_ttlb":
                raise ValueError("qoe_weight only applies to reward_mode qoe_ttlb")
            weight = DEFAULT_QOE_WEIGHT if qoe_weight is None else qoe_weight
            if not number(weight) or not 0 <= weight <= 1:
                raise ValueError("qoe_weight must be a number in [0, 1]")
            config["qoe_weight"] = float(weight)
        session_key, config_key = f"session:{sid}", f"run:{run_id}:config"
        with self.redis.pipeline() as pipe:
            while True:
                try:
                    pipe.watch(session_key, config_key)
                    previous_run = pipe.hget(session_key, "run_id")
                    previous_config = pipe.get(config_key)
                    if previous_run and previous_run != run_id:
                        raise ValueError("Session already belongs to another run; create a new sid")
                    if previous_config and json.loads(previous_config) != config:
                        raise ValueError("Run configuration differs; use a new run_id")
                    pipe.multi()
                    pipe.hset(session_key, mapping={"run_id": run_id, "cid": str(cid), "last_seen": time.time()})
                    pipe.expire(session_key, SESSION_TTL)
                    pipe.set(config_key, json.dumps(config), ex=RUN_TTL)
                    pipe.execute()
                    return
                except redis.WatchError:
                    continue

    def _session(self, sid):
        return self.redis.hgetall(f"session:{sid}") if isinstance(sid, str) else {}

    def _audit(self, pipe, run_id, source, payload, **extra):
        key = f"run:{run_id}:observations"
        pipe.xadd(key, {"data": json.dumps(dict(source=source, received_at=time.time(), payload=payload, **extra))}, maxlen=5000)
        pipe.expire(key, RUN_TTL)

    def record_access_log(self, log):
        cmcd = extract_cmcd(log)
        sid, pathway = cmcd.get("sid"), log.get("pathway")
        session = self._session(sid)
        if not session or pathway not in PATHWAYS:
            return False
        run_id = session["run_id"]
        key = f"run:{run_id}:cdn:{pathway}"
        pipe = self.redis.pipeline()
        pipe.hincrby(key, "request_count", 1)
        pipe.hincrby(key, "bytes", int(log.get("size", 0)))
        pipe.hincrbyfloat(key, "duration_sum_seconds", float(log.get("duration", 0)))
        if int(log.get("status", 0)) >= 400:
            pipe.hincrby(key, "error_count", 1)
        cache = log.get("cache_status", "")
        if cache in {"HIT", "MISS", "EXPIRED", "STALE", "UPDATING", "BYPASS", "REVALIDATED"}:
            pipe.hincrby(key, f"cache_{cache.lower()}_count", 1)
        pipe.hset(key, "last_seen", time.time())
        pipe.expire(key, RUN_TTL)
        pipe.expire(f"session:{sid}", SESSION_TTL)
        # CMCD inside this log is client-reported, not independently measured.
        self._audit(pipe, run_id, "cdn_log", log)
        pipe.execute()
        return True

    def record_cmcd_event(self, event):
        sid = event.get("sid")
        session = self._session(sid)
        if not session:
            return "unknown_session"
        run_id = session["run_id"]
        url = event.get("url", "")
        if not isinstance(url, str):
            return "invalid_url"
        pathway = pathway_from_url(url)
        key = f"run:{run_id}:cmcd:{pathway or 'session'}"
        pipe = self.redis.pipeline()
        pipe.hincrby(key, "event_count", 1)
        pipe.hincrby(key, f"event:{event['e']}", 1)
        ttlb = cmcd_value(event, "ttlb", "v")
        for field in ("ttfb", "ttlb", "msd"):
            value = cmcd_value(event, field, "v")
            # TTFB is a component of TTLB. dash.js can expose a wall-clock
            # timestamp as TTFB for an MPD ResourceTiming entry; do not turn
            # that structurally invalid pair into a meaningless aggregate.
            invalid_ttfb = (field == "ttfb" and number(value) and
                            number(ttlb) and ttlb >= 0 and value > ttlb)
            if number(value) and value >= 0 and not invalid_ttfb:
                pipe.hincrbyfloat(key, f"{field}_sum_ms", value)
                pipe.hincrby(key, f"{field}_count", 1)
        bl = cmcd_value(event, "bl", "v")
        if number(bl) and bl >= 0:
            pipe.hset(f"session:{sid}", "buffer_ms", bl)
        self._record_features(pipe, sid, session, pathway, event, ttlb)
        pipe.expire(f"session:{sid}", SESSION_TTL)
        pipe.expire(f"run:{run_id}:config", RUN_TTL)
        pipe.expire(key, RUN_TTL)
        pipe.execute()
        result = self._learn_response(run_id, sid, pathway, url, event)
        pipe = self.redis.pipeline()
        self._audit(pipe, run_id, "client_cmcd", event, learning=result)
        pipe.execute()
        return result

    def _record_features(self, pipe, sid, session, pathway, event, ttlb):
        """Session measurements for the rich context: recent video ttlb per CDN, mtp, bitrate."""
        if event.get("e") != "rr" or event.get("ot") != "v" or not pathway:
            return
        status = cmcd_value(event, "rc", "v")
        if type(status) is int and 200 <= status < 300 and number(ttlb) and ttlb >= 0:
            previous = session.get(f"ttlb_ewma:{pathway}")
            value = (ttlb if previous is None else
                     TTLB_EWMA_ALPHA * ttlb + (1 - TTLB_EWMA_ALPHA) * float(previous))
            pipe.hset(f"session:{sid}", f"ttlb_ewma:{pathway}", value)
        for key, field in (("mtp", "mtp_kbps"), ("br", "br_kbps")):
            value = cmcd_value(event, key, "v")
            if number(value) and value > 0:
                pipe.hset(f"session:{sid}", field, value)

    def _learn_response(self, run_id, sid, pathway, url, event):
        """Credit the CDN attempted by one correlated CMCD video response."""
        if event.get("e") != "rr" or event.get("ot") != "v" or not pathway:
            return "observation_only"
        duration, status = cmcd_value(event, "ttlb", "v"), cmcd_value(event, "rc", "v")
        if type(status) is not int or not (status == 0 or 200 <= status < 300 or 400 <= status <= 599):
            return "invalid_response"
        if duration is not None and (not number(duration) or duration < 0):
            return "invalid_duration"
        config = self._config(run_id)
        reward_mode = config.get("reward_mode", "ttlb")
        qoe = None
        if 200 <= status < 300:
            media_duration = cmcd_value(event, "d", "v")
            if not number(duration) or not number(media_duration) or media_duration <= 0:
                return "invalid_duration"
            reward = media_duration / (media_duration + 5 * duration)
            if reward_mode != "ttlb":
                bitrate = cmcd_value(event, "br", "v")
                if not number(bitrate) or bitrate <= 0:
                    return "missing_bitrate"
                quality = segment_quality(bitrate)
                previous = self.redis.hget(f"session:{sid}", "last_quality")
                # Stall estimate: the part of the download that outlasted the
                # buffer the player had when it requested the segment. With an
                # empty buffer playback has not started yet: that wait is startup
                # delay, which this per-segment reward leaves out.
                buffer_ms = cmcd_value(event, "bl", "v")
                stall = max(0.0, duration - buffer_ms) / 1000 if number(buffer_ms) and buffer_ms > 0 else 0.0
                qoe = segment_qoe(quality, float(previous) if previous is not None else None, stall)
                qoe_reward = qoe / 5
                weight = config.get("qoe_weight", DEFAULT_QOE_WEIGHT)
                reward = qoe_reward if reward_mode == "qoe" else weight * qoe_reward + (1 - weight) * reward
        else:
            reward = 0.0
        decision_id = parse_qs(urlsplit(url).query).get("cs_decision", [""])[0]
        if not re.fullmatch(r"[a-f0-9]{32}", decision_id):
            return "uncorrelated"
        raw = self.redis.get(f"decision:{decision_id}")
        if not raw:
            return "expired_decision"
        decision = json.loads(raw)
        if decision["sid"] != sid or decision["run_id"] != run_id:
            return "session_mismatch"
        sequence = event.get("sn")
        observation_id = (str(sequence) if type(sequence) is int and sequence >= 0 else
                          hashlib.sha256(f"{url}|{event.get('ts')}".encode()).hexdigest())
        seen_key = f"run:{run_id}:response:{sid}:{observation_id}"
        model_key = f"run:{run_id}:model:{pathway}"
        # Per-session model: used by the "<strategy>_client" policies and kept
        # for every strategy so per-client behavior can be analyzed afterwards.
        client_key = f"run:{run_id}:sid:{sid}:model:{pathway}"
        context = [float(value) for value in decision["context"]]
        if config.get("context_mode", "decision") == "segment":
            # One steering decision covers several segments, so the decision's
            # buffer level can be stale. Use the buffer reported with this response.
            bl = cmcd_value(event, "bl", "v")
            if number(bl) and bl >= 0:
                context[1] = bl / (bl + 10000.0)
        x0, x1 = context[0], context[1]
        update = dict(reward_sum=reward, a00=x0*x0, a01=x0*x1,
                      a11=x1*x1, b0=reward*x0, b1=reward*x1)
        if len(context) > 2:
            # d-dimensional LinUCB statistics: A{i}_{j} (upper triangle) and B{i}.
            for i, xi in enumerate(context):
                update[f"B{i}"] = reward * xi
                for j in range(i, len(context)):
                    update[f"A{i}_{j}"] = xi * context[j]
        ttfb = cmcd_value(event, "ttfb", "v")
        if not (number(ttfb) and number(duration) and 0 <= ttfb <= duration):
            ttfb = None  # dash.js can report a wall-clock time here instead of a duration
        representation, segment = segment_from_url(url)
        observation = dict(
            received_at=time.time(), ts=event.get("ts"), sid=sid, sn=sequence,
            segment=segment, representation=representation,
            pathway=pathway, decision_id=decision_id,
            decision_sequence=decision.get("sequence"),
            preferred_pathway=decision.get("preferred_pathway"),
            priority=decision.get("priority"),
            decision_context=decision.get("context"), context=context,
            context_features=decision.get("context_features"),
            rc=status, ttfb=ttfb, ttlb=duration,
            d=cmcd_value(event, "d", "v"), bl=cmcd_value(event, "bl", "v"),
            br=cmcd_value(event, "br", "v"), mtp=cmcd_value(event, "mtp", "v"),
            bs=cmcd_value(event, "bs", "v") is True,  # CMCD sends bs only on starvation
            reward=reward, reward_mode=reward_mode,
        )
        if qoe is not None:
            observation.update(qoe=qoe, stall_s=stall)
        with self.redis.pipeline() as pipe:
            while True:
                try:
                    pipe.watch(seen_key)
                    if pipe.exists(seen_key):
                        return "already_observed"
                    pipe.multi()
                    pipe.set(seen_key, decision_id, ex=RUN_TTL)
                    for key in (model_key, client_key):
                        pipe.hincrby(key, "n", 1)
                        for field, value in update.items():
                            pipe.hincrbyfloat(key, field, value)
                        pipe.expire(key, RUN_TTL)
                    pipe.set(f"run:{run_id}:last_feedback", time.time(), ex=RUN_TTL)
                    if qoe is not None:
                        pipe.hset(f"session:{sid}", "last_quality", quality)
                    learning_key = f"run:{run_id}:learning"
                    pipe.xadd(learning_key, {"data": json.dumps(observation)},
                              maxlen=LEARNING_LOG_MAXLEN, approximate=False)
                    pipe.expire(learning_key, RUN_TTL)
                    self._audit(pipe, run_id, "learning_update", event, decision=decision,
                                pathway=pathway, reward=reward, reward_mode=reward_mode,
                                **({"qoe": qoe, "stall_s": stall} if qoe is not None else {}))
                    pipe.execute()
                    return "learned"
                except redis.WatchError:
                    continue

    def get_learning_log(self, run_id, after="-", count=1000):
        """One page of model updates, oldest first; `next` is the cursor for the next page."""
        start = "-" if after in ("", "-") else f"({after}"
        entries = self.redis.xrange(f"run:{run_id}:learning", min=start, max="+", count=count)
        records = [dict(json.loads(fields["data"]), id=entry_id) for entry_id, fields in entries]
        return dict(records=records, next=entries[-1][0] if len(entries) == count else None)

    def _config(self, run_id):
        raw = self.redis.get(f"run:{run_id}:config")
        return json.loads(raw) if raw else {}

    def get_state(self, run_id):
        pipe = self.redis.pipeline()
        pipe.get(f"run:{run_id}:config")
        pipe.get(f"run:{run_id}:last_decision")
        pipe.get(f"run:{run_id}:last_feedback")
        for kind in ("cdn", "cmcd", "model"):
            for pathway in PATHWAYS:
                pipe.hgetall(f"run:{run_id}:{kind}:{pathway}")
        pipe.hgetall(f"run:{run_id}:cmcd:session")
        config, decision, last_feedback, *values = pipe.execute()
        clients = {}
        for key in self.redis.scan_iter(match=f"run:{run_id}:sid:*:model:*"):
            sid, pathway = key[len(f"run:{run_id}:sid:"):].split(":model:")
            clients.setdefault(sid, {})[pathway] = self.redis.hgetall(key)
        return dict(
            run_id=run_id, config=json.loads(config) if config else None,
            last_decision=json.loads(decision) if decision else None,
            last_feedback=float(last_feedback) if last_feedback else None,
            cdn=dict(zip(PATHWAYS, values[:3])),
            cmcd=dict(zip(PATHWAYS + ["session"], values[3:6] + [values[9]])),
            model=dict(zip(PATHWAYS, values[6:9])),
            client_model=clients,
        )
