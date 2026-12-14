#!/usr/bin/env python3
"""Per-client regret against the NetChaos ground truth.

Reads the artifacts written by multi_client.py for runs that used a manifest
from scripts/netchaos_profiles.py, and scores every player against the best CDN
for that player.

Regret is measured in milliseconds of one-way NetChaos delay: every learned
video segment adds (delay of the CDN that served it) - (delay of that player's
best CDN). Two reference points make it readable:

  * 0 %   = oracle, always the best CDN for that player;
  * 100 % = uniform random choice among the three CDNs.

Data sources (all written by multi_client.py):
  summary.json    sessions (client <-> sid) and the fault manifest used
  samples.jsonl   state.client_model every --interval seconds: per-session,
                  per-CDN counts of learned observations (needs the per-client
                  version of the telemetry service)
  events.jsonl    every steering response; its first priority is the bandit's
                  action, so it is scored too ("decisions")
  <manifest>.truth.json   delays and best CDN per player

"Downloads" are observations credited to the CDN that really served the
segment. "Decisions" are the CSS first priority. They differ when the player
does not follow the priority.

    python3 scripts/regret_report.py results/with-delay/<timestamp>
    python3 scripts/regret_report.py results/a results/b results/c   # compare
"""

import argparse
import csv
import json
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

ROOT = Path(__file__).resolve().parents[1]
CDNS = ("cdn-1", "cdn-2", "cdn-3")
COLORS = {"cdn-1": "#0072B2", "cdn-2": "#D55E00", "cdn-3": "#009E73"}
MIN_OBSERVATIONS = 5


# --------------------------------------------------------------------- input


def read_jsonl(path):
    if not path.is_file():
        return []
    rows = []
    for number, line in enumerate(path.read_text().splitlines(), 1):
        if line.strip():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as error:
                raise SystemExit(
                    f"{path}:{number}: invalid JSON; run this after the writer finishes"
                ) from error
    return sorted(rows, key=lambda row: row.get("elapsed", 0))


def find_runs(inputs):
    runs = []
    for path in inputs:
        if (path / "summary.json").is_file():
            runs.append(path)
        else:
            runs.extend(sorted(item.parent for item in path.rglob("summary.json")))
    return list(dict.fromkeys(runs))


def number(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def load_truth(summary, override):
    if override:
        candidates = [override]
    else:
        manifest = (summary.get("configuration") or {}).get("fault_manifest")
        if not manifest:
            raise SystemExit(
                "This run has no fault manifest, so there is no ground truth. "
                "Pass --truth <file>.truth.json if you know the profile."
            )
        path = Path(manifest).with_suffix(".truth.json")
        candidates = [path, ROOT / path]
    path = next((item for item in candidates if item.is_file()), None)
    if path is None:
        raise SystemExit(
            f"Ground truth not found ({candidates[0]}). Generate it with "
            "scripts/netchaos_profiles.py or pass --truth."
        )
    data = json.loads(path.read_text())
    delays = {
        int(client): [float(row[cdn]) for cdn in CDNS]
        for client, row in data["delays_ms"].items()
    }
    return path, delays


# ------------------------------------------------------------------ analysis


@dataclass
class ClientResult:
    client: int
    sid: str
    role: str
    gaps: np.ndarray  # extra one-way delay of each CDN over this player's best
    counts: np.ndarray  # (samples, 3) cumulative learned observations per CDN
    reward_sum: np.ndarray  # (3,) final reward sums per CDN
    dec_n: np.ndarray  # (samples,) cumulative CSS decisions
    dec_best: np.ndarray  # (samples,) cumulative decisions with a best CDN first

    @property
    def best_mask(self):
        return self.gaps == 0

    @property
    def regret(self):  # (samples,) cumulative regret in ms
        return self.counts @ self.gaps

    @property
    def observations(self):  # (samples,)
        return self.counts.sum(axis=1)

    @property
    def random_per_observation(self):
        return float(self.gaps.mean())


@dataclass
class Run:
    path: Path
    run_id: str
    strategy: str
    truth_path: Path
    times: np.ndarray
    clients: list
    prior: float = None  # shared-prior strength of *_client strategies
    context_mode: str = None  # LinUCB context ablation (decision / segment / none)
    reward_mode: str = None  # segment reward when not the default ttlb (qoe / qoe_ttlb)

    @property
    def label(self):
        text = self.strategy if self.prior is None else f"{self.strategy} (prior {self.prior:g})"
        text = text if self.context_mode is None else f"{text} [context {self.context_mode}]"
        return text if self.reward_mode is None else f"{text} {{reward {self.reward_mode}}}"


def analyze(run_dir, summary, truth_path, delays, after):
    sessions = summary["sessions"]
    missing = sorted(s["client"] for s in sessions if s["client"] not in delays)
    if missing:
        raise SystemExit(
            f"{run_dir.name}: the ground truth has no profile for client(s) {missing} "
            f"(it has {sorted(delays)}). Regenerate it with --clients {len(sessions)}."
        )

    points = [
        (sample["elapsed"], sample["state"]["client_model"])
        for sample in read_jsonl(run_dir / "samples.jsonl")
        if (sample.get("state") or {}).get("client_model") is not None
    ]
    if not points:
        final = ((summary.get("final") or {}).get("state") or {}).get("client_model")
        if final is None:
            raise SystemExit(
                f"{run_dir.name}: no per-session model (client_model) in samples.jsonl or "
                "summary.json. Run with the per-client telemetry service."
            )
        points = [(summary.get("observation_end") or 0.0, final)]

    times = np.array([t for t, _ in points], dtype=float)
    first = int(np.searchsorted(times, after)) if after > 0 else 0
    if first >= len(points):
        raise SystemExit(f"{run_dir.name}: --after {after} is past the last sample")
    points, times = points[first:], times[first:]
    t0 = times[0] if after > 0 else -1.0

    steering = defaultdict(list)
    for event in read_jsonl(run_dir / "events.jsonl"):
        response = event.get("response")
        if event.get("kind") == "steering" and event.get("status") == 200:
            priority = response.get("PATHWAY-PRIORITY") if isinstance(response, dict) else None
            if priority and priority[0] in CDNS:
                steering[event["client"]].append((event["elapsed"], priority[0]))

    def snapshot(model, sid, field):
        return np.array([number(model.get(sid, {}).get(cdn, {}).get(field)) for cdn in CDNS])

    clients = []
    for session in sorted(sessions, key=lambda s: s["client"]):
        client, sid = session["client"], session["sid"]
        gaps = np.array(delays[client]) - min(delays[client])
        counts = np.array([snapshot(model, sid, "n") for _, model in points])
        rewards = np.array([snapshot(model, sid, "reward_sum") for _, model in points])
        if after > 0:
            counts, rewards = counts - counts[0], rewards - rewards[0]

        decided = steering.get(client, [])
        when = np.array([t for t, _ in decided], dtype=float)
        hit = np.array([gaps[CDNS.index(cdn)] == 0 for _, cdn in decided], dtype=float)
        cumulative = np.concatenate([[0.0], np.cumsum(hit)])
        upto = np.searchsorted(when, times, side="right")
        start = np.searchsorted(when, t0, side="right")
        clients.append(
            ClientResult(
                client, sid, session.get("role", "honest"), gaps, counts, rewards[-1],
                (upto - start).astype(float), cumulative[upto] - cumulative[start],
            )
        )
    config = ((summary.get("final") or {}).get("state") or {}).get("config") or {}
    prior = config.get("client_prior_strength")
    return Run(run_dir, summary.get("run_id", run_dir.name), summary["strategy"],
               truth_path, times, clients,
               float(prior) if isinstance(prior, (int, float)) and not isinstance(prior, bool) else None,
               config.get("context_mode") if isinstance(config.get("context_mode"), str) else None,
               config.get("reward_mode") if config.get("reward_mode") in ("qoe", "qoe_ttlb") else None)


def client_metrics(result):
    final = result.counts[-1]
    total = float(final.sum())
    regret = float(final @ result.gaps)
    random = result.random_per_observation
    best = float(final[result.best_mask].sum())
    rewards = [
        float(result.reward_sum[j] / final[j]) if final[j] else None for j in range(len(CDNS))
    ]
    return {
        "client": result.client,
        "sid": result.sid,
        "role": result.role,
        "best_cdn": "+".join(c for c, m in zip(CDNS, result.best_mask) if m),
        "most_picked": CDNS[int(final.argmax())] if total else None,
        "observations": total,
        "pct_best": best / total if total else None,
        "regret_ms": regret,
        "regret_per_obs_ms": regret / total if total else None,
        "random_per_obs_ms": random,
        "regret_pct_of_random": regret / (total * random) if total and random > 0 else None,
        "decisions": float(result.dec_n[-1]),
        "decisions_pct_best": (
            float(result.dec_best[-1] / result.dec_n[-1]) if result.dec_n[-1] else None
        ),
        **{f"picks_{cdn}": float(final[j]) for j, cdn in enumerate(CDNS)},
        **{f"mean_reward_{cdn}": rewards[j] for j, cdn in enumerate(CDNS)},
    }


def aggregate(run):
    total = sum(float(c.counts[-1].sum()) for c in run.clients)
    regret = sum(float(c.counts[-1] @ c.gaps) for c in run.clients)
    random = sum(float(c.counts[-1].sum()) * c.random_per_observation for c in run.clients)
    best = sum(float(c.counts[-1][c.best_mask].sum()) for c in run.clients)
    decisions = sum(float(c.dec_n[-1]) for c in run.clients)
    decisions_best = sum(float(c.dec_best[-1]) for c in run.clients)
    return {
        "strategy": run.strategy,
        "client_prior_strength": run.prior,
        "context_mode": run.context_mode,
        "reward_mode": run.reward_mode or "ttlb",
        "run_id": run.run_id,
        "clients": len(run.clients),
        "observations": total,
        "pct_best": best / total if total else None,
        "regret_per_obs_ms": regret / total if total else None,
        "regret_pct_of_random": regret / random if random > 0 else None,
        "decisions_pct_best": decisions_best / decisions if decisions else None,
        "chance_pct_best": float(np.mean([c.best_mask.mean() for c in run.clients])),
    }


def warnings(run):
    notes = []
    means = np.mean([c.gaps for c in run.clients], axis=0)
    if means.max() - means.min() > 1.0:
        notes.append(
            "mean delay differs between CDNs across these players "
            f"({', '.join(f'{c}: {m:.0f} ms' for c, m in zip(CDNS, means))}); a shared "
            "ranking can beat chance. Use a multiple of 3 players."
        )
    few = [c.client for c in run.clients if c.counts[-1].sum() < MIN_OBSERVATIONS]
    if few:
        notes.append(f"players {few} have fewer than {MIN_OBSERVATIONS} observations")
    if any(c.role != "honest" for c in run.clients):
        notes.append("modified (non-honest) players are included in the scores")
    return notes


# ------------------------------------------------------------------- outputs


def pct(value, digits=1):
    return "   -  " if value is None else f"{value * 100:.{digits}f}%"


def print_table(run, rows, agg):
    print(f"\n{run.label}  {run.run_id}  (truth: {run.truth_path.name})")
    print(f"{'client':>6} {'best':>7} {'picked best':>12} {'obs':>5} "
          f"{'regret/obs':>11} {'% of random':>12} {'decisions best':>15}")
    for row in rows:
        print(f"{row['client']:>6} {row['best_cdn']:>7} {pct(row['pct_best']):>12} "
              f"{row['observations']:>5.0f} {row['regret_per_obs_ms'] or 0:>9.1f}ms "
              f"{pct(row['regret_pct_of_random']):>12} {pct(row['decisions_pct_best']):>15}")
    print(f"{'ALL':>6} {'':>7} {pct(agg['pct_best']):>12} {agg['observations']:>5.0f} "
          f"{agg['regret_per_obs_ms'] or 0:>9.1f}ms {pct(agg['regret_pct_of_random']):>12} "
          f"{pct(agg['decisions_pct_best']):>15}   (chance: {pct(agg['chance_pct_best'])})")
    for note in warnings(run):
        print(f"  warning: {note}")


def write_csv(path, rows):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def safe_ratio(numerator, denominator):
    return np.divide(numerator, denominator, out=np.full(len(numerator), np.nan),
                     where=denominator > 0)


def plot_run(run, rows, agg, output, formats):
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), constrained_layout=True)
    fig.suptitle(f"{run.label} — {run.run_id}\nPer-client regret vs NetChaos ground truth",
                 fontsize=13)
    times, clients = run.times, run.clients
    series = len(times) >= 2

    ax = axes[0, 0]
    ax.set_title("Cumulative regret per player (downloads)")
    ax.set_xlabel("Elapsed wall time since run start (s)")
    ax.set_ylabel("Regret (ms of one-way delay)")
    if series:
        for c in clients:
            ax.plot(times, c.regret, lw=1, alpha=0.6, label=f"Client {c.client}")
        ax.plot(times, np.mean([c.regret for c in clients], axis=0), "k", lw=2.5, label="Mean")
        ax.plot(times, np.mean([c.observations * c.random_per_observation for c in clients],
                               axis=0), "k--", lw=1.5, label="Uniform random (expected)")
        ax.legend(fontsize=8, ncol=2)
        ax.grid(alpha=0.3)
    else:
        ax.text(0.5, 0.5, "needs at least 2 samples", ha="center", transform=ax.transAxes)

    ax = axes[0, 1]
    ax.set_title("Share of choices on the best CDN (cumulative, all players)")
    ax.set_xlabel("Elapsed wall time since run start (s)")
    ax.set_ylabel("Share")
    ax.set_ylim(0, 1.02)
    if series:
        picks = sum(c.counts[:, c.best_mask].sum(axis=1) for c in clients)
        total = sum(c.observations for c in clients)
        ax.plot(times, safe_ratio(picks, total), color="#0072B2", lw=2, label="Downloads")
        dec_best, dec_n = sum(c.dec_best for c in clients), sum(c.dec_n for c in clients)
        ax.plot(times, safe_ratio(dec_best, dec_n), color="#D55E00", lw=2, ls="--",
                label="CSS first priority")
        ax.axhline(agg["chance_pct_best"], color="k", ls="--", lw=1.2, label="Chance")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
    else:
        ax.text(0.5, 0.5, "needs at least 2 samples", ha="center", transform=ax.transAxes)

    ax = axes[1, 0]
    ax.set_title("Pick share per CDN (orange box = best CDN for that player)")
    share = np.array([c.counts[-1] / max(1.0, c.counts[-1].sum()) for c in clients])
    ax.imshow(share, vmin=0, vmax=1, cmap="Blues", aspect="auto")
    size = 10 if len(clients) <= 12 else 7
    for i, c in enumerate(clients):
        for j in range(len(CDNS)):
            ax.text(j, i, f"{share[i, j] * 100:.0f}%", ha="center", va="center", fontsize=size,
                    color="white" if share[i, j] > 0.6 else "black")
            if c.best_mask[j]:
                ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False,
                                       edgecolor="#D55E00", lw=2.5))
    ax.set_xticks(range(len(CDNS)), CDNS)
    ax.set_yticks(range(len(clients)), [f"Client {c.client}" for c in clients])

    ax = axes[1, 1]
    ax.set_title(f"Regret as % of random choice (all players: {pct(agg['regret_pct_of_random'])})")
    values = [row["regret_pct_of_random"] for row in rows]
    heights = [0 if v is None else v * 100 for v in values]
    bars = ax.bar([f"Client {r['client']}" for r in rows], heights, color="#0072B2")
    for bar, value in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), pct(value, 0),
                ha="center", va="bottom", fontsize=9)
    ax.axhline(100, color="k", ls="--", lw=1.2)
    ax.text(0.99, 100, "random", ha="right", va="bottom", transform=ax.get_yaxis_transform(),
            fontsize=8)
    ax.set_ylabel("0 % = oracle")
    ax.tick_params(axis="x", rotation=45 if len(rows) > 8 else 0)

    for extension in formats:
        fig.savefig(output / f"regret.{extension}", dpi=180)
    plt.close(fig)


def curve(run):
    x = np.mean([c.observations for c in run.clients], axis=0)
    y = np.mean([c.regret for c in run.clients], axis=0)
    return np.maximum.accumulate(x), y


def compare(runs, aggregates, output, formats):
    stems = {run.truth_path.stem for run in runs}
    groups = defaultdict(list)
    for run, agg in zip(runs, aggregates):
        label = run.label if len(stems) == 1 else f"{run.label} [{run.truth_path.stem}]"
        groups[label].append((run, agg))

    fig, axes = plt.subplots(1, 3, figsize=(17, 5.2), constrained_layout=True)
    fig.suptitle("Strategy comparison (mean over replicates; bands and bars show ± std)")
    ax = axes[0]
    ax.set_title("Cumulative regret per player")
    ax.set_xlabel("Learned observations per player (curves start at the first sample)")
    ax.set_ylabel("Regret (ms of one-way delay)")
    colors = plt.get_cmap("tab10")
    for index, (label, items) in enumerate(groups.items()):
        curves = [curve(run) for run, _ in items if len(run.times) >= 2]
        if not curves:
            continue
        limit = min(x[-1] for x, _ in curves)
        # Start where the data start: np.interp would repeat the first value to the left of it.
        begin = max(x[0] for x, _ in curves)
        grid = np.linspace(begin if begin < limit else 0.0, limit, 100)
        stack = np.array([np.interp(grid, x, y) for x, y in curves])
        mean = stack.mean(axis=0)
        ax.plot(grid, mean, lw=2, color=colors(index), label=f"{label} (n={len(curves)})")
        if len(curves) > 1:
            ax.fill_between(grid, mean - stack.std(axis=0), mean + stack.std(axis=0),
                            color=colors(index), alpha=0.2)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    def bars(ax, key, title, reference, ref_label):
        ax.set_title(title)
        names, means, errors = [], [], []
        for label, items in groups.items():
            values = [agg[key] * 100 for _, agg in items if agg[key] is not None]
            if values:
                names.append(label)
                means.append(np.mean(values))
                errors.append(np.std(values) if len(values) > 1 else 0)
        positions = range(len(names))
        ax.bar(positions, means, yerr=errors, capsize=4,
               color=[colors(i) for i in range(len(names))])
        for position, mean, error in zip(positions, means, errors):
            ax.text(position, mean + error, f"{mean:.0f}%", ha="center", va="bottom", fontsize=9)
        ax.axhline(reference, color="k", ls="--", lw=1.2)
        ax.text(0.99, reference, ref_label, ha="right", va="bottom",
                transform=ax.get_yaxis_transform(), fontsize=8)
        ax.set_xticks(list(positions), names, rotation=20, ha="right", fontsize=8)

    bars(axes[1], "regret_pct_of_random", "Final regret as % of random choice (lower is better)",
         100, "random")
    chance = np.mean([agg["chance_pct_best"] for agg in aggregates]) * 100
    bars(axes[2], "pct_best", "Final share of downloads on the best CDN", chance, "chance")
    for extension in formats:
        fig.savefig(output / f"comparison.{extension}", dpi=180)
    plt.close(fig)

    write_csv(output / "comparison.csv", [
        {"label": label, **agg} for label, items in groups.items() for _, agg in items
    ])


# ---------------------------------------------------------------------- main


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("inputs", nargs="+", type=Path,
                        help="Run directories, or parents searched for summary.json")
    parser.add_argument("--truth", type=Path,
                        help="<manifest>.truth.json; default: derived from the run's fault manifest")
    parser.add_argument("--after", type=float, default=0.0,
                        help="Ignore observations before this elapsed time in seconds")
    parser.add_argument("--output", type=Path,
                        help="Output root (default: <run>/regret and results/regret-comparison)")
    parser.add_argument("--formats", nargs="+", choices=("png", "svg", "pdf"), default=["png"])
    parser.add_argument("--no-compare", action="store_true",
                        help="Skip the cross-run comparison")
    args = parser.parse_args()

    runs, aggregates = [], []
    for run_dir in find_runs(args.inputs):
        summary = json.loads((run_dir / "summary.json").read_text())
        if "strategy" not in summary or "sessions" not in summary:
            print(f"skipping {run_dir}: incomplete summary.json (failed run?)", file=sys.stderr)
            continue
        truth_path, delays = load_truth(summary, args.truth)
        run = analyze(run_dir, summary, truth_path, delays, args.after)
        rows = [client_metrics(c) for c in run.clients]
        agg = aggregate(run)
        output = args.output / run_dir.name if args.output else run_dir / "regret"
        output.mkdir(parents=True, exist_ok=True)
        write_csv(output / "regret_per_client.csv", rows)
        (output / "regret.json").write_text(
            json.dumps({"summary": agg, "clients": rows, "warnings": warnings(run)}, indent=2) + "\n"
        )
        plot_run(run, rows, agg, output, args.formats)
        print_table(run, rows, agg)
        print(f"  -> {output}")
        runs.append(run)
        aggregates.append(agg)

    if not runs:
        parser.error("No usable summary.json found in the supplied paths")
    if len(runs) > 1 and not args.no_compare:
        output = args.output or ROOT / "results" / "regret-comparison"
        output.mkdir(parents=True, exist_ok=True)
        compare(runs, aggregates, output, args.formats)
        print(f"\nComparison -> {output}")


if __name__ == "__main__":
    main()
