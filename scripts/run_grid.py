#!/usr/bin/env python3
"""Run the strategy grid under conditions that keep the runs comparable.

* Interleaved order: replicate 1 runs every strategy, then replicate 2, and so
  on. The starting strategy rotates on each replicate (a Latin square), so no
  strategy always runs first or last and time-dependent effects are spread out.
* Fresh CDN caches: the CDN pods are recreated, and therefore re-warmed, every
  --rewarm-every runs. Nginx keeps media for 1 h (proxy_cache_valid); after that
  it answers STALE and the runner flags the run.
* Clean runs only: a run that fails, or whose summary lists `problems`, is moved
  to <output>-flagged/ and repeated, up to --max-attempts times.
* Prior ablation: --prior-strengths 0 5 runs every *_client strategy once per
  prior value (0 disables the shared prior); other strategies run once.
* Context ablation: --context-modes decision segment none runs every linucb* strategy once per
  mode (decision = current behaviour, segment = buffer of each segment, none = no buffer,
  rich = buffer, recent ttlb per CDN, throughput and bitrate).
* Reward: --reward-mode qoe or qoe_ttlb (with --qoe-weight) trains every run of the grid
  with a QoE-based reward; use a separate --output per reward mode to compare them.
* Resumable: finished (replicate, strategy, prior, mode) runs are kept in
  <output>/grid-progress.jsonl. Run the same command again to continue.

It refuses to start when the video has irregular segment durations, because the
reward depends on the segment duration `d` (see check_mpd).

    python3 scripts/run_grid.py --dry-run          # show the plan only
    python3 scripts/run_grid.py                    # 6 strategies x 3 replicates
    python3 scripts/regret_report.py results/grid  # analyse afterwards
"""

import argparse
import json
import shutil
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STRATEGIES = (
    "ucb1", "linucb", "epsilon_greedy",
    "ucb1_client", "linucb_client", "epsilon_greedy_client",
)
# Not part of the default sets above; choose it explicitly.
NEURAL = ("neural_linear",)
CDN_PODS = ("cdn-1-edge-1", "cdn-2-edge-1", "cdn-3-edge-1")
MPD_NS = {"d": "urn:mpeg:dash:schema:mpd:2011"}


def log(message):
    print(f"[{datetime.now():%H:%M:%S}] {message}", flush=True)


def kube(context, *args, check=True, quiet=False):
    return subprocess.run(
        ["kubectl", "--context", context, *args], cwd=ROOT, check=check,
        capture_output=quiet, text=True,
    )


# ---------------------------------------------------------------- pre-flight


def check_mpd(path):
    """Return a list of problems with the video segment durations."""
    problems = []
    root = ET.parse(path).getroot()
    for aset in root.iterfind(".//d:AdaptationSet", MPD_NS):
        for rep in aset.iterfind("d:Representation", MPD_NS):
            kind = aset.get("contentType") or rep.get("mimeType", "")
            template = rep.find("d:SegmentTemplate", MPD_NS)
            if template is None:
                template = aset.find("d:SegmentTemplate", MPD_NS)
            if not kind.startswith("video") or template is None:
                continue
            durations = []
            for entry in template.iterfind("d:SegmentTimeline/d:S", MPD_NS):
                durations += [int(entry.get("d"))] * (int(entry.get("r", 0)) + 1)
            body = durations[:-1]  # the last segment is allowed to be shorter
            if body and max(body) > min(body) * 1.02:
                scale = int(template.get("timescale", 1))
                odd = sorted({round(value / scale, 1) for value in body})
                problems.append(
                    f"representation {rep.get('id')}: segment durations {odd} s are not uniform"
                )
    return problems


def preflight(args):
    errors = []
    manifest = ROOT / args.fault_manifest
    if not manifest.is_file():
        errors.append(f"{args.fault_manifest} not found; generate it with scripts/netchaos_profiles.py")
    else:
        rules = sum(1 for line in manifest.read_text().splitlines() if line.startswith("kind: NetworkChaos"))
        if rules != 3 * args.clients:
            errors.append(
                f"{args.fault_manifest} has {rules} rules, expected {3 * args.clients} "
                f"(3 CDNs x {args.clients} clients); regenerate it with --clients {args.clients}"
            )
        if not manifest.with_suffix(".truth.json").is_file():
            errors.append(f"{manifest.with_suffix('.truth.json')} not found")
    mpd = ROOT / args.mpd_file
    if mpd.is_file():
        if not args.force:
            errors += [f"{problem}. Re-encode with a fixed GOP (-g/-keyint_min = fps x 4, rounded up) "
                       "or pass --force" for problem in check_mpd(mpd)]
    else:
        log(f"warning: {args.mpd_file} not found, segment durations were not checked")
    if args.dry_run:
        return errors
    try:
        kube(args.context, "get", "nodes", quiet=True)
    except (subprocess.CalledProcessError, FileNotFoundError):
        errors.append(f"cannot reach the cluster with context {args.context} (is Docker/Kind running?)")
        return errors
    leftovers = kube(args.context, "get", "networkchaos", "-o", "name", check=False, quiet=True).stdout.split()
    if leftovers:
        errors.append(f"NetworkChaos objects are still present ({len(leftovers)}); "
                      "run: kubectl delete networkchaos --all")
    return errors


# ------------------------------------------------------------------ helpers


def configurations(strategies, priors, modes=None):
    """(strategy, prior, mode) triples.

    *_client strategies are repeated for each prior and linucb* strategies for each context mode.
    """
    configs = []
    for strategy in strategies:
        strategy_priors = priors if priors and strategy.endswith("_client") else [None]
        strategy_modes = modes if modes and strategy.startswith("linucb") else [None]
        configs += [(strategy, prior, mode) for prior in strategy_priors for mode in strategy_modes]
    return configs


def label(strategy, prior, mode=None):
    text = strategy if prior is None else f"{strategy} (prior {prior:g})"
    return text if mode is None else f"{text} [context {mode}]"


def plan(configs, replicates):
    """(replicate, strategy, prior, mode) tuples; the first configuration rotates each replicate."""
    items = []
    for replicate in range(1, replicates + 1):
        shift = (replicate - 1) % len(configs)
        items += [(replicate, *config) for config in configs[shift:] + configs[:shift]]
    return items


def summaries(output):
    return set(output.glob("*/*/summary.json"))


def recreate_cdns(context):
    log("recreating the CDN pods to start from an empty cache")
    kube(context, "delete", "pod", *CDN_PODS, "--ignore-not-found", quiet=True)
    kube(context, "apply", "-f", "manifests/k8s-deploy.yaml", quiet=True)
    kube(context, "wait", "--for=condition=Ready", *[f"pod/{p}" for p in CDN_PODS],
         "--timeout=180s", quiet=True)


def cleanup(context):
    kube(context, "delete", "networkchaos", "--all", "--ignore-not-found", check=False, quiet=True)
    kube(context, "delete", "pod", "-l", "app=dash-client", "--ignore-not-found", check=False, quiet=True)


def execute(args, strategy, prior, mode, skip_warmup):
    """Run one experiment. Returns (summary_path, error_message)."""
    output = ROOT / args.output
    before = summaries(output)
    command = [
        args.python, "scripts/multi_client.py", "--strategy", strategy,
        "--clients", str(args.clients), "--seconds", str(args.seconds),
        "--fault-manifest", args.fault_manifest, "--output", args.output,
    ]
    if prior is not None:
        command += ["--client-prior-strength", str(prior)]
    if mode is not None:
        command += ["--context-mode", mode]
    if args.reward_mode is not None:
        command += ["--reward-mode", args.reward_mode]
    if args.qoe_weight is not None:
        command += ["--qoe-weight", str(args.qoe_weight)]
    if skip_warmup:
        command.append("--skip-warmup")
    result = subprocess.run(command, cwd=ROOT)
    created = sorted(summaries(output) - before)
    found = created[0] if len(created) == 1 else None
    if result.returncode != 0:
        return found, f"runner exited with code {result.returncode}"
    if found is None:
        return None, f"expected one new summary.json, found {len(created)}"
    return found, None


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--strategies", nargs="+", choices=STRATEGIES + NEURAL, default=list(STRATEGIES))
    parser.add_argument("--prior-strengths", nargs="+", type=float,
                        help="Run each *_client strategy once per value (0 disables the shared prior)")
    parser.add_argument("--context-modes", nargs="+", choices=("decision", "segment", "none", "rich"),
                        help="Run each linucb* strategy once per LinUCB context mode")
    parser.add_argument("--reward-mode", choices=("ttlb", "qoe", "qoe_ttlb"),
                        help="Segment reward for every run (default: ttlb, d/(d+5*ttlb))")
    parser.add_argument("--qoe-weight", type=float,
                        help="Weight of the QoE term with --reward-mode qoe_ttlb (default 0.5)")
    parser.add_argument("--replicates", type=int, default=3)
    parser.add_argument("--clients", type=int, default=6)
    parser.add_argument("--seconds", type=int, default=300)
    parser.add_argument("--fault-manifest", default="manifests/per-client-netchaos.yaml")
    parser.add_argument("--output", default="results/grid")
    parser.add_argument("--context", default="kind-kind")
    parser.add_argument("--mpd-file", default="bucket/Eldorado/4sec/avc/manifest.mpd")
    parser.add_argument("--python", default=str(ROOT / ".venv/bin/python")
                        if (ROOT / ".venv/bin/python").exists() else sys.executable)
    parser.add_argument("--rewarm-every", type=int, default=3,
                        help="Recreate and re-warm the CDN caches every N runs (default 3)")
    parser.add_argument("--max-attempts", type=int, default=2)
    parser.add_argument("--keep-flagged", action="store_true",
                        help="Keep runs with problems in the output instead of moving them away")
    parser.add_argument("--force", action="store_true", help="Skip the segment-duration check")
    parser.add_argument("--dry-run", action="store_true", help="Print the plan and exit")
    args = parser.parse_args()
    if args.replicates < 1 or args.rewarm_every < 1 or args.max_attempts < 1:
        parser.error("--replicates, --rewarm-every and --max-attempts must be positive")
    if args.prior_strengths:
        if not all(0 <= value < float("inf") for value in args.prior_strengths):
            parser.error("--prior-strengths must be finite numbers >= 0")
        if not any(s.endswith("_client") for s in args.strategies):
            parser.error("--prior-strengths needs at least one *_client strategy")
        args.prior_strengths = list(dict.fromkeys(args.prior_strengths))
    if args.qoe_weight is not None and (args.reward_mode != "qoe_ttlb" or not 0 <= args.qoe_weight <= 1):
        parser.error("--qoe-weight needs --reward-mode qoe_ttlb and a value in [0, 1]")
    if args.context_modes:
        if not any(s.startswith("linucb") for s in args.strategies):
            parser.error("--context-modes needs at least one linucb strategy")
        args.context_modes = list(dict.fromkeys(args.context_modes))

    errors = preflight(args)
    if errors:
        print("Cannot start:", *[f"  - {e}" for e in errors], sep="\n", file=sys.stderr)
        return 2

    output = ROOT / args.output
    flagged_root = ROOT / f"{args.output}-flagged"
    items = plan(configurations(list(args.strategies), args.prior_strengths, args.context_modes), args.replicates)
    if args.dry_run:
        print(f"{len(items)} runs, output {args.output}, reward {args.reward_mode or 'ttlb'}, "
              f"CDN caches re-warmed every {args.rewarm_every} runs")
        for number, (replicate, strategy, prior, mode) in enumerate(items, 1):
            print(f"{number:3d}. replicate {replicate}  {label(strategy, prior, mode)}")
        return 0

    output.mkdir(parents=True, exist_ok=True)
    config = {"clients": args.clients, "seconds": args.seconds, "fault_manifest": args.fault_manifest}
    if args.reward_mode not in (None, "ttlb"):  # absent key = ttlb, so older grids still resume
        config["reward_mode"] = args.reward_mode
        if args.reward_mode == "qoe_ttlb":
            config["qoe_weight"] = 0.5 if args.qoe_weight is None else args.qoe_weight
    config_file = output / "grid-config.json"
    if config_file.exists() and json.loads(config_file.read_text()) != config:
        print(f"{config_file} holds a different configuration; use another --output", file=sys.stderr)
        return 2
    config_file.write_text(json.dumps(config, indent=2) + "\n")

    progress_file = output / "grid-progress.jsonl"
    done = set()
    if progress_file.exists():
        for line in progress_file.read_text().splitlines():
            record = json.loads(line)
            done.add((record["replicate"], record["strategy"], record.get("prior"), record.get("context_mode")))

    pending = [item for item in items if item not in done]
    log(f"{len(items)} runs planned, {len(items) - len(pending)} already done, {len(pending)} to go")
    failed, durations, since_warm = [], [], args.rewarm_every
    try:
        for index, (replicate, strategy, prior, mode) in enumerate(pending, 1):
            for attempt in range(1, args.max_attempts + 1):
                if since_warm >= args.rewarm_every:
                    recreate_cdns(args.context)
                    since_warm = 0
                warm = since_warm == 0
                log(f"run {index}/{len(pending)}: replicate {replicate}, {label(strategy, prior, mode)}, "
                    f"attempt {attempt}{'' if warm else ' (reusing warm cache)'}")
                started = time.monotonic()
                summary_path, error = execute(args, strategy, prior, mode, skip_warmup=not warm)
                since_warm += 1
                problems = []
                if summary_path and error is None:
                    problems = json.loads(summary_path.read_text()).get("problems") or []
                    if problems:
                        error = "; ".join(problems)
                if error is None or (problems and args.keep_flagged):
                    break
                log(f"  not usable: {error}")
                cleanup(args.context)
                since_warm = args.rewarm_every  # start the next attempt from a fresh cache
                if summary_path and not args.keep_flagged:
                    run_dir = summary_path.parent.parent
                    flagged_root.mkdir(parents=True, exist_ok=True)
                    shutil.move(str(run_dir), str(flagged_root / run_dir.name))
                    log(f"  moved to {flagged_root.relative_to(ROOT)}/{run_dir.name}")
            else:
                failed.append((replicate, strategy, prior, mode, error))
                continue
            durations.append(time.monotonic() - started)
            with progress_file.open("a") as handle:
                handle.write(json.dumps({"replicate": replicate, "strategy": strategy, "prior": prior, "context_mode": mode,
                                         "run": str(summary_path.parent.relative_to(ROOT))}) + "\n")
            remaining = len(pending) - index
            eta = timedelta(seconds=int(remaining * sum(durations) / len(durations)))
            log(f"  done ({int(durations[-1])} s); about {eta} left")
    except KeyboardInterrupt:
        log("interrupted, cleaning up; run the same command again to resume")
        cleanup(args.context)
        return 130
    except subprocess.CalledProcessError as error:
        detail = (error.stderr or "").strip().splitlines()[-1:] or [str(error)]
        log(f"command failed: {' '.join(map(str, error.cmd))}\n  {detail[0]}")
        log("progress is saved; fix the problem and run the same command again")
        return 3

    log(f"finished: {len(pending) - len(failed)} ok, {len(failed)} failed")
    for replicate, strategy, prior, mode, error in failed:
        log(f"  FAILED replicate {replicate} {label(strategy, prior, mode)}: {error}")
    print(f"\nAnalyse with:  python3 scripts/regret_report.py {args.output}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
