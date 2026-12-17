"""Run the validation-only ThetaForge mutation policy, with a durable decision log."""

import argparse
import json
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

from agents.rsi import decide, inspect_trial, propose
from train import THETA_200M


def run_trial(directory, seed, scale, revision):
    subprocess.run([
        sys.executable, "-m", "train", "--benchmark", "cifar10", "--pilot",
        "--theta-revision", revision, "--seed", str(seed), "--mutation-scale", str(scale),
        "--search-seconds", "120", "--hybrid-steps", "2", "--output-dir", str(directory),
    ], check=True, stdout=subprocess.DEVNULL)
    report = json.loads((directory / "report.json").read_text())
    config = report["config"]
    if (config["checkpoint"] != THETA_200M or config["revision"] != revision
            or config["benchmark"] != "cifar10" or config["search"]["seconds"] != 120
            or config["search"]["hybrid_steps"] != 2):
        raise ValueError("Checkpoint or benchmark protocol changed")
    return report


def run_loop(root, revision, trial=run_trial):
    root.mkdir(parents=True)
    started = perf_counter()
    log = dict(revision=revision, selected_scale=0.05, rounds=[], trials=[])
    protocol = None

    def save():
        log["wall_seconds"] = perf_counter() - started
        log["updated_utc"] = datetime.now(timezone.utc).isoformat()
        temp = root / "summary.tmp"
        temp.write_text(json.dumps(log, indent=2, allow_nan=False) + "\n")
        temp.replace(root / "summary.json")

    def evaluate(label, seed, scale):
        nonlocal protocol
        directory = root / f"{label}-{seed}-{scale}"
        entry = dict(seed=seed, scale=scale, report=f"{directory.name}/report.json")
        log["trials"].append(entry)
        save()
        report = trial(directory, seed, scale, revision)
        result = inspect_trial(report, seed, scale)
        config = dict(report["config"])
        del config["seed"]
        config["search"] = dict(config["search"])
        del config["search"]["mutation_scale"]
        if protocol is None:
            protocol = config
            log["protocol"] = config
        elif config != protocol:
            raise ValueError("Trial configuration differs from pilot")
        entry["latent_loss"] = result[1]
        return result

    previous = None
    current = None
    try:
        evaluate("pilot", 2001, 0.05)
        for index, first_seed in enumerate((2101, 2104), 1):
            baseline, candidate = propose(previous)
            current = dict(id=f"TF-0{index}", baseline=baseline, candidate=candidate, pairs=[])
            log["rounds"].append(current)
            order = (baseline, candidate) if index == 1 else (candidate, baseline)
            for seed in range(first_seed, first_seed + 3):
                results = {scale: evaluate(current["id"], seed, scale) for scale in order}
                parents, control = results[baseline]
                other, proposed = results[candidate]
                if parents != other:
                    raise ValueError(f"Starting networks differ for seed {seed}")
                current["pairs"].append(dict(seed=seed, baseline_loss=control,
                                             candidate_loss=proposed, delta=proposed - control))
            current.update(decide(current["pairs"]))
            previous = current["decision"]
            if previous == "accept":
                log["selected_scale"] = candidate
            save()
        log["status"] = "complete"
    except (Exception, KeyboardInterrupt) as error:
        log.update(status="stop", reason=f"{type(error).__name__}: {error}")
        if current is not None and "decision" not in current:
            current["decision"] = "stop"
        save()
        raise
    save()
    return log


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--theta-revision", required=True, help="Full Theta-200M commit SHA")
    args = parser.parse_args()
    if not re.fullmatch("[0-9a-f]{40}", args.theta_revision):
        parser.error("Pin --theta-revision to a full lowercase commit SHA")
    log = run_loop(args.output_dir, args.theta_revision)
    print(f"Selected mutation scale {log['selected_scale']} (see {args.output_dir}/summary.json)")


if __name__ == "__main__":
    main()
