"""Train in groups, continue the candidate chain, and preserve the global-best champion."""
import argparse
import json
import shutil
import subprocess
import sys
from datetime import datetime, timedelta
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
TRAIN_SCRIPT = ROOT / "scripts" / "train_drone_detector.py"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-yaml", type=Path, required=True)
    parser.add_argument("--initial-weights", type=Path, required=True)
    parser.add_argument("--name", default="dut_yolo26n_mcl_hardbg3_v3_3epoch")
    parser.add_argument("--cycle-epochs", type=int, default=3)
    parser.add_argument("--baseline-map5095", type=float, required=True,
                        help="Best validation mAP50-95 for --initial-weights; only exceeders advance.")
    parser.add_argument("--estimate-cycle-minutes", type=int, default=85,
                        help="Start another full cycle only if this much time remains before the deadline.")
    parser.add_argument("--deadline-hour", type=int, default=8,
                        help="Local 24-hour deadline hour (0-23); default: 8.")
    parser.add_argument("--batch", type=int, default=6)
    parser.add_argument("--image-size", type=int, default=960)
    parser.add_argument("--learning-rate", type=float, default=0.000001)
    parser.add_argument("--warmup-epochs", type=float, default=0.5)
    parser.add_argument("--close-mosaic", type=int, default=0)
    parser.add_argument("--compare-every", type=int, default=3)
    args = parser.parse_args()

    dataset = args.dataset_yaml if args.dataset_yaml.is_absolute() else ROOT / args.dataset_yaml
    current = args.initial_weights if args.initial_weights.is_absolute() else ROOT / args.initial_weights
    if not dataset.is_file():
        raise FileNotFoundError(dataset)
    if not current.is_file():
        raise FileNotFoundError(current)
    if args.cycle_epochs < 1 or args.estimate_cycle_minutes < 1:
        parser.error("cycle-epochs and estimate-cycle-minutes must be positive")
    if not 0 <= args.deadline_hour <= 23:
        parser.error("deadline-hour must be between 0 and 23")

    now = datetime.now().astimezone()
    deadline = now.replace(hour=args.deadline_hour, minute=0, second=0, microsecond=0)
    if now >= deadline:
        deadline += timedelta(days=1)

    project = ROOT / "runs" / "drone"
    cycle_reports = []
    global_best = {
        "checkpoint": str(current),
        "map5095": args.baseline_map5095,
        "source": "baseline checkpoint",
    }
    candidate = {"checkpoint": str(current), "map5095": args.baseline_map5095,
                 "source": "initial candidate"}
    cycle = 0
    while True:
        remaining = (deadline - datetime.now().astimezone()).total_seconds() / 60
        if remaining < args.estimate_cycle_minutes:
            print(f"Stopping before a new cycle: {remaining:.1f} minutes remain; "
                  f"a complete {args.cycle_epochs}-epoch cycle is estimated at "
                  f"{args.estimate_cycle_minutes} minutes.", flush=True)
            break

        cycle += 1
        run_label = "normal" if cycle == 1 else f"A{cycle - 1}"
        run_name = f"{args.name}_{deadline:%Y%m%d}_{run_label}"
        output_weight = ROOT / "data" / "models" / f"{run_name}_best.pt"
        run_dir = project / run_name
        if run_dir.exists():
            raise FileExistsError(f"Refusing to overwrite existing cycle: {run_dir}")

        print(f"\n=== Cycle {cycle}: {args.cycle_epochs} epochs from candidate "
              f"{candidate['checkpoint']} (candidate mAP50-95={candidate['map5095']}; "
              f"champion={global_best['map5095']}) ===", flush=True)
        command = [
            sys.executable, str(TRAIN_SCRIPT),
            "--dataset-yaml", str(dataset),
            "--initial-weights", str(current),
            "--epochs", str(args.cycle_epochs),
            "--patience", str(args.cycle_epochs),
            "--batch", str(args.batch),
            "--image-size", str(args.image_size),
            "--learning-rate", str(args.learning_rate),
            "--warmup-epochs", str(args.warmup_epochs),
            "--close-mosaic", str(args.close_mosaic),
            "--compare-every", str(args.compare_every),
            "--name", run_name,
            "--output-weights", str(output_weight),
        ]
        result = subprocess.run(command, cwd=ROOT)
        if result.returncode != 0:
            raise SystemExit(f"Training cycle {cycle} exited with code {result.returncode}.")

        comparison_path = run_dir / "checkpoint_comparison.json"
        comparison = json.loads(comparison_path.read_text(encoding="utf-8"))
        best = comparison["selections"]["best_map5095"]
        selected = Path(best["exported_checkpoint"])
        if not selected.is_file():
            raise FileNotFoundError(selected)
        score = float(best["map5095"])
        run_improved = score > float(global_best["map5095"])
        checkpoint_label = f"A{cycle}"
        candidate_checkpoint = ROOT / "data" / "models" / f"{args.name}_{deadline:%Y%m%d}_{checkpoint_label}_candidate.pt"
        candidate_checkpoint.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(selected, candidate_checkpoint)
        candidate = {"checkpoint": str(candidate_checkpoint), "map5095": score,
                     "source": str(selected), "cycle": cycle, "epoch": best["epoch"]}
        current = candidate_checkpoint
        if run_improved:
            champion_checkpoint = ROOT / "data" / "models" / f"{args.name}_{deadline:%Y%m%d}_{checkpoint_label}_champion.pt"
            shutil.copy2(selected, champion_checkpoint)
            global_best = {
                "checkpoint": str(champion_checkpoint),
                "map5095": score,
                "source": str(selected),
                "cycle": cycle,
                "epoch": best["epoch"],
            }
        cycle_reports.append({
            "cycle": cycle,
            "run_label": run_label,
            "selected_checkpoint_label": checkpoint_label,
            "run": str(run_dir),
            "group_best_epoch_metrics": best,
            "candidate_checkpoint_for_next_group": str(candidate_checkpoint),
            "advanced_global_best_champion": run_improved,
            "global_best_mAP50_95_after_group": global_best["map5095"],
            "candidate_mAP50_95_after_group": candidate["map5095"],
        })
        if run_improved:
            print(f"Cycle {cycle}: mAP50-95 improved to {best['map5095']} "
                  f"(recall={best['recall']}, precision={best['precision']}); promoted to champion. "
                  f"Candidate {candidate_checkpoint} will seed the next group.", flush=True)
        else:
            print(f"Cycle {cycle}: candidate mAP50-95={best['map5095']} did not beat "
                  f"champion={global_best['map5095']}; champion is preserved, and the candidate "
                  f"continues into the next group from {candidate_checkpoint}.", flush=True)

    final_path = ROOT / "data" / "models" / f"{args.name}_global_best.pt"
    final_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(global_best["checkpoint"], final_path)
    summary = {
        "deadline_local": deadline.isoformat(),
        "dataset_yaml": str(dataset),
        "cycles_completed": cycle,
        "cycle_reports": cycle_reports,
        "baseline_map5095": args.baseline_map5095,
        "selection_rule": "advance only when a group's best validation mAP50-95 is strictly higher than the prior global best",
        "final_selection": global_best,
        "final_checkpoint": str(final_path),
        "final_candidate": candidate,
    }
    summary_path = ROOT / "runs" / "drone" / f"{args.name}_{deadline:%Y%m%d}_cycles_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nFinal global-best checkpoint: {final_path} "
          f"(validation mAP50-95={global_best['map5095']})", flush=True)
    print(f"Cycle summary: {summary_path}", flush=True)


if __name__ == "__main__":
    main()
