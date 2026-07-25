import argparse
import csv
import json
from pathlib import Path

from usimgen.config.loader import load_experiment_config
from usimgen.runners.eval import run_eval
from usimgen.runners.infer import run_infer
from usimgen.runners.train import run_train


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run end-to-end benchmark")
    parser.add_argument(
        "--experiments",
        nargs="+",
        required=True,
        type=Path,
        help="Experiment config paths",
    )
    parser.add_argument("--set", nargs="*", default=[])
    parser.add_argument("--skip-train", action="store_true")
    parser.add_argument("--skip-infer", action="store_true")
    parser.add_argument("--skip-eval", action="store_true")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/benchmark"))
    return parser


def _write_summary(output_dir: Path, rows: list[dict[str, str]]) -> tuple[Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    summary_json = output_dir / "summary.json"
    leaderboard_csv = output_dir / "leaderboard.csv"

    summary_json.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")

    fieldnames = [
        "experiment_name",
        "method",
        "status",
        "checkpoint_path",
        "generated_samples",
        "fid",
        "lpips",
        "clip_similarity",
        "metrics_path",
        "error",
    ]
    with leaderboard_csv.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)

    return summary_json, leaderboard_csv


def main() -> None:
    parser = _build_parser()
    args = parser.parse_args()

    rows: list[dict[str, str]] = []

    for config_path in args.experiments:
        row: dict[str, str] = {
            "experiment_name": "",
            "method": "",
            "status": "pending",
            "checkpoint_path": "",
            "generated_samples": "",
            "fid": "",
            "lpips": "",
            "clip_similarity": "",
            "metrics_path": "",
            "error": "",
        }

        try:
            config = load_experiment_config([config_path], args.set)
            row["experiment_name"] = config.experiment_name
            row["method"] = config.method.name

            if not args.skip_train:
                checkpoint_path = run_train(config)
                row["checkpoint_path"] = str(checkpoint_path)

            if not args.skip_infer:
                generated = run_infer(config)
                row["generated_samples"] = str(generated)

            if not args.skip_eval:
                metrics_path, metrics = run_eval(config)
                row["metrics_path"] = str(metrics_path)
                if "fid" in metrics:
                    row["fid"] = f"{metrics['fid']:.6f}"
                if "lpips" in metrics:
                    row["lpips"] = f"{metrics['lpips']:.6f}"
                if "clip_similarity" in metrics:
                    row["clip_similarity"] = f"{metrics['clip_similarity']:.6f}"

            row["status"] = "ok"
        except NotImplementedError as error:
            row["status"] = "partial"
            row["error"] = str(error)
            print(f"[benchmark] partial: {config_path} -> {error}")
        except Exception as error:
            row["status"] = "failed"
            row["error"] = str(error)
            print(f"[benchmark] failed: {config_path} -> {error}")

        rows.append(row)

    summary_json, leaderboard_csv = _write_summary(args.output_dir, rows)
    print(f"[benchmark] summary: {summary_json}")
    print(f"[benchmark] leaderboard: {leaderboard_csv}")


if __name__ == "__main__":
    main()
