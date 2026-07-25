import argparse
import csv
import json
from pathlib import Path

from usimgen.config.loader import load_experiment_config
from usimgen.config.schema import ExperimentConfig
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


def _build_row(config: ExperimentConfig | None = None) -> dict[str, str]:
    return {
        "experiment_name": config.experiment_name if config is not None else "",
        "method": config.method.name if config is not None else "",
        "status": "pending",
        "checkpoint_path": "",
        "generated_samples": "",
        "fid": "",
        "lpips": "",
        "clip_similarity": "",
        "metrics_path": "",
        "error": "",
    }


def _run_experiment(
    config: ExperimentConfig,
    *,
    skip_train: bool,
    skip_infer: bool,
    skip_eval: bool,
) -> dict[str, str]:
    experiment_config = config.model_copy(deep=True)
    row = _build_row(experiment_config)

    if not skip_train:
        checkpoint_path = run_train(experiment_config).resolve()
        row["checkpoint_path"] = str(checkpoint_path)
        if experiment_config.infer is None:
            if not skip_infer or not skip_eval:
                raise ValueError("学習後の推論または評価にはinfer設定が必要です")
        else:
            infer_config = experiment_config.model_copy(deep=True)
            assert infer_config.infer is not None
            infer_config.infer.checkpoint_path = checkpoint_path
            experiment_config = infer_config
    elif experiment_config.infer is not None:
        row["checkpoint_path"] = str(experiment_config.infer.checkpoint_path.resolve())

    if not skip_infer:
        generated = run_infer(experiment_config)
        row["generated_samples"] = str(generated)

    if not skip_eval:
        metrics_path, metrics = run_eval(experiment_config)
        row["metrics_path"] = str(metrics_path)
        if "fid" in metrics:
            row["fid"] = f"{float(metrics['fid']):.6f}"
        if "lpips" in metrics:
            row["lpips"] = f"{float(metrics['lpips']):.6f}"
        if "clip_similarity" in metrics:
            row["clip_similarity"] = f"{float(metrics['clip_similarity']):.6f}"

    row["status"] = "ok"
    return row


def main() -> None:
    parser = _build_parser()
    args = parser.parse_args()

    rows: list[dict[str, str]] = []

    for config_path in args.experiments:
        config: ExperimentConfig | None = None
        try:
            config = load_experiment_config([config_path], args.set)
            row = _run_experiment(
                config,
                skip_train=args.skip_train,
                skip_infer=args.skip_infer,
                skip_eval=args.skip_eval,
            )
        except NotImplementedError as error:
            row = _build_row(config)
            row["status"] = "partial"
            row["error"] = str(error)
            print(f"[benchmark] partial: {config_path} -> {error}")
        except Exception as error:
            row = _build_row(config)
            row["status"] = "failed"
            row["error"] = str(error)
            print(f"[benchmark] failed: {config_path} -> {error}")

        rows.append(row)

    summary_json, leaderboard_csv = _write_summary(args.output_dir, rows)
    print(f"[benchmark] summary: {summary_json}")
    print(f"[benchmark] leaderboard: {leaderboard_csv}")


if __name__ == "__main__":
    main()
