from usimgen.config.schema import ExperimentConfig
from usimgen.eval.runner import MetricResults, run_all_metrics, save_metrics
from usimgen.runners._cli import build_common_parser, load_config_from_args


def run_eval(config: ExperimentConfig) -> tuple[str, MetricResults]:
    results = run_all_metrics(config)
    metrics_json_path, metrics_csv_path = save_metrics(results, config.eval.output_dir)
    print(f"[eval] metrics saved to {metrics_json_path}")
    print(f"[eval] metrics csv saved to {metrics_csv_path}")
    return str(metrics_json_path), results


def main() -> None:
    parser = build_common_parser("Evaluate metrics")
    args = parser.parse_args()
    config = load_config_from_args(args)
    run_eval(config)


if __name__ == "__main__":
    main()
