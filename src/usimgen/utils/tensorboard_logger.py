from pathlib import Path


class TrainTensorBoardLogger:
    def __init__(self, *, log_dir: Path, enabled: bool) -> None:
        self.enabled = enabled
        self.writer = None
        if not enabled:
            return

        try:
            from torch.utils.tensorboard import SummaryWriter
        except ImportError as exc:  # pragma: no cover - exercised in runtime envs
            raise ValueError(
                "TensorBoard logging is enabled but tensorboard dependency is missing."
            ) from exc

        log_dir.mkdir(parents=True, exist_ok=True)
        self.writer = SummaryWriter(log_dir=str(log_dir))

    def log_metrics(self, *, step: int, metrics: dict[str, float], prefix: str = "train") -> None:
        if not self.enabled or self.writer is None:
            return
        for key, value in metrics.items():
            self.writer.add_scalar(f"{prefix}/{key}", float(value), global_step=step)

    def close(self) -> None:
        if self.writer is not None:
            self.writer.close()
