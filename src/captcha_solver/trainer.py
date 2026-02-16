from __future__ import annotations

import random
import time
from pathlib import Path
from typing import Callable

import numpy as np
import torch
import torch.nn as nn
from tqdm import tqdm
from torch.utils.data import DataLoader

from captcha_solver.codec import LabelCodec
from captcha_solver.config import ModelConfig, SolverConfig
from captcha_solver.ctc_decoder import greedy_decode
from captcha_solver.dataset import CaptchaDataset, collate_fn
from captcha_solver.model import CaptchaCRNN
from captcha_solver.transforms import augmented_transform, default_transform


class Trainer:
    """
    캡차 CRNN 모델 학습기.

    Usage:
        config = SolverConfig(epochs=50, batch_size=32)
        trainer = Trainer(config)
        trainer.fit(train_image_paths)
        trainer.save("model.pt")
    """

    def __init__(self, config: SolverConfig | None = None) -> None:
        self.config = config or SolverConfig()
        self.codec = LabelCodec(self.config.characters)
        self.device = self._resolve_device()

        model_config = ModelConfig(
            img_width=self.config.img_width,
            img_height=self.config.img_height,
            num_classes=self.codec.num_classes,
            cnn_out_channels=self.config.cnn_channels,
            rnn_hidden_sizes=self.config.rnn_hidden_sizes,
            dense_hidden=self.config.dense_hidden,
            dropout=self.config.dropout,
            rnn_dropout=self.config.rnn_dropout,
        )
        self.model = CaptchaCRNN(model_config).to(self.device)

        self.criterion = nn.CTCLoss(
            blank=self.codec.blank_index,
            reduction="mean",
            zero_infinity=True,
        )

        self.optimizer = torch.optim.Adadelta(
            self.model.parameters(), lr=self.config.learning_rate
        )
        self.scheduler = self._build_scheduler()

        self.best_val_loss = float("inf")
        self.epochs_without_improvement = 0
        self.history: list[dict[str, float]] = []

    def fit(
        self,
        image_paths: list[str] | None = None,
        progress_callback: Callable[[dict], None] | None = None,
    ) -> list[dict[str, float]]:
        """
        모델 학습.

        Args:
            image_paths: 캡차 이미지 경로 리스트. 파일명 stem이 라벨.
                         None이면 config.train_data_pattern으로 자동 탐색.
            progress_callback: 에폭마다 호출될 콜백 (메트릭 dict 전달).

        Returns:
            학습 히스토리 (에폭별 메트릭 리스트).
        """
        if image_paths is None:
            import glob
            image_paths = sorted(glob.glob(self.config.train_data_pattern))
            if not image_paths:
                raise FileNotFoundError(
                    f"'{self.config.train_data_pattern}' 패턴에 일치하는 이미지가 없습니다."
                )
            print(f"Found {len(image_paths)} images from '{self.config.train_data_pattern}'")

        if self.config.seed is not None:
            torch.manual_seed(self.config.seed)
            random.seed(self.config.seed)
            np.random.seed(self.config.seed)

        train_loader, val_loader = self._build_dataloaders(image_paths)

        epoch_bar = tqdm(
            range(1, self.config.epochs + 1),
            desc="Training",
            unit="epoch",
        )

        for epoch in epoch_bar:
            t0 = time.time()

            train_loss = self._train_epoch(train_loader, epoch_bar)
            val_loss, val_accuracy = self._validate_epoch(val_loader)

            elapsed = time.time() - t0

            if self.scheduler is not None:
                if isinstance(
                    self.scheduler,
                    torch.optim.lr_scheduler.ReduceLROnPlateau,
                ):
                    self.scheduler.step(val_loss)
                else:
                    self.scheduler.step()

            metrics = {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "val_accuracy": val_accuracy,
                "lr": self.optimizer.param_groups[0]["lr"],
                "elapsed_sec": elapsed,
            }
            self.history.append(metrics)

            epoch_bar.set_postfix(
                loss=f"{train_loss:.4f}",
                val_loss=f"{val_loss:.4f}",
                acc=f"{val_accuracy:.1%}",
            )

            if progress_callback:
                progress_callback(metrics)

            if val_loss < self.best_val_loss:
                self.best_val_loss = val_loss
                self.epochs_without_improvement = 0
                if self.config.save_best_only:
                    self._save_checkpoint("best.pt")
            else:
                self.epochs_without_improvement += 1

            if (
                self.config.early_stopping
                and self.epochs_without_improvement >= self.config.patience
            ):
                epoch_bar.write(f"Early stopping at epoch {epoch}")
                self._load_checkpoint("best.pt")
                break

        epoch_bar.close()
        return self.history

    def save(self, path: str | Path) -> None:
        """모델 전체 상태 저장 (모델 + 설정 + 코덱)."""
        torch.save(
            {
                "model_state_dict": self.model.state_dict(),
                "model_config": self.model.config,
                "solver_config": self.config,
                "codec_characters": self.codec.characters,
            },
            path,
        )

    def _train_epoch(self, loader: DataLoader, epoch_bar=None) -> float:
        self.model.train()
        total_loss = 0.0
        num_samples = 0

        batch_bar = tqdm(
            loader,
            desc="  Batches",
            unit="batch",
            leave=False,
        )

        for batch in batch_bar:
            images = batch["images"].to(self.device)
            labels = batch["labels"]
            label_lengths = batch["label_lengths"]

            log_probs = self.model(images)  # (T, N, C)
            T, N, C = log_probs.shape

            input_lengths = torch.full((N,), T, dtype=torch.long)
            targets_flat = torch.cat(
                [labels[i, : label_lengths[i]] for i in range(N)]
            )

            loss = self.criterion(
                log_probs, targets_flat, input_lengths, label_lengths
            )

            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=5.0)
            self.optimizer.step()

            total_loss += loss.item() * N
            num_samples += N
            batch_bar.set_postfix(loss=f"{total_loss / num_samples:.4f}")

        return total_loss / num_samples

    def _validate_epoch(self, loader: DataLoader) -> tuple[float, float]:
        self.model.eval()
        total_loss = 0.0
        correct = 0
        total = 0

        with torch.no_grad():
            for batch in loader:
                images = batch["images"].to(self.device)
                labels = batch["labels"]
                label_lengths = batch["label_lengths"]
                texts = batch["texts"]

                log_probs = self.model(images)
                T, N, C = log_probs.shape

                input_lengths = torch.full((N,), T, dtype=torch.long)
                targets_flat = torch.cat(
                    [labels[i, : label_lengths[i]] for i in range(N)]
                )

                loss = self.criterion(
                    log_probs, targets_flat, input_lengths, label_lengths
                )
                total_loss += loss.item() * N

                predictions = greedy_decode(log_probs.cpu(), self.codec)
                for pred, target in zip(predictions, texts):
                    if pred == target:
                        correct += 1
                    total += 1

        avg_loss = total_loss / total if total > 0 else 0.0
        accuracy = correct / total if total > 0 else 0.0
        return avg_loss, accuracy

    def _build_dataloaders(
        self, image_paths: list[str]
    ) -> tuple[DataLoader, DataLoader]:
        # 경로 셔플 후 분할
        paths = list(image_paths)
        if self.config.seed is not None:
            rng = random.Random(self.config.seed)
            rng.shuffle(paths)
        else:
            random.shuffle(paths)

        split = int(len(paths) * self.config.train_split)
        train_paths = paths[:split]
        val_paths = paths[split:]

        train_transform = (
            augmented_transform(self.config.img_height, self.config.img_width)
            if self.config.augment
            else default_transform(self.config.img_height, self.config.img_width)
        )
        val_transform = default_transform(
            self.config.img_height, self.config.img_width
        )

        train_dataset = CaptchaDataset(
            train_paths,
            self.codec,
            self.config.img_width,
            self.config.img_height,
            transform=train_transform,
        )
        val_dataset = CaptchaDataset(
            val_paths,
            self.codec,
            self.config.img_width,
            self.config.img_height,
            transform=val_transform,
        )

        train_loader = DataLoader(
            train_dataset,
            batch_size=self.config.batch_size,
            shuffle=True,
            num_workers=self.config.num_workers,
            collate_fn=collate_fn,
            pin_memory=(self.device.type == "cuda"),
        )
        val_loader = DataLoader(
            val_dataset,
            batch_size=self.config.batch_size,
            shuffle=False,
            num_workers=self.config.num_workers,
            collate_fn=collate_fn,
            pin_memory=(self.device.type == "cuda"),
        )
        return train_loader, val_loader

    def _resolve_device(self) -> torch.device:
        if self.config.device == "auto":
            if torch.cuda.is_available():
                return torch.device("cuda")
            if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                return torch.device("mps")
            return torch.device("cpu")
        return torch.device(self.config.device)

    def _build_scheduler(self):
        if self.config.scheduler == "reduce_on_plateau":
            return torch.optim.lr_scheduler.ReduceLROnPlateau(
                self.optimizer,
                mode="min",
                factor=self.config.scheduler_factor,
                patience=self.config.scheduler_patience,
            )
        if self.config.scheduler == "cosine":
            return torch.optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer, T_max=self.config.epochs
            )
        return None

    def _save_checkpoint(self, filename: str) -> None:
        path = Path(self.config.checkpoint_dir)
        path.mkdir(parents=True, exist_ok=True)
        self.save(path / filename)

    def _load_checkpoint(self, filename: str) -> None:
        path = Path(self.config.checkpoint_dir) / filename
        if path.exists():
            checkpoint = torch.load(
                path, map_location=self.device, weights_only=False
            )
            self.model.load_state_dict(checkpoint["model_state_dict"])
