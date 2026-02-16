from __future__ import annotations

from dataclasses import dataclass


@dataclass
class ModelConfig:
    """CAPTCHA CRNN 모델 아키텍처 설정."""

    img_width: int = 150
    img_height: int = 35
    num_channels: int = 1
    num_classes: int = 11  # 10 digits + CTC blank
    cnn_out_channels: tuple[int, ...] = (32, 64)
    rnn_hidden_sizes: tuple[int, ...] = (128, 64)
    dense_hidden: int = 64
    dropout: float = 0.2
    rnn_dropout: float = 0.25


@dataclass
class SolverConfig:
    """캡차 솔버 전체 설정."""

    # 이미지 크기
    img_width: int = 150
    img_height: int = 35

    # 인식할 문자
    characters: str = "0123456789"

    # 학습 하이퍼파라미터
    batch_size: int = 32
    learning_rate: float = 1.0  # Adadelta 기본값
    epochs: int = 100
    train_split: float = 0.9

    # Early stopping
    early_stopping: bool = True
    patience: int = 10

    # 학습 데이터 경로 (glob 패턴)
    train_data_pattern: str = "data/train/*.png"


    # 데이터 증강
    augment: bool = False

    # LR 스케줄러: "reduce_on_plateau" | "cosine" | "none"
    scheduler: str = "reduce_on_plateau"
    scheduler_patience: int = 5
    scheduler_factor: float = 0.5

    # 모델 아키텍처
    cnn_channels: tuple[int, ...] = (32, 64)
    rnn_hidden_sizes: tuple[int, ...] = (128, 64)
    dense_hidden: int = 64
    dropout: float = 0.2
    rnn_dropout: float = 0.25

    # 디바이스: "auto" | "cpu" | "cuda" | "mps"
    device: str = "auto"

    # 체크포인트
    checkpoint_dir: str = "./checkpoints"
    save_best_only: bool = True

    # DataLoader
    num_workers: int = 0
    seed: int | None = 42
