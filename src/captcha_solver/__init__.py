"""
captcha-solver: PyTorch 기반 캡차 인식 (CNN+BiLSTM+CTC).

Quick start:
    # 학습
    from captcha_solver import Trainer, SolverConfig
    import glob
    config = SolverConfig(epochs=50)
    trainer = Trainer(config)
    trainer.fit(glob.glob("data/train/*.png"))
    trainer.save("model.pt")

    # 추론
    from captcha_solver import Predictor
    predictor = Predictor.from_checkpoint("model.pt")
    text = predictor.predict("captcha.png")
"""

import os as _os

# MPS에서 CTC loss 미지원 → torch import 전에 fallback 활성화
_os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

from captcha_solver._version import __version__
from captcha_solver.codec import LabelCodec
from captcha_solver.config import ModelConfig, SolverConfig
from captcha_solver.dataset import CaptchaDataset
from captcha_solver.model import CaptchaCRNN
from captcha_solver.predictor import Predictor
from captcha_solver.trainer import Trainer

__all__ = [
    "__version__",
    "CaptchaCRNN",
    "CaptchaDataset",
    "LabelCodec",
    "ModelConfig",
    "Predictor",
    "SolverConfig",
    "Trainer",
]
