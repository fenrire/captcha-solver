from __future__ import annotations

import io
from pathlib import Path
from typing import Sequence

import torch
from PIL import Image
from torchvision import transforms as T

from captcha_solver.codec import LabelCodec
from captcha_solver.ctc_decoder import beam_search_decode, greedy_decode
from captcha_solver.model import CaptchaCRNN, ModelConfig


class Predictor:
    """
    캡차 인식 추론 API.

    Usage:
        predictor = Predictor.from_checkpoint("model.pt")
        text = predictor.predict("captcha.png")
        texts = predictor.predict_batch(["img1.png", "img2.jpg"])
        text = predictor.predict(image_bytes)
    """

    def __init__(
        self,
        model: CaptchaCRNN,
        codec: LabelCodec,
        img_width: int = 200,
        img_height: int = 50,
        device: torch.device | None = None,
    ) -> None:
        self.model = model
        self.codec = codec
        self.img_width = img_width
        self.img_height = img_height
        self.device = device or torch.device("cpu")
        self.model.to(self.device)
        self.model.eval()

        self.transform = T.Compose([
            T.Grayscale(num_output_channels=1),
            T.Resize((img_height, img_width)),
            T.ToTensor(),
        ])

    @classmethod
    def from_checkpoint(
        cls,
        path: str | Path,
        device: str = "auto",
    ) -> Predictor:
        """
        체크포인트에서 Predictor 생성.

        체크포인트에 모델 가중치 + 설정 + 코덱이 모두 포함되어 있으므로
        추가 파라미터 불필요.
        """
        resolved_device = cls._resolve_device(device)
        checkpoint = torch.load(
            path, map_location=resolved_device, weights_only=False
        )

        model_config: ModelConfig = checkpoint["model_config"]
        codec = LabelCodec(checkpoint["codec_characters"])
        solver_config = checkpoint["solver_config"]

        model = CaptchaCRNN(model_config)
        model.load_state_dict(checkpoint["model_state_dict"])

        return cls(
            model=model,
            codec=codec,
            img_width=solver_config.img_width,
            img_height=solver_config.img_height,
            device=resolved_device,
        )

    def predict(
        self,
        image: str | Path | bytes,
        use_beam_search: bool = False,
        beam_width: int = 10,
    ) -> str:
        """
        단일 캡차 이미지 인식.

        Args:
            image: 파일 경로 (str/Path) 또는 이미지 bytes.
            use_beam_search: beam search 디코딩 사용 여부.
            beam_width: beam search 폭.

        Returns:
            인식된 문자열.
        """
        tensor = self._load_image(image).unsqueeze(0).to(self.device)

        with torch.no_grad():
            log_probs = self.model(tensor)

        if use_beam_search:
            return beam_search_decode(log_probs.cpu(), self.codec, beam_width)[0]
        return greedy_decode(log_probs.cpu(), self.codec)[0]

    def predict_batch(
        self,
        images: Sequence[str | Path | bytes],
        batch_size: int = 32,
        use_beam_search: bool = False,
        beam_width: int = 10,
    ) -> list[str]:
        """
        여러 캡차 이미지 일괄 인식.

        Args:
            images: 파일 경로 또는 bytes 리스트.
            batch_size: 배치 크기.
            use_beam_search: beam search 디코딩 사용 여부.
            beam_width: beam search 폭.

        Returns:
            인식된 문자열 리스트 (입력 순서 유지).
        """
        results: list[str] = []

        for i in range(0, len(images), batch_size):
            batch_images = images[i : i + batch_size]
            tensors = torch.stack(
                [self._load_image(img) for img in batch_images]
            ).to(self.device)

            with torch.no_grad():
                log_probs = self.model(tensors)

            if use_beam_search:
                decoded = beam_search_decode(
                    log_probs.cpu(), self.codec, beam_width
                )
            else:
                decoded = greedy_decode(log_probs.cpu(), self.codec)
            results.extend(decoded)

        return results

    def _load_image(self, image: str | Path | bytes) -> torch.Tensor:
        """경로 또는 bytes에서 이미지를 로드하고 전처리."""
        if isinstance(image, bytes):
            pil_image = Image.open(io.BytesIO(image)).convert("RGB")
        else:
            pil_image = Image.open(image).convert("RGB")
        return self.transform(pil_image)

    @staticmethod
    def _resolve_device(device: str) -> torch.device:
        if device == "auto":
            if torch.cuda.is_available():
                return torch.device("cuda")
            if (
                hasattr(torch.backends, "mps")
                and torch.backends.mps.is_available()
            ):
                return torch.device("mps")
            return torch.device("cpu")
        return torch.device(device)
