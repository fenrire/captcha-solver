from __future__ import annotations

from pathlib import Path
from typing import Sequence

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms as T

from captcha_solver.codec import LabelCodec


class CaptchaDataset(Dataset):
    """
    캡차 이미지 PyTorch Dataset.

    라벨은 파일명(확장자 제외)에서 추출.
    예: "839204.png" → 라벨 "839204"

    PNG, JPG, BMP, WebP 등 PIL 지원 포맷 모두 사용 가능.
    """

    def __init__(
        self,
        image_paths: Sequence[str | Path],
        codec: LabelCodec,
        img_width: int = 150,
        img_height: int = 35,
        transform: T.Compose | None = None,
    ) -> None:
        self.image_paths = [Path(p) for p in image_paths]
        self.codec = codec
        self.img_width = img_width
        self.img_height = img_height
        self.transform = transform or T.Compose([
            T.Grayscale(num_output_channels=1),
            T.Resize((img_height, img_width)),
            T.ToTensor(),
        ])

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor | str]:
        path = self.image_paths[idx]
        image = Image.open(path).convert("RGB")
        image = self.transform(image)

        # "00922_1.png" → "00922" (중복 방지 접미사 제거)
        label_text = path.stem.split("_")[0]
        label_encoded = self.codec.encode(label_text)
        label_tensor = torch.tensor(label_encoded, dtype=torch.long)

        return {
            "image": image,
            "label": label_tensor,
            "label_length": torch.tensor(len(label_encoded), dtype=torch.long),
            "text": label_text,
        }


def collate_fn(batch: list[dict]) -> dict[str, torch.Tensor | list[str]]:
    """배치 내 라벨 길이가 다를 수 있으므로 패딩 처리."""
    images = torch.stack([item["image"] for item in batch])
    label_lengths = torch.stack([item["label_length"] for item in batch])
    max_label_len = label_lengths.max().item()

    padded_labels = torch.zeros(len(batch), max_label_len, dtype=torch.long)
    for i, item in enumerate(batch):
        length = item["label_length"].item()
        padded_labels[i, :length] = item["label"]

    texts = [item["text"] for item in batch]

    return {
        "images": images,
        "labels": padded_labels,
        "label_lengths": label_lengths,
        "texts": texts,
    }
