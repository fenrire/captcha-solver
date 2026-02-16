from __future__ import annotations

from torchvision import transforms as T


def default_transform(img_height: int = 50, img_width: int = 200) -> T.Compose:
    """기본 전처리 (증강 없음)."""
    return T.Compose([
        T.Grayscale(num_output_channels=1),
        T.Resize((img_height, img_width)),
        T.ToTensor(),
    ])


def augmented_transform(img_height: int = 50, img_width: int = 200) -> T.Compose:
    """학습용 데이터 증강 포함 전처리."""
    return T.Compose([
        T.Grayscale(num_output_channels=1),
        T.Resize((img_height, img_width)),
        T.RandomAffine(
            degrees=3,
            translate=(0.05, 0.05),
            scale=(0.95, 1.05),
            fill=255,
        ),
        T.RandomPerspective(distortion_scale=0.1, p=0.3, fill=255),
        T.GaussianBlur(kernel_size=3, sigma=(0.1, 1.0)),
        T.RandomAdjustSharpness(sharpness_factor=2, p=0.3),
        T.ToTensor(),
        T.RandomErasing(p=0.1, scale=(0.01, 0.05), ratio=(0.3, 3.3)),
    ])
