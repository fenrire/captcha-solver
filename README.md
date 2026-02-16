# captcha-solver

PyTorch 기반 캡차 인식 라이브러리 (CNN + BiLSTM + CTC).

[CaptchaCracker](https://github.com/WooilJeong/CaptchaCracker/)의 TensorFlow 호환성 문제를 해결하고 기능을 개선한 프로젝트.

## 설치

```bash
pip install captcha-solver
```

개발 모드:
```bash
git clone https://github.com/yourusername/captcha-solver.git
cd captcha-solver
pip install -e ".[dev]"
```

## 사용법

### 학습

캡차 이미지의 파일명이 라벨이 됩니다 (예: `839204.png` → 라벨 "839204").

```python
import glob
from captcha_solver import Trainer, SolverConfig

config = SolverConfig(
    epochs=50,
    batch_size=32,
    augment=True,       # 데이터 증강 활성화
    device="auto",      # GPU 자동 감지
)

trainer = Trainer(config)
trainer.fit(glob.glob("data/train/*.png"))
trainer.save("model.pt")
```

### 추론

```python
from captcha_solver import Predictor

predictor = Predictor.from_checkpoint("model.pt")

# 파일 경로
text = predictor.predict("captcha.png")

# bytes 입력 (웹 애플리케이션용)
with open("captcha.png", "rb") as f:
    text = predictor.predict(f.read())

# 배치 예측
texts = predictor.predict_batch(["img1.png", "img2.png", "img3.jpg"])
```

## CaptchaCracker 대비 개선사항

| 항목 | CaptchaCracker | captcha-solver |
|------|---------------|----------------|
| 프레임워크 | TensorFlow 2.5.0 고정 | PyTorch >=2.0 |
| 패키징 | setup.py (의존성 누락) | pyproject.toml |
| 이미지 포맷 | PNG만 | PNG/JPG/BMP/WebP 등 |
| 모델 저장 | weights.h5만 | 모델+설정+코덱 통합 저장 |
| 배치 크기 | 16 하드코딩 | 설정 가능 |
| 데이터 증강 | 없음 | 옵션 제공 |
| CTC 디코딩 | greedy만 | greedy + beam search |
| 디바이스 | CPU/GPU | CPU/CUDA/MPS 자동 감지 |
| Early stopping | 기본 | best weight 자동 복원 |
| LR 스케줄러 | 없음 | ReduceOnPlateau/Cosine |

## 설정

`SolverConfig`로 모든 하이퍼파라미터를 제어합니다:

```python
from captcha_solver import SolverConfig

config = SolverConfig(
    img_width=200,          # 이미지 너비
    img_height=50,          # 이미지 높이
    characters="0123456789", # 인식할 문자
    batch_size=32,
    learning_rate=1e-3,
    epochs=100,
    early_stopping=True,
    patience=10,
    augment=False,
    scheduler="reduce_on_plateau",  # "cosine" | "none"
    device="auto",          # "cpu" | "cuda" | "mps"
)
```

## 라이선스

MIT License
