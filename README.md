# captcha-solver

PyTorch 기반 캡차 인식 라이브러리 (CNN + BiLSTM + CTC).

[CaptchaCracker](https://github.com/WooilJeong/CaptchaCracker/)의 TensorFlow 호환성 문제를 해결하고 기능을 개선한 프로젝트.

## 설치

```bash
pip install captcha-solver
```

개발 모드:
```bash
git clone https://github.com/fenrire/captcha-solver.git
cd captcha-solver
pip install -e ".[dev]"
```

## 사용법

### 학습

캡차 이미지의 파일명이 라벨이 됩니다 (예: `839204.png` → 라벨 "839204").
중복 파일명의 경우 `_` 뒤의 접미사는 무시됩니다 (예: `00922_1.png` → 라벨 "00922").

```python
from captcha_solver import Trainer, SolverConfig

config = SolverConfig(
    img_width=150,          # 이미지 너비
    img_height=35,          # 이미지 높이
    epochs=100,
    batch_size=32,
    train_data_pattern="data/train/*.png",  # 학습 이미지 경로 (glob 패턴)
)

trainer = Trainer(config)
trainer.fit()               # config의 train_data_pattern에서 자동 로드
trainer.save("model.pt")
```

직접 이미지 경로를 전달할 수도 있습니다:

```python
import glob
trainer.fit(glob.glob("data/train/*.png"))
```

학습 중에는 tqdm 진행 바로 진행 상황을 확인할 수 있습니다.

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
| 옵티마이저 | Adam (CTC blank collapse 문제) | Adadelta (CTC 학습에 안정적) |
| 패키징 | setup.py (의존성 누락) | pyproject.toml |
| 이미지 포맷 | PNG만 | PNG/JPG/BMP/WebP 등 |
| 모델 저장 | weights.h5만 | 모델+설정+코덱 통합 저장 |
| 배치 크기 | 16 하드코딩 | 설정 가능 |
| 데이터 증강 | 없음 | 옵션 제공 |
| CTC 디코딩 | greedy만 | greedy + beam search |
| 디바이스 | CPU/GPU | CPU/CUDA/MPS 자동 감지 |
| Early stopping | 기본 | best weight 자동 복원 |
| LR 스케줄러 | 없음 | ReduceOnPlateau / Cosine |
| 진행 표시 | 없음 | tqdm 진행 바 |
| 가중치 초기화 | 기본 | Orthogonal (LSTM) + Kaiming (CNN) |

## 설정

`SolverConfig`로 모든 하이퍼파라미터를 제어합니다:

```python
from captcha_solver import SolverConfig

config = SolverConfig(
    img_width=150,          # 이미지 너비
    img_height=35,          # 이미지 높이
    characters="0123456789", # 인식할 문자
    batch_size=32,
    learning_rate=1.0,       # Adadelta 기본값
    epochs=100,
    early_stopping=True,
    patience=10,
    augment=False,
    scheduler="reduce_on_plateau",  # "cosine" | "none"
    train_data_pattern="data/train/*.png",  # 학습 이미지 경로 패턴
    device="auto",          # "cpu" | "cuda" | "mps"
)
```

## 문서

- [아키텍처 가이드](docs/architecture.md) - CNN → BiLSTM → CTC 동작 원리
- [클래스 다이어그램](docs/class-diagram.md) - 패키지 구조
- [시퀀스 다이어그램](docs/sequence-diagram.md) - 학습/추론 흐름

## 라이선스

MIT License
