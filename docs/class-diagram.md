# 클래스 다이어그램

캡차 솔버 패키지의 전체 클래스 구조입니다.

## 전체 패키지 구조

```mermaid
classDiagram
    direction TB

    class SolverConfig {
        <<dataclass>>
        +img_width: int = 150
        +img_height: int = 35
        +characters: str = "0123456789"
        +batch_size: int = 32
        +learning_rate: float = 1.0
        +epochs: int = 100
        +early_stopping: bool = True
        +patience: int = 10
        +augment: bool = False
        +scheduler: str = "reduce_on_plateau"
        +train_data_pattern: str = "data/train/*.png"
        +device: str = "auto"
    }

    class ModelConfig {
        <<dataclass>>
        +img_width: int = 150
        +img_height: int = 35
        +num_classes: int = 11
        +cnn_out_channels: (32, 64)
        +rnn_hidden_sizes: (128, 64)
        +dense_hidden: int = 64
        +dropout: float = 0.2
    }

    class LabelCodec {
        +characters: list[str]
        +blank_index: int
        +num_classes: int
        +encode(text: str) list[int]
        +decode(indices: list[int]) str
    }

    class CaptchaCRNN {
        <<nn.Module>>
        +config: ModelConfig
        +cnn: Sequential
        +bridge: Sequential
        +rnn1: LSTM
        +rnn2: LSTM
        +output_proj: Linear
        +seq_len: int
        +forward(x: Tensor) Tensor
        -_init_weights() void
    }

    class CaptchaDataset {
        <<Dataset>>
        +image_paths: list[Path]
        +codec: LabelCodec
        +transform: Compose
        +__getitem__(idx) dict
        +__len__() int
    }

    class Trainer {
        +config: SolverConfig
        +codec: LabelCodec
        +model: CaptchaCRNN
        +optimizer: Adadelta
        +criterion: CTCLoss
        +history: list[dict]
        +fit(image_paths?) list[dict]
        +save(path: str)
    }

    class Predictor {
        +model: CaptchaCRNN
        +codec: LabelCodec
        +transform: Compose
        +from_checkpoint(path)$ Predictor
        +predict(image) str
        +predict_batch(images) list[str]
    }

    %% 관계
    Trainer --> SolverConfig : 설정 참조
    Trainer --> ModelConfig : 내부 생성
    Trainer --> CaptchaCRNN : 모델 생성/학습
    Trainer --> LabelCodec : 라벨 변환
    Trainer --> CaptchaDataset : 데이터 로딩
    Trainer ..> Predictor : save()로 저장 → from_checkpoint()로 로드

    Predictor --> CaptchaCRNN : 모델로 추론
    Predictor --> LabelCodec : 결과 디코딩

    CaptchaCRNN --> ModelConfig : 아키텍처 설정
    CaptchaDataset --> LabelCodec : 라벨 인코딩
```

## 클래스별 역할 요약

| 클래스 | 파일 | 한줄 설명 |
|--------|------|-----------|
| `SolverConfig` | config.py | 학습에 필요한 모든 설정값을 모아둔 곳 |
| `ModelConfig` | config.py | 신경망 구조(레이어 크기 등)를 정의하는 설정 |
| `LabelCodec` | codec.py | 문자("0"~"9")를 숫자(0~9)로 변환하고 역변환 |
| `CaptchaCRNN` | model.py | 실제 신경망. 이미지를 받아서 문자를 예측 (가중치 자동 초기화) |
| `CaptchaDataset` | dataset.py | 이미지 파일들을 PyTorch가 읽을 수 있는 형태로 변환 |
| `Trainer` | trainer.py | 모델을 학습시키는 전체 과정을 관리 (Adadelta 옵티마이저, tqdm 진행 바) |
| `Predictor` | predictor.py | 학습된 모델로 새 캡차를 인식 |

## 사용자가 직접 다루는 클래스

일반적으로 **3개만** 알면 됩니다:

```
SolverConfig  →  설정을 만들고
Trainer       →  학습을 시키고
Predictor     →  예측을 한다
```

나머지(`ModelConfig`, `LabelCodec`, `CaptchaCRNN`, `CaptchaDataset`)는 내부적으로 자동 사용됩니다.
