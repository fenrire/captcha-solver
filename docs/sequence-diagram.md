# 시퀀스 다이어그램

캡차 솔버의 학습과 추론 과정을 시간 순서대로 보여줍니다.

## 1. 학습 과정 (Training)

```mermaid
sequenceDiagram
    actor User as 사용자
    participant Config as SolverConfig
    participant T as Trainer
    participant DS as CaptchaDataset
    participant M as CaptchaCRNN
    participant CTC as CTCLoss

    User->>Config: 설정 생성 (epochs, batch_size, train_data_pattern 등)
    User->>T: Trainer(config) 생성

    Note over T: 내부에서 자동으로<br/>모델, Adadelta 옵티마이저, 코덱 생성

    alt 이미지 경로 직접 전달
        User->>T: fit(image_paths)
    else config에서 자동 탐색
        User->>T: fit()
        T-->>T: config.train_data_pattern으로<br/>glob 자동 탐색
    end

    T->>DS: 이미지 경로 목록 전달
    DS-->>DS: 파일명에서 라벨 추출<br/>"839204.png" → "839204"<br/>"00922_1.png" → "00922"
    DS-->>T: train/val 데이터셋 분리 (90/10)

    loop 매 Epoch 반복 (tqdm 진행 바 표시)
        loop 매 Batch 반복 (tqdm 진행 바 표시)
            DS->>M: 이미지 배치 전달
            M-->>M: CNN → BiLSTM → 문자 확률 예측
            M->>CTC: 예측값 + 정답 라벨
            CTC-->>T: 손실값 (얼마나 틀렸는지)
            T-->>M: 가중치 업데이트 (역전파 + gradient clipping)
        end
        T-->>T: 검증 데이터로 정확도 측정
        alt val_loss 개선됨
            T-->>T: 최고 모델 저장 (best.pt)
        else patience 초과
            T-->>T: 학습 중단 (Early Stopping)
        end
    end

    T-->>User: 학습 히스토리 반환

    User->>T: save("model.pt")
    Note over T: 모델 가중치 + 설정 + 코덱<br/>모두 하나의 파일에 저장
```

## 2. 추론 과정 (Prediction)

```mermaid
sequenceDiagram
    actor User as 사용자
    participant P as Predictor
    participant M as CaptchaCRNN
    participant D as CTC Decoder

    User->>P: from_checkpoint("model.pt")
    Note over P: 파일에서 모델 + 설정 + 코덱<br/>자동 복원 (별도 설정 불필요)

    User->>P: predict("captcha.png")

    P-->>P: 이미지 로드 (PNG/JPG/...)
    P-->>P: 전처리 (흑백 → 리사이즈 → 텐서)
    P->>M: 전처리된 이미지 전달
    M-->>M: CNN으로 특징 추출
    M-->>M: BiLSTM으로 문자 순서 파악
    M->>D: 각 위치별 문자 확률
    D-->>D: Greedy 디코딩<br/>(가장 높은 확률 문자 선택<br/>→ 중복 제거 → blank 제거)
    D->>P: "839204"

    P-->>User: "839204" 반환
```

## 3. bytes 입력 추론 (웹 앱에서 사용)

```mermaid
sequenceDiagram
    actor App as 웹 앱 / 봇
    participant P as Predictor

    App->>App: HTTP로 캡차 이미지 다운로드
    App->>P: predict(image_bytes)
    Note over P: bytes → PIL Image 변환<br/>이후 과정은 파일 경로와 동일
    P-->>App: "839204"
```

## 핵심 포인트

### 학습할 때
```
이미지 파일들 → Trainer.fit() → model.pt 저장
```
- 이미지 파일명이 곧 정답 라벨 (`839204.png` = 정답 "839204")
- 중복 파일명은 `_` 뒤의 접미사를 무시 (`00922_1.png` = 정답 "00922")
- `fit()`에 경로를 안 넘기면 `config.train_data_pattern`에서 자동 탐색
- 자동으로 90%는 학습, 10%는 검증에 사용
- Early Stopping: 검증 성능이 안 올라가면 자동 중단 + best weight 복원
- tqdm 진행 바로 학습 진행 상황 실시간 확인

### 예측할 때
```
model.pt 로드 → Predictor.predict(이미지) → 텍스트
```
- `model.pt` 하나만 있으면 됨 (설정 파일 따로 필요 없음)
- 파일 경로 또는 bytes 둘 다 가능
