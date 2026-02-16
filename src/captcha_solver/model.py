from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from captcha_solver.config import ModelConfig


class CaptchaCRNN(nn.Module):
    """
    CNN + BiLSTM 모델 (CTC 출력).

    Architecture:
        Conv2D(32) -> ReLU -> MaxPool(2x2)
        Conv2D(64) -> ReLU -> MaxPool(2x2)
        Reshape -> Linear(64) -> ReLU -> Dropout
        BiLSTM(128) -> BiLSTM(64)
        Linear(num_classes) -> log_softmax

    Input:  (N, 1, H, W)
    Output: (T, N, C) log-probabilities, T = W // 4
    """

    def __init__(self, config: ModelConfig | None = None) -> None:
        super().__init__()
        if config is None:
            config = ModelConfig()
        self.config = config

        # CNN (BN 제거 - 소규모 데이터셋에서 불안정)
        self.cnn = nn.Sequential(
            nn.Conv2d(config.num_channels, config.cnn_out_channels[0],
                      kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(config.cnn_out_channels[0], config.cnn_out_channels[1],
                      kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
        )

        cnn_output_height = config.img_height // 4
        rnn_input_size = cnn_output_height * config.cnn_out_channels[-1]

        # Bridge: feature dim -> dense_hidden
        self.bridge = nn.Sequential(
            nn.Linear(rnn_input_size, config.dense_hidden),
            nn.ReLU(inplace=True),
            nn.Dropout(config.dropout),
        )

        # BiLSTM
        self.rnn1 = nn.LSTM(
            input_size=config.dense_hidden,
            hidden_size=config.rnn_hidden_sizes[0],
            bidirectional=True,
            batch_first=False,
        )
        self.rnn2 = nn.LSTM(
            input_size=config.rnn_hidden_sizes[0] * 2,
            hidden_size=config.rnn_hidden_sizes[1],
            bidirectional=True,
            batch_first=False,
        )
        self.rnn_dropout = nn.Dropout(config.rnn_dropout)

        # Output
        self.output_proj = nn.Linear(
            config.rnn_hidden_sizes[-1] * 2,
            config.num_classes,
        )

        self._seq_len = config.img_width // 4

        # 가중치 초기화
        self._init_weights()

    def _init_weights(self) -> None:
        for name, param in self.named_parameters():
            if "weight_ih" in name:
                nn.init.xavier_uniform_(param)
            elif "weight_hh" in name:
                nn.init.orthogonal_(param)
            elif "bias" in name and "rnn" in name:
                # LSTM forget gate bias를 1로 초기화 (장기 기억 유지)
                n = param.size(0)
                param.data[n // 4 : n // 2].fill_(1.0)
            elif "weight" in name and param.dim() >= 2:
                nn.init.kaiming_normal_(param)

    @property
    def seq_len(self) -> int:
        """CTC 시퀀스 길이 T = img_width // 4."""
        return self._seq_len

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # CNN: (N, 1, H, W) -> (N, C, H//4, W//4)
        conv = self.cnn(x)

        # Reshape: width를 시퀀스 축으로 사용
        n, c, h, w = conv.size()
        conv = conv.permute(0, 3, 2, 1)  # (N, W', H', C)
        conv = conv.reshape(n, w, h * c)  # (N, T, features)

        # Bridge
        seq = self.bridge(conv)

        # BiLSTM: (T, N, features)
        seq = seq.permute(1, 0, 2)
        seq, _ = self.rnn1(seq)
        seq = self.rnn_dropout(seq)
        seq, _ = self.rnn2(seq)
        seq = self.rnn_dropout(seq)

        # Output: (T, N, num_classes)
        logits = self.output_proj(seq)
        return F.log_softmax(logits, dim=2)
