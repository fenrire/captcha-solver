from __future__ import annotations


class LabelCodec:
    """
    문자열 라벨을 정수 시퀀스로 인코딩/디코딩.

    CTC blank 토큰은 항상 마지막 인덱스 (= len(characters)).
    torch.nn.CTCLoss(blank=len(characters)) 규칙과 일치.
    """

    def __init__(self, characters: str = "0123456789") -> None:
        self.characters = sorted(set(characters))
        self.blank_index = len(self.characters)
        self.num_classes = len(self.characters) + 1
        self._char_to_idx: dict[str, int] = {
            ch: i for i, ch in enumerate(self.characters)
        }
        self._idx_to_char: dict[int, str] = {
            i: ch for ch, i in self._char_to_idx.items()
        }

    def encode(self, text: str) -> list[int]:
        """라벨 문자열을 정수 인덱스 리스트로 변환."""
        return [self._char_to_idx[ch] for ch in text]

    def decode(self, indices: list[int]) -> str:
        """정수 인덱스 리스트를 문자열로 복원 (CTC 축약 없음)."""
        return "".join(
            self._idx_to_char[idx]
            for idx in indices
            if idx != self.blank_index
        )

    def __len__(self) -> int:
        return self.num_classes
