from __future__ import annotations

import torch

from captcha_solver.codec import LabelCodec


def greedy_decode(log_probs: torch.Tensor, codec: LabelCodec) -> list[str]:
    """
    Greedy (best-path) CTC 디코딩.

    Args:
        log_probs: (T, N, C) 모델 출력 log-probabilities.
        codec: 인덱스→문자 변환용 코덱.

    Returns:
        N개의 디코딩된 문자열 리스트.
    """
    # (T, N, C) -> (N, T)
    argmaxes = log_probs.argmax(dim=2).permute(1, 0)

    results: list[str] = []
    for sequence in argmaxes:
        collapsed: list[int] = []
        prev = -1
        for idx in sequence.tolist():
            if idx != prev:
                if idx != codec.blank_index:
                    collapsed.append(idx)
            prev = idx
        results.append(codec.decode(collapsed))
    return results


def beam_search_decode(
    log_probs: torch.Tensor,
    codec: LabelCodec,
    beam_width: int = 10,
) -> list[str]:
    """
    Beam search CTC 디코딩.

    torchaudio가 있으면 최적화된 디코더 사용, 없으면 pure Python fallback.
    """
    try:
        from torchaudio.models.decoder import ctc_decoder

        tokens = codec.characters + [""]
        decoder = ctc_decoder(
            lexicon=None,
            tokens=tokens,
            blank_token="",
            beam_size=beam_width,
        )
        emissions = log_probs.permute(1, 0, 2)  # (N, T, C)
        hypotheses = decoder(emissions)
        return [
            codec.decode(hyp[0].tokens.tolist()) for hyp in hypotheses
        ]
    except ImportError:
        return _prefix_beam_search(log_probs, codec, beam_width)


def _prefix_beam_search(
    log_probs: torch.Tensor,
    codec: LabelCodec,
    beam_width: int,
) -> list[str]:
    """Pure Python prefix beam search (torchaudio 없을 때 fallback)."""
    probs = log_probs.exp()  # (T, N, C)
    T, N, C = probs.shape
    results: list[str] = []

    for n in range(N):
        beams: dict[tuple[int, ...], tuple[float, float]] = {(): (1.0, 0.0)}

        for t in range(T):
            new_beams: dict[tuple[int, ...], tuple[float, float]] = {}

            for prefix, (pb, pnb) in beams.items():
                for c in range(C):
                    p = probs[t, n, c].item()

                    if c == codec.blank_index:
                        key = prefix
                        old = new_beams.get(key, (0.0, 0.0))
                        new_beams[key] = (old[0] + (pb + pnb) * p, old[1])
                    else:
                        if prefix and prefix[-1] == c:
                            key = prefix
                            old = new_beams.get(key, (0.0, 0.0))
                            new_beams[key] = (old[0], old[1] + pnb * p)
                            key2 = prefix + (c,)
                            old2 = new_beams.get(key2, (0.0, 0.0))
                            new_beams[key2] = (old2[0], old2[1] + pb * p)
                        else:
                            key = prefix + (c,)
                            old = new_beams.get(key, (0.0, 0.0))
                            new_beams[key] = (
                                old[0],
                                old[1] + (pb + pnb) * p,
                            )

            sorted_beams = sorted(
                new_beams.items(), key=lambda x: sum(x[1]), reverse=True
            )[:beam_width]
            beams = dict(sorted_beams)

        best = max(beams.items(), key=lambda x: sum(x[1]))[0]
        results.append(codec.decode(list(best)))

    return results
