"""Run with:  python test_core.py   (or: pytest)"""
import numpy as np
from cope_core import (decode_p_frame, encode_p_frame, fuse_p_frames, token_budget,
                       token_stream)


def moving_square(frames=9, size=64):
    """A textured square sliding over a textured background that slowly brightens."""
    rng = np.random.default_rng(0)
    back, square = rng.integers(0, 120, (size, size)), rng.integers(120, 250, (16, 16))
    video = []
    for t in range(frames):
        f = back + t
        f[20 + t:36 + t, 8 + 3 * t:24 + 3 * t] = square
        video.append(f)
    return video


def test_numbers_we_quote():
    assert 196 + 7 * 8 == 252 == sum(n for *_, n in token_stream(8))
    b = token_budget(64)
    assert (b["standard"], b["cope"]) == (12544, 2016)             # 84% fewer
    assert token_budget(64, keyframes=2)["cope"] == 3520
    assert token_budget(64, keyframes=4)["cope"] == 6528
    b = token_budget(3600)
    assert (b["standard"], b["dense"], b["cope"]) == (12544, 705600, 16128)
    b = token_budget(6)
    assert (b["standard"], b["cope"]) == (1176, 236)
    assert token_budget(480)["cope"] == 15120                      # s = 30
    assert token_budget(480, s=1)["cope"] == 126480                # s = 1 floods a 32K window


def test_decoding_is_exact():
    video = moving_square()
    for prev, cur in zip(video, video[1:]):
        assert np.array_equal(decode_p_frame(prev, *encode_p_frame(prev, cur)), cur)


def test_one_fused_p_frame_equals_many_steps():
    video = moving_square()
    steps = [encode_p_frame(a, b) for a, b in zip(video, video[1:])]
    tau, delta = fuse_p_frames([t for t, _ in steps], [d for _, d in steps])
    assert np.array_equal(decode_p_frame(video[0], tau, delta), video[-1])


def test_skipping_p_frames_breaks_the_video():
    """Why fusion is needed: the last P-frame alone cannot rebuild the last frame."""
    video = moving_square()
    last = encode_p_frame(video[-2], video[-1])
    assert not np.array_equal(decode_p_frame(video[0], *last), video[-1])


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("passed:", name)
