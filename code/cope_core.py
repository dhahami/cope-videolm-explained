"""The codec half of CoPE-VideoLM, in plain NumPy.

Three ideas, each small enough to read in one sitting:

1. token_budget   how many tokens a video costs with each method
2. decode_p_frame how a codec rebuilds a frame from motion vectors + residual (paper, Eq. 1)
3. fuse_p_frames  how s P-frames become ONE, so CoPE can sample once per second

This is our own teaching code. The authors have not released theirs (as far as we
could find, December 2026), so where the paper leaves a detail open we say so.
"""
import numpy as np

M = 196          # tokens per I-frame (full image through the vision encoder)
N = 8            # tokens per P-frame (4 motion + 4 residual)
FPS = 30
GOP = 240        # frames per group of pictures: 8 seconds at 30 FPS
MAX_GOPS = 64    # longer videos: 64 groups are sampled uniformly


# ---------------------------------------------------------------- 1. token budget
def token_budget(seconds, keyframes=1, s=30, frame_cap=64):
    """Tokens for one video. Counts visual tokens only (no newline tokens).

    standard: at most `frame_cap` full frames, however long the video is
    dense:    one full frame per second, no cap
    cope:     per 8-second group, `keyframes` full frames; every other slot is a
              P-frame that stands for `s` fused frames
    """
    slots = int(np.ceil(seconds * FPS / s))            # sampled moments
    per_gop = GOP // s                                 # 8 slots when s = 30
    gops = min(int(np.ceil(slots / per_gop)), MAX_GOPS)
    i_frames = p_frames = 0
    for g in range(gops):
        here = per_gop if slots > per_gop * MAX_GOPS else min(per_gop, slots - g * per_gop)
        k = min(keyframes, here)
        i_frames += k
        p_frames += here - k
    full_seconds = int(np.ceil(seconds))
    return {
        "standard": min(frame_cap, full_seconds) * M,
        "dense": full_seconds * M,
        "cope": i_frames * M + p_frames * N,
    }


# ---------------------------------------------------------------- 2. the codec
def _look_up(image, tau):
    """Read image[i - tau_i] for every pixel i. tau is (H, W, 2) as (dy, dx)."""
    H, W = tau.shape[:2]
    y, x = np.mgrid[0:H, 0:W]
    return image[np.clip(y - tau[..., 0], 0, H - 1), np.clip(x - tau[..., 1], 0, W - 1)]


def decode_p_frame(previous, tau, delta):
    """Eq. 1:  I_hat_i(t) = I_hat_{i - tau_i(t)}(t-1) + delta_i(t)

    Move the previous frame along the motion vectors, then add what is left over.
    """
    return _look_up(previous, tau) + delta


def encode_p_frame(previous, current, block=16, search=8):
    """A toy encoder: the best whole-pixel shift for each block, then the residual.

    Real codecs search far more cleverly. The output has the same meaning.
    """
    H, W = current.shape[:2]
    tau = np.zeros((H, W, 2), dtype=int)
    shifts = [(a, b) for a in range(-search, search + 1) for b in range(-search, search + 1)]
    shifts.sort(key=lambda v: abs(v[0]) + abs(v[1]))   # on a tie, prefer the smallest motion
    for y in range(0, H, block):
        for x in range(0, W, block):
            target = current[y:y + block, x:x + block]
            best, best_err = (0, 0), np.inf
            for dy, dx in shifts:
                yy = np.clip(np.arange(y, y + target.shape[0]) - dy, 0, H - 1)
                xx = np.clip(np.arange(x, x + target.shape[1]) - dx, 0, W - 1)
                err = np.abs(target - previous[np.ix_(yy, xx)]).sum()
                if err < best_err:
                    best, best_err = (dy, dx), err
            tau[y:y + block, x:x + block] = best
    return tau, current - _look_up(previous, tau)


# ---------------------------------------------------------------- 3. P-frame fusion
def fuse_p_frames(taus, deltas):
    """Turn s consecutive P-frames into one P-frame relative to frame t - s.

    A single P-frame only makes sense next to the frame right before it, so you
    cannot just skip 29 of them. Instead, follow every pixel back through all s
    steps, keeping track of (a) where it started and (b) the corrections it
    collected on the way.

    The paper says fused P-frames encode "combined changes relative to F(t-s)" but
    does not give the procedure. This back-tracing follows CoViAR (Wu et al., 2018).
    """
    H, W = taus[0].shape[:2]
    home = np.stack(np.mgrid[0:H, 0:W], axis=-1)       # every pixel's own position
    origin = home.copy()                               # where it came from in F(t-s)
    total = np.zeros_like(deltas[0])                   # corrections collected so far
    for tau, delta in zip(taus, deltas):
        origin = _look_up(origin, tau)
        total = _look_up(total, tau) + delta
    return home - origin, total


# ---------------------------------------------------------------- the token stream
def token_stream(seconds, keyframes=1, s=30):
    """The order in which the LLM sees one video: [(time in s, 'I' or 'P', tokens), ...]

    With more than one keyframe we space them evenly inside the group (our choice;
    the paper fixes the counts, not the spacing).
    """
    per_gop = GOP // s
    key_slots = {round(j * per_gop / keyframes) for j in range(keyframes)}
    n = int(np.ceil(seconds * FPS / s))
    return [(i * s / FPS, "I", M) if i % per_gop in key_slots else (i * s / FPS, "P", N)
            for i in range(n)]


if __name__ == "__main__":
    print(f"{'video':>8} {'standard':>10} {'dense 1 FPS':>12} {'CoPE':>8}")
    for sec in (6, 64, 300, 3600):
        b = token_budget(sec)
        print(f"{sec:>6} s {b['standard']:>10,} {b['dense']:>12,} {b['cope']:>8,}")
    print("\nOne 8-second group:", [(k, n) for _, k, n in token_stream(8)],
          "=", sum(n for *_, n in token_stream(8)), "tokens")
