# CoPE-VideoLM, explained

**A video is already compressed. Why unpack it before showing it to a language model?**

Dylan Hahami and partner · DS 6340 Gen AI Models in Theory and Practice, Vanderbilt, Fall 2026

| | |
|---|---|
| **Try the interactive** | https://dhahami.github.io/cope-videolm-explained/ (3 steps, about 3 minutes) |
| **Watch our presentation** | Link coming soon (14:41) |
| **Original project page** | https://microsoft.github.io/CoPE/ |
| **The paper** | [arXiv 2602.13191](https://arxiv.org/abs/2602.13191): Sarkar, Pautrat, Miksik, Pollefeys, Armeni, Rad, Dusmanu |

Read in order: [Problem](#1-the-problem) · [Approach](#2-the-approach) · [Technical details](#3-key-technical-details) · [Results](#4-results) · [Critique](#5-our-critique) · [Your turn](#6-your-turn) · [What you can do with it](#7-what-you-can-do-with-it) · [Run the code](#8-run-the-code) · [References](#9-references)

---

## 1. The problem

A video language model answers questions about a video. The usual design, which we call **LLaVA-Video** after the model this paper builds on, has two main parts:

1. A **vision encoder** (SigLIP) turns each full frame into **196 tokens**.
2. An **LLM** (Qwen2-7B) reads those tokens and gives the answer.

Tokens are the budget. The LLM has a 32K context window, and one full frame per second fills it in under three minutes. So LLaVA-Video takes a **fixed number of frames, 64, no matter how long the video is**. For a 10-minute video that is about one frame every 10 seconds, and anything that happens in between is never seen.

The strange part is how those frames are made. A video file does not store a list of images. It stores an occasional full image, plus small notes about what changed. The standard method decompresses all of that back into full images and then pays full price for each one.

**Earlier fixes** shrink the tokens after encoding every frame (pooling or pruning), so they still pay for the encoder. Earlier codec-based models either dropped part of the change information or squeezed a whole group of frames into one fixed summary.

**What this paper adds:** skip the unpacking. Keep the few full images, and turn the stored changes directly into a few tokens each, in time order.

## 2. The approach

![Standard VideoLM decodes 64 frames and encodes each one. CoPE sends I-frames to the same encoder and P-frames to a small Delta-Encoder.](figures/pipeline.png)

CoPE keeps the two parts of the previous model and adds one, the **Δ-Encoder**.

- An **I-frame** is a full image. It goes through the vision encoder as before: **196 tokens**.
- A **P-frame** stores only what changed. It skips the vision encoder and goes through the Δ-Encoder: **8 tokens**, 4 for motion vectors and 4 for residuals.
- The video is split into **8-second groups**. With the smallest setting, each group is 1 full frame plus 7 P-frames:

```math
196 + 7 \times 8 = 252 \text{ tokens per 8 seconds}
```

![One 8-second group: 1,568 tokens with a full image every second, 252 with CoPE](figures/one_group.png)

So instead of a fixed number of frames, CoPE looks at **every second** of the video (up to 64 groups, or 512 seconds; longer videos have their groups sampled evenly).

That also means CoPE is not always cheaper:

![Tokens against video length. CoPE is far below the 64-frame baseline for short videos and passes it at about 6.6 minutes.](figures/cost_vs_length.png)

| Video length | Standard, 64 frames | Full frame every second | CoPE, 1 keyframe per group |
|---|---:|---:|---:|
| 64 seconds | 12,544 | 12,544 | **2,016** (84% fewer) |
| 5 minutes | 12,544 | 58,800 (overflows 32K) | **9,544** |
| 1 hour | 12,544 | 705,600 | **16,128** (29% *more* than standard) |

At one hour CoPE costs more than the baseline, but it covers 512 seconds of video instead of 64 single frames. That is the real trade: **more moments for a similar budget**.

> On the whiteboard we used 60 frames and 60 seconds to keep the math easy (60 × 196 = 11,760 against 7.5 × 252 = 1,890). The paper's baseline is 64 frames. Our counts, there and here, leave out the small newline tokens the paper's appendix adds to each frame.

## 3. Key technical details

### What a P-frame stores

A P-frame has two pieces: **motion vectors** $\tau$ (where each block moved from) and a **residual** $\delta$ (what is still wrong after the move). The codec rebuilds pixel $i$ of frame $t$ like this (Eq. 1 in the paper):

```math
\hat{I}_i^{(t)} = \hat{I}_{i-\tau_i^{(t)}}^{(t-1)} + \delta_i^{(t)}
```

In words: **take the previous frame, move it, add the correction.** This is a real run of our small codec in [`cope_core.py`](code/cope_core.py):

![Previous frame, motion vectors, moved frame, residual, rebuilt frame](figures/codec_example.png)

Most of the residual is close to empty. That is why 8 tokens can be enough.

### P-frame fusion: from 30 per second to 1 per second

A P-frame only makes sense next to the frame just before it, so you cannot skip 29 of them and keep the 30th. CoPE instead **fuses** $s$ P-frames into one that describes the total change since frame $t-s$. With a group of 240 frames (8 seconds at 30 FPS), $M=196$, $N=8$ and $k$ keyframes:

```math
\text{tokens per group} = k\,M + \left(\tfrac{240}{s} - k\right) N
```

- $s = 1$: $196 + 239 \times 8 = 2{,}108$. Every frame is represented, and an 8-minute video overflows the context.
- $s = 30$ (the paper's setting): $196 + 7 \times 8 = 252$.

This one number, $s$, decides how short an event can be before the model misses it. Our interactive is built around it.

### Inside the Δ-Encoder

![Two branches. Motion vectors go through an MLP, residuals through a ResNet-18. Each then goes through a 4-layer transformer with 4 learned queries.](figures/delta_encoder.png)

```math
\tau_{tok} = \theta_{motion}(\text{MLP}(\tau)) \in \mathbb{R}^{4 \times d}
\qquad
\delta_{tok} = \theta_{residual}(\text{ResNet}(\delta)) \in \mathbb{R}^{4 \times d}
```

```math
X_P = [\,\tau_{tok}\,;\,\delta_{tok}\,] \in \mathbb{R}^{8 \times d}, \qquad d = 1152
```

Each branch turns its input into a 14 × 14 grid of features (for a 224 × 224 frame), then has to get 196 grid positions down to 4 tokens. It does that with **learned queries**: 4 extra trainable tokens placed in the same sequence as the grid. After 4 layers of self-attention those 4 have read the whole grid, and everything else is thrown away.

### Pseudocode

```text
INPUT   compressed video, text question, keyframes per group k, fusion window s
OUTPUT  answer

X = []
for each 8-second group (at most 64, sampled evenly if there are more):
    for each slot of s frames in the group:
        if this slot is one of the k keyframes:
            X += VisionEncoder(full image)             # 196 tokens, expensive
        else:
            tau, delta = fuse(the s P-frames)          # total change since the last slot
            g_m = MLP(patchify_16x16(scale(tau)))      # 196 x d grid
            g_r = ResNet18(delta)                      # 196 x d grid
            t_m = Transformer([4 queries ; g_m])[:4]   # 4 tokens
            t_r = Transformer([4 queries ; g_r])[:4]   # 4 tokens
            X += [t_m ; t_r]                           # 8 tokens, cheap
return LLM([X ; question])                             # an ordinary, unchanged LLM

fuse(P-frames 1..s):                                   # our version; the paper gives no recipe
    origin[i] = i ;  total[i] = 0
    for each (tau, delta) in order:
        origin[i] = origin[i - tau[i]]                 # where did this pixel start?
        total[i]  = total[i - tau[i]] + delta[i]       # what corrections did it collect?
    return (i - origin[i],  total)
```

Working versions: [`cope_core.py`](code/cope_core.py) has the token math, the codec step and fusion. [`delta_encoder.py`](code/delta_encoder.py) has the Δ-Encoder in PyTorch. Our tests check that one fused P-frame rebuilds a frame **exactly** as well as decoding all the steps, and that skipping P-frames does not.

### How it is trained

1. **Teach the Δ-Encoder to speak the vision encoder's language.** Two helper transformers copy the codec: the first "moves" the previous frame's image tokens using $\tau_{tok}$, the second adds $\delta_{tok}$. The result should match what the frozen vision encoder says about the real frame:

```math
\mathcal{L} = \frac{1}{M}\sum_{j=1}^{M}\left\lVert X_I^{(t)}(j) - \hat{X}_P^{(t)}(j) \right\rVert_2^2
```

2. **Drop the helpers and fine-tune the whole model** on 1.39M video questions with the normal next-token loss.

### How this connects to the transformers we studied

- **The LLM does not change.** It reads one sequence with 196-token and 8-token pieces in time order. All of the new work is in what gets fed to it.
- **Fewer tokens help more than once.** Self-attention compares every token with every other token, so 12,544 → 2,016 visual tokens means about 39 times fewer visual token pairs while reading the prompt. The KV cache shrinks in direct proportion to the tokens.
- **The vision encoder is a transformer too.** A 64-second clip needs 8 passes through it instead of 64. That is why the first answer token arrives so much sooner.
- **Learned queries are a tool you can reuse.** Whenever you need a fixed, small number of tokens from a big input, add a few trainable tokens, let attention fill them, and keep only those.

## 4. Results

All numbers here are the paper's. We could not rerun the model.

**Accuracy against tokens.** At the same number of keyframes, CoPE beats LLaVA-Video on all three benchmarks in Table 1. Against LLaVA-Video with all 64 frames, it depends:

![PerceptionTest: CoPE passes the full baseline with 2 and 4 keyframes. NExT-QA: it stays below the full baseline at every setting.](figures/accuracy.png)

| Accuracy (share of the baseline's tokens) | PerceptionTest | NExT-QA | ActivityNet-QA |
|---|---:|---:|---:|
| LLaVA-Video, all 64 frames | 67.9 (100%) | **83.2** (100%) | 64.1 (100%) |
| CoPE, 1 keyframe per group | 65.5 (6.9%) | 78.3 (11.2%) | 62.3 (29.7%) |
| CoPE, 2 keyframes per group | 68.7 (11.3%) | 80.4 (18.6%) | 63.6 (50.4%) |
| CoPE, 4 keyframes per group | **70.3** (20.1%) | 82.1 (33.5%) | **64.8** (91.7%) |

**Speed.** Time to the first token falls from **2.39 s to 0.33 s** with 1 keyframe per group (0.90 s with 4). Time for a full 64-token answer falls from 3.78 s to 1.66 s.

**Breadth.** The paper tests 14 benchmarks. It reports the best open-source scores on several about motion and time, such as TempCompass, TOMATO and CVRR-ES. It is not a clean sweep: on MVBench it improves on LLaVA-Video by about 3 points but trails the top models.

**How we read it:** the model is not outperforming everywhere. It is achieving more while using less, and that matters because every token costs time and money.

## 5. Our critique

*Is the paper convincing? Mostly. But three things deserve a closer look.*

### The headline number comes from the smallest setting

"Up to 93% fewer tokens" is real. But it comes from 1 keyframe per group on one benchmark, PerceptionTest, and there **accuracy drops from 67.9 to 65.5**. The clips in that test are short, yet the baseline still spends 64 frames on each one, so there is a lot to save.

- To beat the full baseline there, CoPE needs at least 2 keyframes per group (68.7, saving about **89%**). Its best score takes 4 (70.3, saving about **80%**).
- On NExT-QA it **never catches** the full baseline.
- On a 64-second video, our own math gives **84%**.

So 93% fewer tokens and better accuracy than the full baseline are both true, but not at the same setting.

### Much of the gain may come from extra training

On PerceptionTest with the same 4 keyframes, CoPE beats LLaVA-Video by 6.7 points. But take away the P-frame tokens, and it still wins by 4.5 (Table H.4). So **about two thirds of that gain comes from the extra training, not from the new tokens.**

![PerceptionTest: 4.5 points remain without the P-frame tokens and 2.2 come from them. NExT-QA: 0.3 and 1.3.](figures/gain_split.png)

This does not hold everywhere. On NExT-QA most of the (smaller) gain does come from the tokens.

**The missing test** is LLaVA-Video with that same extra training. The paper's explanation is that training with codec data teaches the model better temporal habits. That may be true, but without this comparison we cannot separate it from more training on the same kind of data.

### Real video is messier

Every clip was **re-encoded first**, into a format with no B-frames (frames predicted from both the past and the future). A lot of real video does use B-frames. So "just read the compressed file" is not yet what happens, and **we did not find a cost reported for the re-encoding step**. The authors do list B-frame support as a limitation.

### It is hard to check

Training took about **21,000 GPU hours**, and we found no released code or weights (December 2026). That makes it hard for anyone else to check the paper's findings.

### Our take

**The core idea is strong.** Video is already compressed, so use that. **The speedup is convincing**, because it follows directly from doing less work. **The accuracy claim needs one more experiment.**

## 6. Your turn

Open the [interactive](https://dhahami.github.io/cope-videolm-explained/), or download this repository and double-click `index.html`. It needs no installation. If neither works, there is a [narrated recording of steps 2 and 3](media/interactive-walkthrough.mp4).

| Step | What to do | What it teaches |
|---|---|---|
| **1. See the cost** | Drop in your own video. Only its length is read, and nothing is uploaded. | What a video costs with each method, and when CoPE stops being cheaper |
| **2. Watch what each method sees** | Guess which events the baseline will miss, then press play. | Standard sampling misses 4 of 6 events. CoPE misses only the half-second door slam. |
| **3. Design a fix** | Drag a threshold to decide where to spend tokens. | The question below |

![Step 2 after the reveal](figures/interactive_step2.png)

### The question

> A lecture is static for minutes. But every so often something matters for only **0.4 seconds**, like a slide flipping.
> $s = 30$ misses it. $s = 1$ floods the context.
>
> **How would you change the method to catch those moments within the budget? What signal would you use, and how could it go wrong?**

Take 30 seconds. Where would you spend your tokens?

<details>
<summary><b>Show our answer</b></summary>

<br>

**Use the codec's own motion signal to split adaptively.** The codec already tells us where things change. Fuse widely while the video is quiet, and split only the seconds where motion spikes. Keep the spacing **no wider than the event**, or the samples can step right over it.

| Policy (8-minute lecture, 4 important moments) | Tokens | Caught |
|---|---:|---:|
| Never split | 15,120 | 0 of 4 |
| Always split | 126,480 (context full at 2:04) | 1 of 4 |
| Split above a threshold of 0.40 | 16,512 | 3 of 4 |
| Split above 0.15 | 24,632 | 4 of 4 |
| Split above 0.15, every 5 frames | **16,760** | **4 of 4** |

![Step 3 with the threshold at 0.40](figures/interactive_step3.png)

**What goes wrong?** Motion is not importance.

- Camera shake looks like a slide flip, so we waste tokens on it.
- One changed word on a slide hides in the noise. To catch it we had to lower the threshold, and then 37 of the 41 seconds we split held nothing important.
- The model was trained with a fixed $s$, so changing it on the fly is new to it.

The authors list adaptive fusion as future work. This particular policy is our proposal, not theirs, and the lecture and its motion signal are made up to show the idea.

</details>

## 7. What you can do with it

**Where it fits:** long or live video where you need a quick answer and cannot afford to skip most of it, such as lectures, sports, security footage or robot cameras. **Where to be careful:** very short events (under a second at the default setting), and video you would have to re-encode first.

**Worth investigating next:**

1. Run the missing test: fine-tune LLaVA-Video on the same data without the P-frame tokens.
2. Measure the full time, including re-encoding, on ordinary phone and web video.
3. Train with a mix of fusion windows. The paper's own Table H.5 hints at why: going from 1 to 2 samples per second helped, but 3 did slightly worse, and the authors suspect that is because the model only ever trained at 1.

## 8. Run the code

```bash
cd code
pip install -r requirements.txt
python cope_core.py       # token costs for a few video lengths
python test_core.py       # checks the numbers and equations in this README
python delta_encoder.py   # one P-frame in, 8 tokens out (random weights)
python make_figures.py    # redraws the diagrams and charts
```

```text
index.html     the interactive (one file, no dependencies)
code/          codec step, fusion, token math, Delta-Encoder, tests, figure script
figures/       diagrams, charts and screenshots
media/         narrated recording of interactive steps 2 and 3
```

**What our code is not.** It does not run CoPE-VideoLM or predict accuracy, because there are no weights to run. It teaches the mechanism. One thing we could not match: the paper says the Δ-Encoder has under 15M parameters, but building it as the appendix describes (two 4-layer transformers at width 1152 plus a ResNet-18) gives us about 141M. The real model must differ in a detail that is not written down.

## 9. References

**The paper**

> Sarkar, S. D., Pautrat, R., Miksik, O., Pollefeys, M., Armeni, I., Rad, M., & Dusmanu, M. (2026). *CoPE-VideoLM: Leveraging Codec Primitives For Efficient Video Language Modeling.* arXiv:2602.13191. https://arxiv.org/abs/2602.13191

Its [project page](https://microsoft.github.io/CoPE/) has charts you can hover over and a side-by-side demo video. It is the quickest way in, and we present from it in our video.

**Also useful**

- Zhang, Y., et al. (2024). *LLaVA-Video: Video Instruction Tuning With Synthetic Data.* [arXiv:2410.02713](https://arxiv.org/abs/2410.02713). The model CoPE starts from and is compared with. Read it to see where the 64-frame habit and the training data come from.
- Wu, C.-Y., et al. (2018). *Compressed Video Action Recognition* (CoViAR). [arXiv:1712.00636](https://arxiv.org/abs/1712.00636). An early model that learned directly from motion vectors and residuals. It explains the trick of following pixels back through several P-frames, which our fusion code uses.
- Moreira, L. *Digital Video Introduction.* [GitHub](https://github.com/leandromoreira/digital_video_introduction). A friendly, hands-on guide to I-, P- and B-frames. Start here if codecs are new to you.

All diagrams and charts here are our own. Accuracy and speed numbers are from Tables 1 and H.4 and Figure 4 of the paper.
