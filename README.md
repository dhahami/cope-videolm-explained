# CoPE-VideoLM, explained

**A video is already compressed. Why unpack it before showing it to an AI?**

By Dylan Hahami and Marcello Puertas · DS 6340 Gen AI Models in Theory and Practice, Vanderbilt, Fall 2026

| | |
|---|---|
| **Watch our presentation** | https://dhahami.github.io/cope-videolm-explained/watch.html (14:41) |
| **Try the interactive** | https://dhahami.github.io/cope-videolm-explained/ (3 steps, about 3 minutes) |
| **Original project page** | https://microsoft.github.io/CoPE/ |
| **The paper** | [arXiv 2602.13191](https://arxiv.org/abs/2602.13191): Sarkar, Pautrat, Miksik, Pollefeys, Armeni, Rad, Dusmanu |

**The whole idea in four sentences.** AI models that watch video turn each picture into small pieces called tokens, and they can only hold so many. So they usually look at just 64 pictures, even from an hour-long video. But a video file mostly stores *what changed* between pictures, not the pictures themselves. CoPE reads those changes directly, which costs 8 tokens instead of 196.

Read in order: [Words to know](#words-to-know) · [Problem](#1-the-problem) · [Approach](#2-the-approach) · [How it works](#3-how-it-works) · [Results](#4-results) · [Critique](#5-our-critique) · [Your turn](#6-your-turn) · [What you can do with it](#7-what-you-can-do-with-it) · [Run the code](#8-run-the-code) · [References](#9-references)

---

## Words to know

You do not need any background in video or AI to follow along. These are the only terms we lean on.

| Word | What it means here |
|---|---|
| **Token** | A small chunk of information the AI reads. Text is cut into tokens, and so are pictures. |
| **LLM** | Large language model. The part that reads tokens and writes the answer. |
| **Context window** | How many tokens the LLM can hold at once. Here it is about 32,000. |
| **Vision encoder** | The part that looks at a picture and turns it into tokens. It is slow. |
| **I-frame** (or keyframe) | A full picture stored in the video file. |
| **P-frame** | A note that stores only what changed since the last picture. |
| **Baseline** | The older method the new one is compared with. Here it is a model called LLaVA-Video. |

## 1. The problem

Suppose you want to ask an AI a question about a video. The usual model, **LLaVA-Video**, has two main parts:

1. A **vision encoder** turns each picture into **196 tokens**.
2. An **LLM** reads those tokens and gives the answer.

Tokens are the budget, and it runs out fast. One picture per second fills the LLM's memory in under three minutes. So LLaVA-Video takes a **fixed number of pictures, 64, no matter how long the video is**. In a 10-minute video, that is about one picture every 10 seconds. Whatever happens in between is never seen.

**Here is the strange part.** A video file is not a stack of pictures. Think of a flipbook where one page has a full drawing, and the next pages only have sticky notes: "the ball moved a little to the right." That is how video files stay small. The usual method turns every sticky note back into a full drawing, and then pays full price to read each one.

**What people tried before.** Some methods throw away tokens *after* looking at every picture, so they still do the slow work. Others read the sticky notes, but lost some of the information or squeezed many notes into one summary.

**What this paper adds.** Do not redraw the pages. Keep the few full drawings, and read the sticky notes as they are, in order.

## 2. The approach

![Standard VideoLM decodes 64 frames and encodes each one. CoPE sends I-frames to the same encoder and P-frames to a small Delta-Encoder.](figures/pipeline.png)

CoPE keeps both parts of the older model and adds one new part, the **Δ-Encoder** (say "delta encoder"; delta means change).

- A **full picture** (I-frame) goes through the vision encoder, as before. Cost: **196 tokens**.
- A **change note** (P-frame) goes through the new Δ-Encoder instead. Cost: **8 tokens**.

The video is split into **8-second groups**. In the cheapest setting, each group has 1 full picture and 7 change notes, one for each second that is left:

```math
196 + 7 \times 8 = 252 \text{ tokens for 8 seconds}
```

![One 8-second group: 1,568 tokens with a full image every second, 252 with CoPE](figures/one_group.png)

So instead of a fixed number of pictures, CoPE looks at **every second** of the video. (After 512 seconds it has to start skipping groups, spread evenly.)

**CoPE is not always cheaper.** The older method never uses more than 64 pictures, so its cost stops growing. CoPE's cost keeps growing for a while:

![Tokens against video length. CoPE is far below the 64-frame baseline for short videos and passes it at about 6.6 minutes.](figures/cost_vs_length.png)

| Video length | Older method, 64 pictures | A full picture every second | CoPE, cheapest setting |
|---|---:|---:|---:|
| 64 seconds | 12,544 tokens | 12,544 | **2,016** (84% fewer) |
| 5 minutes | 12,544 | 58,800 (does not fit) | **9,544** |
| 1 hour | 12,544 | 705,600 (does not fit) | **16,128** (29% *more*) |

For the one-hour video CoPE costs a bit more, but it covers 512 seconds of video instead of 64 single pictures. That is the real trade: **it sees more for a similar price**.

> On the whiteboard in our video we used 60 pictures and a 60-second clip to keep the math easy (60 × 196 = 11,760 for the older method, 7.5 × 252 = 1,890 for CoPE). The paper uses 64. We also leave out a few small spacer tokens that the paper adds to each frame.

## 3. How it works

### Step 1: what is in a change note?

Two things:

- **Motion vectors**, written $\tau$ (tau): where each little block of the picture moved from. *"This block slid 7 pixels to the right."*
- The **residual**, written $\delta$ (delta): what still looks wrong after the move. *"This corner got a bit brighter."*

To get the next picture, you **take the last picture, move its blocks, and add the fixes**:

![Previous frame, motion vectors, moved frame, residual, rebuilt frame](figures/codec_example.png)

The paper writes that same sentence as an equation:

```math
\underbrace{\hat{I}_i^{(t)}}_{\text{new picture}} = \underbrace{\hat{I}_{i-\tau_i^{(t)}}^{(t-1)}}_{\text{last picture, moved}} + \underbrace{\delta_i^{(t)}}_{\text{the fix}}
```

Here $i$ is one pixel and $t$ is the frame number. For example, if a pixel's motion is 7 to the right, we copy the pixel that was 7 to the left in the last picture, then add its fix.

Look at the residual image above: it is mostly blank. There is not much to say, which is why 8 tokens can be enough.

### Step 2: combine 30 notes into one

Video usually has 30 frames every second. Reading 30 notes per second would still be a lot. But you cannot just skip 29 of them, because each note only makes sense right after the one before it. (*"Move 1 more step right"* is useless if you missed the first 29 steps.)

So CoPE **adds up** 30 small changes into one big change: *"over this second, it moved 30 steps right."* This is called **fusion**, and the number of notes combined is $s$.

```math
\text{tokens per group} = \underbrace{k \times 196}_{\text{full pictures}} + \underbrace{\left(\tfrac{240}{s} - k\right) \times 8}_{\text{change notes}}
```

There are 240 frames in 8 seconds, and $k$ is how many full pictures we keep per group (1, 2 or 4).

- Combine 30 at a time ($s = 30$, the paper's choice): $196 + 7 \times 8 = 252$ tokens.
- Combine nothing ($s = 1$): $196 + 239 \times 8 = 2{,}108$ tokens. That sees everything but soon overflows the LLM's memory.

**This one number, $s$, decides how short a moment can be before the model misses it.** Our interactive is built around it.

### Step 3: turn the change into 8 tokens

![Two branches. Motion vectors go through an MLP, residuals through a ResNet-18. Each then goes through a 4-layer transformer with 4 learned queries.](figures/delta_encoder.png)

The Δ-Encoder has two sides, one for motion and one for residuals. Each side does two things:

1. **Describe each area.** Cut the frame into a 14 × 14 grid and describe each of the 196 squares. Motion uses a small neural network (an *MLP*). Residuals use a small image network (*ResNet-18*).
2. **Summarize.** Shrink those 196 descriptions down to 4 tokens.

The summary step is the clever bit. Picture 4 reporters walking into a room of 196 witnesses. Each reporter listens to everyone, decides what matters, and writes one note. Then the witnesses go home and we keep the 4 notes. In the model, the reporters are called **learned queries**, and the listening is **attention**, the same tool every transformer uses.

4 motion tokens plus 4 residual tokens make 8:

```math
\tau_{tok} = \text{Transformer}(\text{MLP}(\tau)) \qquad
\delta_{tok} = \text{Transformer}(\text{ResNet}(\delta)) \qquad
X_P = [\,\tau_{tok}\,;\,\delta_{tok}\,]
```

Each token is a list of 1,152 numbers. That is the same size the vision encoder produces, so the LLM can read both kinds side by side.

### The whole thing as pseudocode

```text
INPUT   a video file and a question
CHOOSE  k = full pictures per group,  s = how many change notes to combine

tokens = []
for each 8-second group (64 groups at most):
    for each slot of s frames:
        if this slot gets a full picture:
            tokens += VisionEncoder(picture)           # 196 tokens, slow
        else:
            motion, fix = combine(the s change notes)
            a = MLP(motion cut into 16x16 squares)     # 196 descriptions
            b = ResNet18(fix)                          # 196 descriptions
            tokens += Transformer(4 queries + a), keep the 4 queries    # 4 tokens
            tokens += Transformer(4 queries + b), keep the 4 queries    # 4 tokens
answer = LLM(tokens + question)                        # the LLM is not changed


combine(notes):                                        # follow each pixel back in time
    start[i] = i                                       # where pixel i began
    total[i] = 0                                       # fixes it has collected
    for each (motion, fix) in order:
        start[i] = start[i - motion[i]]
        total[i] = total[i - motion[i]] + fix[i]
    return  (i - start[i]),  total
```

The paper does not spell out how it combines notes, so `combine` is our version. Our tests show it works: combining 8 notes rebuilds the last picture **exactly**, and skipping notes does not.

You can run all of this: [`cope_core.py`](code/cope_core.py) has the token math and `combine`, and [`delta_encoder.py`](code/delta_encoder.py) has the Δ-Encoder.

### How it learns

Training happens in two stages.

**Stage 1: learn to speak the same language.** The LLM already understands the vision encoder's tokens. So the Δ-Encoder practices: given the last picture and a change note, can it match what the vision encoder would say about the *real* next picture? The score is the average squared difference, and lower is better:

```math
\text{error} = \frac{1}{196}\sum_{j=1}^{196}\left\lVert\, \text{real}_j - \text{predicted}_j \right\rVert^2
```

**Stage 2: practice the real job.** The whole model is trained on 1.39 million questions about videos.

### What this has to do with transformers

- **The LLM itself does not change.** Everything new happens in what we feed it.
- **Fewer tokens help a lot.** In a transformer, every token looks at every other token. For a 64-second video, CoPE has about 6 times fewer tokens, so there are about **39 times fewer pairs** to compare ($6.2^2 \approx 39$). The memory it needs (the *KV cache*) also shrinks about 6 times.
- **The slow part runs less.** A 64-second video needs the vision encoder 8 times instead of 64. That is why the answer starts so much sooner.
- **You can reuse the reporter trick.** Any time you have a lot of input and want a short summary, add a few learned queries and keep only those.

## 4. Results

All numbers here are the paper's, since there is no released model to run. *PerceptionTest*, *NExT-QA* and *ActivityNet-QA* are tests made of questions about videos. Accuracy is the percentage the model gets right.

**Is it as accurate?** When both models get the same number of full pictures, CoPE wins on all three tests. When LLaVA-Video gets all 64 pictures, it depends on the test:

![PerceptionTest: CoPE passes the full baseline with 2 and 4 keyframes. NExT-QA: it stays below the full baseline at every setting.](figures/accuracy.png)

| Accuracy (share of the baseline's tokens) | PerceptionTest | NExT-QA | ActivityNet-QA |
|---|---:|---:|---:|
| LLaVA-Video, all 64 frames | 67.9 (100%) | **83.2** (100%) | 64.1 (100%) |
| CoPE, 1 keyframe per group | 65.5 (6.9%) | 78.3 (11.2%) | 62.3 (29.7%) |
| CoPE, 2 keyframes per group | 68.7 (11.3%) | 80.4 (18.6%) | 63.6 (50.4%) |
| CoPE, 4 keyframes per group | **70.3** (20.1%) | 82.1 (33.5%) | **64.8** (91.7%) |

**Is it faster?** Yes. The wait before the answer starts drops from **2.39 seconds to 0.33 seconds** in the cheapest setting (0.90 with 4 keyframes). A full short answer takes 1.66 seconds instead of 3.78.

**Does it hold up elsewhere?** The paper uses 14 tests in total. Among open models, CoPE scores best on several that are about motion and timing (TempCompass, TOMATO, CVRR-ES). It does not win everything: on MVBench it beats LLaVA-Video by about 3 points but is behind the top models.

**How we read it:** CoPE is not better everywhere. It achieves more while using less, and that matters because every token costs time and money.

## 5. Our critique

*Is the paper convincing? Mostly. But three things deserve a closer look.*

### The headline number comes from the smallest setting

"Up to 93% fewer tokens" is real. But it comes from the cheapest setting on one test, PerceptionTest, and there **accuracy drops from 67.9 to 65.5**. The clips in that test are short, yet the older method still uses 64 pictures for each one, so there is a lot to save.

- To beat the older method there, CoPE needs at least 2 full pictures per group (68.7, saving about **89%**). Its best score takes 4 (70.3, saving about **80%**).
- On NExT-QA it **never catches** the older method with all 64 pictures.
- On a 64-second video, our own math gives **84%**.

So "93% fewer tokens" and "better accuracy" are both true, but not at the same setting.

### Much of the gain may come from extra training

On PerceptionTest, with the same 4 full pictures per group, CoPE beats LLaVA-Video by 6.7 points. But take away the change notes, the whole point of the paper, and it still wins by 4.5 (Table H.4). So **about two thirds of that gain comes from the extra training, not from the new tokens.**

![PerceptionTest: 4.5 points remain without the P-frame tokens and 2.2 come from them. NExT-QA: 0.3 and 1.3.](figures/gain_split.png)

This does not hold everywhere. On NExT-QA most of the (smaller) gain does come from the tokens.

**The missing test** is LLaVA-Video with that same extra training. Think of two students, where one got a new textbook *and* extra tutoring. If that student scores higher, you cannot tell which one helped. The authors think the new data taught the model to follow time better. That may be true, but this test would show it.

### Real video is messier

Every video was **converted first**, into a format with no *B-frames*. (A B-frame is a change note that looks at both the past and the future.) A lot of real video does use B-frames. So the model cannot yet just read any file you hand it, and **we did not find a cost reported for that conversion**. The authors do list B-frames as a limitation.

### It is hard to check

Training took about **21,000 GPU hours** (64 high-end graphics cards running for two weeks), and we found no released code or model (December 2026). That makes it hard for anyone else to check the paper's findings.

### Our take

**The core idea is strong.** Video is already compressed, so use that. **The speedup is convincing**, because the model simply does less work. **The accuracy claim needs one more experiment.**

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
> Looking once per second ($s = 30$) misses it. Looking at every frame ($s = 1$) fills up the LLM's memory.
>
> **How would you change the method to catch those moments within the budget? What signal would you use, and how could it go wrong?**

Take 30 seconds. Where would you spend your tokens?

<details>
<summary><b>Show our answer</b></summary>

<br>

**Use the video's own motion signal.** The file already tells us where things change. While nothing moves, combine lots of notes into one. When motion jumps, stop combining and look closely at that second. Keep the gap between looks **no longer than the event**, or we can step right over it.

| Policy (8-minute lecture, 4 important moments) | Tokens | Caught |
|---|---:|---:|
| Never look closely | 15,120 | 0 of 4 |
| Always look closely | 126,480 (context full at 2:04) | 1 of 4 |
| Only when motion is above 0.40 | 16,512 | 3 of 4 |
| Only above 0.15 | 24,632 | 4 of 4 |
| Only above 0.15, checking every 5 frames | **16,760** | **4 of 4** |

![Step 3 with the threshold at 0.40](figures/interactive_step3.png)

**What goes wrong?** Motion is not importance.

- Camera shake looks like a slide flip, so we waste tokens on it.
- One changed word on a slide hides in the noise. To catch it we had to lower the bar, and then 37 of the 41 seconds we looked at closely held nothing important.
- The model only ever practiced with one fixed $s$, so changing it on the fly is new to it.

The authors list this kind of flexible combining as future work. This particular policy is our proposal, not theirs, and the lecture and its motion signal are made up to show the idea.

</details>

## 7. What you can do with it

**Where it fits:** long or live video where you want a quick answer without skipping most of it, such as lectures, sports, security footage or robot cameras. **Where to be careful:** very short events (under a second at the default setting), and video you would have to convert first.

**Worth investigating next:**

1. Run the missing test: give LLaVA-Video the same extra training, without the change notes.
2. Time the whole process, including the conversion step, on ordinary phone and web video.
3. Train with different values of $s$. In the paper, looking 2 times per second instead of 1 helped, but 3 times did slightly worse. The authors suspect that is because the model only ever practiced with 1 (Table H.5).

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
watch.html     plays our presentation
media/         our presentation, plus a narrated recording of steps 2 and 3
```

**What our code is not.** It is not the real CoPE-VideoLM, because no trained model has been released. It shows how the pieces work, with random starting values. One thing we could not match: the paper says the Δ-Encoder has under 15 million parameters (adjustable numbers), but building it the way the appendix describes gives us about 141 million. The real one must differ in some way that is not written down.

## 9. References

**The paper**

> Sarkar, S. D., Pautrat, R., Miksik, O., Pollefeys, M., Armeni, I., Rad, M., & Dusmanu, M. (2026). *CoPE-VideoLM: Leveraging Codec Primitives For Efficient Video Language Modeling.* arXiv:2602.13191. https://arxiv.org/abs/2602.13191

Its [project page](https://microsoft.github.io/CoPE/) has charts you can hover over and a side-by-side demo video. It is the quickest way in, and we present from it in our video.

**Also useful**

- Zhang, Y., et al. (2024). *LLaVA-Video: Video Instruction Tuning With Synthetic Data.* [arXiv:2410.02713](https://arxiv.org/abs/2410.02713). The model CoPE starts from and is compared with. Read it to see where the 64-frame habit and the training data come from.
- Wu, C.-Y., et al. (2018). *Compressed Video Action Recognition* (CoViAR). [arXiv:1712.00636](https://arxiv.org/abs/1712.00636). An early model that learned directly from motion vectors and residuals. It explains the trick of following pixels back through several P-frames, which our fusion code uses.
- Moreira, L. *Digital Video Introduction.* [GitHub](https://github.com/leandromoreira/digital_video_introduction). A friendly, hands-on guide to I-, P- and B-frames. Start here if codecs are new to you.

All diagrams and charts here are our own. Accuracy and speed numbers are from Tables 1 and H.4 and Figure 4 of the paper.
