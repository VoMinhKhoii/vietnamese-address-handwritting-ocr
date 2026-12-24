# PyTorch model: 5.2M parameters, 1.91% validation CER

This is the best recipe from 22 training runs in December 2026. It has a quarter of the original model's parameters, and `best.pt` holds the trained weights.

| Decoding | CER | WER | Exact addresses |
|---|---|---|---|
| Greedy | 2.46% | 9.29% | 39.8% |
| Beam search + language model | **1.91%** | **7.03%** | **48.4%** |

These are validation scores on 93 images. Greedy CER can come out as 2.48% on other PyTorch versions, a difference of one character. The 92 test images have not been scored.

## Run it

```bash
pip install torch numpy opencv-python
# unzip the dataset (link in data/README.md) into the repo root, then:
python pytorch/evaluate.py --data vn_handwritten_images
python pytorch/train.py --data vn_handwritten_images   # about 50 min on a Colab T4, writes runs/best.pt
```

## What changed from the notebook

- Every CNN block and both LSTMs are half as wide, which takes the model from about 20M parameters to 5.2M.
- The decoder merges repeats once. The notebook did it twice, so "33A" came out as "3A".
- Padding and rotated or shifted edges are filled with background (0). The notebook filled them with ink (1).
- Random horizontal shift is at most 10 px. It was 96 px, enough to cut letters off the edge while the label still contained them.
- The optimizer is AdamW with 3 warmup epochs and cosine decay.
- The decoder is a beam search (width 10) with a character 6-gram language model, weight 0.2. The language model is built from the 1,653 training addresses only.

## Experiments

Each run was 100 epochs on 1,653 images, and the epoch with the lowest validation CER was kept.

Three seeds per change, greedy decoding, mean ± standard deviation:

| Change | CER | Exact | Verdict |
|---|---|---|---|
| **AdamW + cosine** | **2.54% ± 0.10** | 40% | Used here: lowest mean, and better than the baseline on every seed |
| Stronger augmentation | 2.57% ± 0.29 | 41% | Inconsistent: two seeds were close to the baseline, one was much better |
| No attention (4.95M) | 2.58% ± 0.26 | 41% | Attention is not clearly helping |
| Baseline (Adam, plateau schedule) | 2.71% ± 0.09 | 35% | |
| Input 2400 px wide | 2.81% ± 0.17 | 35% | No gain, and 25% slower |

Stronger augmentation adds random slant, width squeeze, slow warping and stroke thickness changes on top of the normal augmentation in `data.py`. That code is not included here.

One run each, seed 42, where the baseline scored 2.62%:

| Setting | CER |
|---|---|
| Learning rate 0.00025 / 0.001 (baseline 0.0005) | 2.71% / 3.68% |
| Dropout 0.1 / 0.3 (baseline 0.2) | 2.56% / 2.82% |
| Stronger augmentation at 0.5x / 1x / 1.5x (baseline off) | 2.84% / 2.75% / 2.35% |
| Channels halved again, no attention (1.73M) | 2.82% |

Only the 0.001 learning rate is clearly worse. The other gaps are about as large as the difference between seeds.

Decoding helped more than any training change. Across 8 trained models (4 recipes, 2 seeds each), the language model lowered CER every time, from 2.63% to 2.12% on average, and exact addresses rose from 38% to 46%. Beam search without the language model barely moved CER (2.61%). Digits did not improve: of 744 predictions, 60 had a wrong digit somewhere in the address before and 63 after.

## Limits

- The same 93 images picked the best epoch, the recipe, the seed and the language-model weight, so the scores above are optimistic.
- One stronger-augmentation run scored lower than the shipped weights (1.81% with the language model). It was not chosen because its recipe varied more between seeds.
- The notebook's 4.55% validation CER used a different split and the buggy decoder, so the two numbers are not directly comparable.
- Cosine, stronger augmentation and no attention were only tested separately.
- The list of 140 characters comes from all 1,838 labels. One of them, ":", appears only in a test address.
