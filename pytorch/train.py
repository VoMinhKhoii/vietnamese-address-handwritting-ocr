"""Train the 5.2M CRNN: AdamW, 3 warmup epochs, cosine decay. Keeps the epoch with the best validation CER."""
import argparse
import math
import random
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from data import Addresses, collate, load_labels
from decode import greedy, metrics
from model import CRNN

EPOCHS, LR, BATCH = 100, 5e-4, 8


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="folder with labels.json and data/*.png")
    ap.add_argument("--seed", type=int, default=44)
    ap.add_argument("--out", type=Path, default=Path("runs/best.pt"))
    args = ap.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    random.seed(args.seed), np.random.seed(args.seed), torch.manual_seed(args.seed)
    cv2.setNumThreads(1)
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    labels, chars, split = load_labels(args.data)
    train = DataLoader(Addresses(args.data, split["train"], labels, chars, train=True), BATCH, shuffle=True,
                       collate_fn=collate, num_workers=2, persistent_workers=True)
    val = DataLoader(Addresses(args.data, split["val"], labels, chars), BATCH, collate_fn=collate)
    model = CRNN(len(chars)).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda e: min((e + 1) / 3, 0.5 * (1 + math.cos(math.pi * e / EPOCHS))))
    scaler = torch.amp.GradScaler(dev, enabled=dev == "cuda")

    def log_probs(images, lengths):
        with torch.autocast(dev, dtype=torch.float16, enabled=dev == "cuda"):
            logits = model(images.to(dev), lengths.to(dev))
        return logits.float().log_softmax(-1)

    best = math.inf
    for epoch in range(1, EPOCHS + 1):
        model.train()
        for images, lengths, targets, target_lengths, _ in train:
            loss = F.ctc_loss(log_probs(images, lengths).transpose(0, 1), targets.to(dev), lengths.to(dev),
                              target_lengths.to(dev), zero_infinity=True)
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(opt)
            scaler.update()
        sched.step()

        model.eval()
        preds, texts = [], []
        with torch.no_grad():
            for images, lengths, _, _, batch_texts in val:
                preds += [greedy(lp[:n], chars) for lp, n in zip(log_probs(images, lengths).cpu().numpy(), lengths)]
                texts += batch_texts
        m = metrics(preds, texts)
        if m["cer"] < best:
            best = m["cer"]
            torch.save(model.state_dict(), args.out)
        print(f"epoch {epoch:3d}  loss {loss.item():.3f}  CER {m['cer']:.2%}  exact {m['exact']:.0%}  best {best:.2%}", flush=True)


if __name__ == "__main__":
    main()
