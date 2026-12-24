"""Labels, split, preprocessing and augmentation. Class 0 is the CTC blank."""
import json
import unicodedata
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

HEIGHT, WIDTH = 128, 1920
STRIDE = 8  # pixels per timestep: the CNN halves the width three times
SHIFT = 10  # max horizontal shift in px; the old +-5% (96 px) could cut letters off the edge


def load_labels(root):
    """Return ({filename: text}, chars, {"train" | "val" | "test": filenames})."""
    raw = json.loads((Path(root) / "labels.json").read_text(encoding="utf-8"))
    labels = {name: unicodedata.normalize("NFC", text) for name, text in raw.items()}
    chars = [""] + sorted(set("".join(labels.values())))
    split = json.loads((Path(__file__).parent / "split.json").read_text())
    held_out = {*split["val"], *split["test"]}
    return labels, chars, {"train": sorted(labels.keys() - held_out), **split}


def preprocess(path):
    """Scale to height 128 (width capped at 1920), invert so ink is 1, pad with 0 (background)."""
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(path)
    h, w = img.shape
    new_w = min(round(w * HEIGHT / h), WIDTH)
    img = cv2.resize(img, (new_w, HEIGHT), interpolation=cv2.INTER_AREA if new_w < w else cv2.INTER_LINEAR)
    canvas = np.zeros((HEIGHT, WIDTH), np.float32)
    canvas[:, :new_w] = (255.0 - img.astype(np.float32)) / 255.0
    return canvas, new_w


def augment(img):
    rand, uniform = np.random.random, np.random.uniform
    if rand() < 0.5:
        img = cv2.warpAffine(img, cv2.getRotationMatrix2D((WIDTH / 2, HEIGHT / 2), uniform(-2, 2), 1.0), (WIDTH, HEIGHT))
    if rand() < 0.5:
        dx, dy = uniform(-SHIFT, SHIFT), uniform(-0.05, 0.05) * HEIGHT
        img = cv2.warpAffine(img, np.array([[1, 0, dx], [0, 1, dy]], np.float32), (WIDTH, HEIGHT))
    if rand() < 0.5:
        img = np.clip(img * uniform(0.8, 1.2), 0, 1)
    if rand() < 0.3:
        img = np.clip(img + np.random.normal(0, 0.02, img.shape), 0, 1)
    return img.astype(np.float32)


class Addresses(Dataset):
    """Preprocesses every image once into RAM, about 1 MB each."""

    def __init__(self, root, names, labels, chars, train=False):
        index = {c: i for i, c in enumerate(chars)}
        self.train = train
        self.items = [(*preprocess(Path(root) / "data" / n), [index[c] for c in labels[n]], labels[n]) for n in names]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        img, width, target, text = self.items[i]
        if self.train:
            img, width = augment(img), min(width + SHIFT, WIDTH)
        return img, max(1, width // STRIDE), target, text


def collate(batch):
    imgs, lengths, targets, texts = zip(*batch)
    return (torch.from_numpy(np.stack(imgs))[:, None], torch.tensor(lengths),
            torch.tensor([i for t in targets for i in t]), torch.tensor([len(t) for t in targets]), texts)
