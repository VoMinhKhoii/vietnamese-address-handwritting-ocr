"""Score a checkpoint with greedy decoding and with beam search + language model."""
import argparse
from pathlib import Path

import torch

from data import Addresses, collate, load_labels
from decode import CharLM, beam_search, greedy, metrics
from model import CRNN


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="folder with labels.json and data/*.png")
    ap.add_argument("--weights", default=Path(__file__).parent / "best.pt")
    ap.add_argument("--split", choices=["val", "test"], default="val")
    args = ap.parse_args()

    labels, chars, split = load_labels(args.data)
    model = CRNN(len(chars)).eval()
    model.load_state_dict(torch.load(args.weights, map_location="cpu"))
    lm = CharLM([labels[n] for n in split["train"]], len(chars))
    preds, texts = {"greedy": [], "beam + LM": []}, []
    with torch.no_grad():
        for item in Addresses(args.data, split[args.split], labels, chars):
            images, lengths, _, _, text = collate([item])
            lp = model(images, lengths).log_softmax(-1)[0, :lengths[0]].numpy()
            preds["greedy"].append(greedy(lp, chars))
            preds["beam + LM"].append(beam_search(lp, chars, lm))
            texts += text
    for name, p in preds.items():
        m = metrics(p, texts)
        print(f"{args.split} ({len(texts)} images)  {name:9s}  CER {m['cer']:.2%}  WER {m['wer']:.2%}  exact {m['exact']:.1%}")


if __name__ == "__main__":
    main()
