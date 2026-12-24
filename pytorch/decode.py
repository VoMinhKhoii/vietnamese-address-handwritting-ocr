"""CTC decoding (greedy, or beam search with a character language model) and the error metrics."""
import math
from collections import Counter, defaultdict

import numpy as np

ORDER = 6  # the language model sees the 5 previous characters
INF = math.inf


def greedy(log_probs, chars):
    """Best class per timestep, merge repeats, then drop blanks. Merging again would turn "33A" into "3A"."""
    best = log_probs.argmax(1)
    return "".join(chars[c] for c, prev in zip(best, [0, *best]) if c != prev and c)


class CharLM:
    """Character 6-gram model with Witten-Bell smoothing, built from the training addresses."""

    def __init__(self, texts, num_classes):
        self.floor = 1 / num_classes
        self.counts = defaultdict(Counter)
        for text in texts:
            s = "^" * (ORDER - 1) + text + "$"
            for i in range(ORDER - 1, len(s)):
                for k in range(ORDER):
                    self.counts[s[i - k:i]][s[i]] += 1
        self.totals = {h: c.total() for h, c in self.counts.items()}
        self.cache = {}

    def prob(self, history, char):
        key = history, char
        if key not in self.cache:
            p = self.prob(history[1:], char) if history else self.floor
            if history in self.totals:
                seen = self.counts[history]
                p = (seen[char] + len(seen) * p) / (self.totals[history] + len(seen))
            self.cache[key] = p
        return self.cache[key]

    def logp(self, prefix, char):
        return math.log(self.prob(("^" * (ORDER - 1) + prefix)[1 - ORDER:], char))


def beam_search(log_probs, chars, lm, width=10, weight=0.2):
    """CTC prefix beam search. Score = image log-prob + weight * language-model log-prob."""
    beams = {"": (0.0, -INF, 0.0)}  # text -> (log-prob ending in blank, ending in a character, LM score)
    total = lambda b: np.logaddexp(b[0], b[1]) + b[2]
    for row in log_probs:
        new = {}

        def add(text, blank, char, lm_score):
            old = new.get(text, (-INF, -INF))
            new[text] = np.logaddexp(old[0], blank), np.logaddexp(old[1], char), lm_score

        for text, (blank, char, lm_score) in beams.items():
            both = np.logaddexp(blank, char)
            for c in np.flatnonzero(row > -9):
                if c == 0:
                    add(text, both + row[c], -INF, lm_score)
                    continue
                longer = lm_score + weight * lm.logp(text, chars[c])
                if text.endswith(chars[c]):  # a repeat is the same letter unless a blank came between
                    add(text, -INF, char + row[c], lm_score)
                    add(text + chars[c], -INF, blank + row[c], longer)
                else:
                    add(text + chars[c], -INF, both + row[c], longer)
        beams = dict(sorted(new.items(), key=lambda kv: -total(kv[1]))[:width])
    return max(beams, key=lambda t: total(beams[t]) + weight * lm.logp(t, "$"))


def edit_distance(a, b):
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        prev, row[0] = row[0], i
        for j, y in enumerate(b, 1):
            prev, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, prev + (x != y))
    return row[-1]


def metrics(preds, texts):
    """Character error rate, word error rate, share of addresses with no mistake."""
    cer = sum(map(edit_distance, preds, texts)) / sum(map(len, texts))
    wer = sum(edit_distance(p.split(), t.split()) for p, t in zip(preds, texts)) / sum(len(t.split()) for t in texts)
    return {"cer": cer, "wer": wer, "exact": sum(map(str.__eq__, preds, texts)) / len(texts)}
