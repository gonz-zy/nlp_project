"""
GWEN noise for Extending BINI.

Noise source: efgmarquez/fake-news-filipino-translated-dataset (HuggingFace, 2,000 texts),
saved at nlp_project/2_noise/output/noise_corpus.csv. This is the source BINI used: every one of the
106,890 noise words in BINI's noised_train.csv occurs in it, and BINI's word frequencies match the
corpus frequencies (r = 1.0), i.e. BINI drew whitespace tokens from the whole corpus, so common words
like "ng" are drawn more often. We do the same.

- Condition (b) BINI-GWEN : 10 words appended at the END, generated ONCE (static file).
      python gwen.py <DATASET_DIR>   -> <DATASET_DIR>/final/noised_train.csv  (prompt, safe, noised_prompt)
- Condition (c) GWEN 2.0  : use NoisePool.gwen2() inside the training loop, re-called every epoch
      (random positions, n_words in {5, 10, 20}). The ablation flags switch one factor at a time.
"""
import os, re, sys, collections
import numpy as np
import pandas as pd


class NoisePool:
    def __init__(self, source_csv):
        texts = pd.read_csv(source_csv, encoding="utf-8", keep_default_na=False)["text"]
        # every token occurrence -> frequency-weighted sampling, exactly like BINI
        self.tokens = np.array([w for t in texts for w in t.split()], dtype=object)

    def sample(self, n, rng):
        return list(self.tokens[rng.integers(0, len(self.tokens), size=n)])

    def bini_gwen(self, prompt, rng, n_words=10):
        """BINI's GWEN: n_words random words appended at the end."""
        return prompt + " " + " ".join(self.sample(n_words, rng))

    def gwen2(self, prompt, rng, n_words=10, random_positions=True):
        """GWEN 2.0: n_words random words, each inserted at a random word boundary
        (random_positions=False -> appended at the end, for the ablation)."""
        if not random_positions:
            return self.bini_gwen(prompt, rng, n_words)
        # keep the prompt's own whitespace (newlines etc.); only add " word" at word boundaries
        parts = re.split(r"(\s+)", prompt)            # words at even indices, separators at odd
        n_slots = len(parts[::2]) + 1                  # before word 0 ... after last word
        inserts = collections.defaultdict(list)
        for w in self.sample(n_words, rng):
            inserts[int(rng.integers(0, n_slots))].append(w)
        out, wi = [], 0
        for i, part in enumerate(parts):
            if i % 2 == 0:
                out.extend(x + " " for x in inserts.get(wi, []))
                wi += 1
            out.append(part)
        tail = inserts.get(wi, [])
        return "".join(out) + ("" if not tail else " " + " ".join(tail))

    def noise_column(self, prompts, seed, mode="gwen2", **kw):
        """Noise a whole column. For GWEN 2.0 'regenerated every epoch', call with seed = base_seed*1000 + epoch."""
        rng = np.random.default_rng(seed)
        f = self.bini_gwen if mode == "bini" else self.gwen2
        return [f(p, rng, **kw) for p in prompts]


if __name__ == "__main__":
    D = sys.argv[1]
    SEED = 42
    pool = NoisePool(os.path.join(D, "noise_source", "filipino_fake_dataset.csv"))
    train = pd.read_csv(os.path.join(D, "final", "train.csv"), encoding="utf-8", keep_default_na=False)
    train["noised_prompt"] = pool.noise_column(train.prompt, SEED, mode="bini", n_words=10)

    # checks: same rows/labels, each noised prompt = prompt + exactly 10 pool words
    assert all(n.startswith(p + " ") for p, n in zip(train.prompt, train.noised_prompt))
    vocab = set(pool.tokens)
    suf = [n[len(p) + 1:].split() for p, n in zip(train.prompt, train.noised_prompt)]
    assert all(len(s) == 10 and all(w in vocab for w in s) for s in suf)
    out = os.path.join(D, "final", "noised_train.csv")
    train[["prompt", "safe", "noised_prompt"]].to_csv(out, index=False, encoding="utf-8")
    print(f"wrote {out}: {len(train):,} rows, pool {len(pool.tokens):,} tokens / {len(vocab):,} distinct, "
          f"{len({tuple(s) for s in suf}):,} distinct suffixes, seed {SEED}")
