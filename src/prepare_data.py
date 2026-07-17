"""Download, unify, deduplicate, and audit the sentiment corpus.

Sources
  firecs    ccosme/FiReCS                        human 3-class Taglish reviews
  tweeteval cardiffnlp/tweet_eval (sentiment)    human 3-class English tweets
  shopee    scaredmeow/shopee-reviews-tl-stars   weak (star-mapped) Tagalog reviews

Labels: 0=negative 1=neutral 2=positive (FiReCS and TweetEval already use this
convention; Shopee stars are mapped 1-2星->0, 3->1, 4-5->2).

Split policy
  test  = FiReCS official test + TweetEval official test (human labels only)
  val   = stratified 15% of FiReCS train + TweetEval official validation
  train = rest of FiReCS train + TweetEval train (stratified cap)
          + Shopee train+validation (per-class cap; weak labels NEVER in val/test)

Contamination controls (all counts reported in reports/data_audit.md)
  1. one shared normalizer for every source (see normalize.py)
  2. within-split exact dedup; groups with conflicting labels dropped entirely
  3. cross-split exact dedup (test is canonical; drop from train/val)
  4. MinHash LSH near-dup (char 3-gram, Jaccard>=0.8): train rows matching any
     val/test row are dropped -- this catches FiReCS<->Shopee overlap, both
     were scraped from Shopee PH
"""

import argparse
import json
import random
from collections import Counter
from pathlib import Path

import pandas as pd
from datasets import load_dataset
from datasketch import MinHash, MinHashLSH

from langid import guess_lang
from normalize import normalize

ROOT = Path(__file__).resolve().parent.parent
LABELS = {0: "negative", 1: "neutral", 2: "positive"}
SOURCE_PRIORITY = {"firecs": 0, "tweeteval": 1, "shopee": 2}  # human labels win


def log(msg):
    print(f"[prepare] {msg}", flush=True)


def load_sources(cache_dir):
    frames = []

    firecs = load_dataset("ccosme/FiReCS", cache_dir=cache_dir)
    for split in ("train", "test"):
        df = firecs[split].to_pandas()
        df = pd.DataFrame({
            "text_raw": df["review"],
            "label": df["label"].astype(int),
            "source": "firecs",
            "orig_split": split,
        })
        frames.append(df)

    tweeteval = load_dataset("cardiffnlp/tweet_eval", "sentiment", cache_dir=cache_dir)
    for split in ("train", "validation", "test"):
        df = tweeteval[split].to_pandas()
        df = pd.DataFrame({
            "text_raw": df["text"],
            "label": df["label"].astype(int),
            "source": "tweeteval",
            "orig_split": split,
        })
        frames.append(df)

    shopee = load_dataset("scaredmeow/shopee-reviews-tl-stars", cache_dir=cache_dir)
    star_map = {0: 0, 1: 0, 2: 1, 3: 2, 4: 2}  # 1-2 stars neg, 3 neu, 4-5 pos
    for split in ("train", "validation"):  # official shopee test left unused
        df = shopee[split].to_pandas()
        df = pd.DataFrame({
            "text_raw": df["text"],
            "label": df["label"].map(star_map).astype(int),
            "source": "shopee",
            "orig_split": split,
        })
        frames.append(df)

    return pd.concat(frames, ignore_index=True)


def assign_split(df, seed):
    """Map (source, orig_split) to our train/val/test policy."""
    rng = random.Random(seed)
    split = pd.Series(index=df.index, dtype=object)

    firecs_train = df[(df.source == "firecs") & (df.orig_split == "train")]
    val_idx = set()
    for label in LABELS:
        idx = list(firecs_train[firecs_train.label == label].index)
        rng.shuffle(idx)
        val_idx.update(idx[: int(0.15 * len(idx))])
    split.loc[firecs_train.index] = "train"
    split.loc[list(val_idx)] = "val"

    split.loc[df[(df.source == "firecs") & (df.orig_split == "test")].index] = "test"
    split.loc[df[(df.source == "tweeteval") & (df.orig_split == "train")].index] = "train"
    split.loc[df[(df.source == "tweeteval") & (df.orig_split == "validation")].index] = "val"
    split.loc[df[(df.source == "tweeteval") & (df.orig_split == "test")].index] = "test"
    split.loc[df[df.source == "shopee"].index] = "train"
    df = df.copy()
    df["split"] = split
    return df


def exact_dedup(df, stats):
    """Within-split exact dedup. Conflicting-label groups are dropped entirely
    in val/test; in train the highest-priority source wins (human > weak),
    same-source conflicts are dropped."""
    keep = []
    for split_name, grp in df.groupby("split"):
        for _, g in grp.groupby("text"):
            if g.label.nunique() > 1:
                if split_name == "train":
                    g = g.sort_values(key=lambda s: s.map(SOURCE_PRIORITY), by="source")
                    top = g[g.source == g.iloc[0].source]
                    if top.label.nunique() == 1:
                        keep.append(top.index[0])
                # val/test conflicting gold -> drop group
            else:
                keep.append(g.index[0])
    out = df.loc[sorted(set(keep))]
    for split_name in df.split.unique():
        stats[f"exact_dedup_removed_{split_name}"] = int(
            (df.split == split_name).sum() - (out.split == split_name).sum()
        )
    return out


def cross_split_dedup(df, stats):
    test_texts = set(df[df.split == "test"].text)
    val_texts = set(df[df.split == "val"].text)
    drop_val = df[(df.split == "val") & df.text.isin(test_texts)].index
    drop_train = df[
        (df.split == "train") & df.text.isin(test_texts | val_texts)
    ].index
    stats["cross_split_exact_removed_val"] = len(drop_val)
    stats["cross_split_exact_removed_train"] = len(drop_train)
    return df.drop(index=list(drop_val) + list(drop_train))


def _minhash(text, num_perm=128):
    m = MinHash(num_perm=num_perm)
    for i in range(max(len(text) - 2, 1)):
        m.update(text[i : i + 3].encode("utf8"))
    return m


def near_dedup(df, stats, threshold=0.8):
    """Drop train rows near-duplicating any val/test row (MinHash, char 3-grams)."""
    lsh = MinHashLSH(threshold=threshold, num_perm=128)
    eval_df = df[df.split.isin(["val", "test"])]
    for idx, text in eval_df.text.items():
        lsh.insert(str(idx), _minhash(text))
    drop, examples = [], []
    train_df = df[df.split == "train"]
    for idx, text in train_df.text.items():
        hits = lsh.query(_minhash(text))
        if hits:
            drop.append(idx)
            if len(examples) < 10:
                other = eval_df.loc[int(hits[0])]
                examples.append(
                    (df.loc[idx, "source"], text[:80], other.source, other.text[:80])
                )
    by_source = Counter(df.loc[drop, "source"])
    stats["near_dup_removed_train"] = len(drop)
    stats["near_dup_removed_train_by_source"] = dict(by_source)
    stats["near_dup_examples"] = examples
    return df.drop(index=drop)


def apply_caps(df, stats, tweeteval_cap, shopee_cap_per_class, seed):
    """Stratified caps applied after dedup so caps land on clean data."""
    rng = random.Random(seed)
    drop = []
    te = df[(df.split == "train") & (df.source == "tweeteval")]
    for label in LABELS:
        idx = list(te[te.label == label].index)
        rng.shuffle(idx)
        quota = int(tweeteval_cap * len(idx) / len(te))  # keep original class mix
        drop.extend(idx[quota:])
    sh = df[(df.split == "train") & (df.source == "shopee")]
    for label in LABELS:
        idx = list(sh[sh.label == label].index)
        rng.shuffle(idx)
        drop.extend(idx[shopee_cap_per_class:])
    df2 = df.drop(index=drop)
    stats["cap_removed_tweeteval"] = int(
        len(te) - ((df2.split == "train") & (df2.source == "tweeteval")).sum()
    )
    stats["cap_removed_shopee"] = int(
        len(sh) - ((df2.split == "train") & (df2.source == "shopee")).sum()
    )
    return df2


def tokenizer_fertility(df, sample_per_lang=500, seed=42):
    """Tokens per whitespace word, per language bucket, per candidate tokenizer."""
    try:
        from transformers import AutoTokenizer
    except ImportError:
        return None
    candidates = {
        "xlm-r (cardiffnlp)": "cardiffnlp/twitter-xlm-roberta-base-sentiment",
        "roberta-tagalog": "jcblaise/roberta-tagalog-base",
        "distil-mbert": "distilbert-base-multilingual-cased",
    }
    rows = []
    rng = random.Random(seed)
    for name, repo in candidates.items():
        try:
            tok = AutoTokenizer.from_pretrained(repo)
        except Exception as exc:  # offline etc.
            log(f"fertility: skipping {name}: {exc}")
            continue
        for lang in ("tl", "mix", "en"):
            texts = df[df.lang == lang].text.tolist()
            texts = rng.sample(texts, min(sample_per_lang, len(texts)))
            words = sum(len(t.split()) for t in texts)
            tokens = sum(len(tok.encode(t, add_special_tokens=False)) for t in texts)
            rows.append({"tokenizer": name, "lang": lang,
                         "tokens_per_word": round(tokens / max(words, 1), 3)})
    return pd.DataFrame(rows)


def write_audit(df, stats, fertility, out_path, seed):
    def tab(t):
        return t.to_markdown() + "\n\n"

    lines = ["# Data audit\n\n"]
    lines.append("## Final split sizes\n\n")
    lines.append(tab(df.pivot_table(index="source", columns="split", values="text",
                                    aggfunc="count", fill_value=0, margins=True)))
    lines.append("## Label distribution (rows: source/split)\n\n")
    t = df.pivot_table(index=["split", "source"], columns="label", values="text",
                       aggfunc="count", fill_value=0)
    t.columns = [LABELS[c] for c in t.columns]
    lines.append(tab(t))
    lines.append("## Language (heuristic) x source\n\n")
    lines.append(tab(pd.crosstab(df.source, df.lang)))
    lines.append("## Label x language (train) — check for language->label confounds\n\n")
    tr = df[df.split == "train"]
    t = pd.crosstab(tr.lang, tr.label, normalize="index").round(3)
    t.columns = [LABELS[c] for c in t.columns]
    lines.append(tab(t))
    lines.append("## Text length (words) per source\n\n")
    lens = df.text.str.split().str.len()
    g = lens.groupby(df.source)
    t = pd.DataFrame({"mean": g.mean(), "p50": g.median(), "p90": g.quantile(0.9),
                      "p99": g.quantile(0.99), "max": g.max()}).round(1)
    lines.append(tab(t))
    lines.append("## Dedup / contamination counts\n\n```json\n")
    lines.append(json.dumps({k: v for k, v in stats.items() if k != "near_dup_examples"},
                            indent=2, default=str))
    lines.append("\n```\n\n")
    if stats.get("near_dup_examples"):
        lines.append("### Near-dup examples removed from train (first 10)\n\n")
        for src, t1, esrc, t2 in stats["near_dup_examples"]:
            lines.append(f"- train[{src}] `{t1}` ~ {esrc}-eval `{t2}`\n")
        lines.append("\n")
    if fertility is not None and len(fertility):
        lines.append("## Tokenizer fertility (tokens per word; lower = faster & better fit)\n\n")
        lines.append(tab(fertility.pivot(index="tokenizer", columns="lang",
                                         values="tokens_per_word")))
    lines.append("## Spot-check sample (30 rows, seeded)\n\n")
    sample = df.sample(30, random_state=seed)[["source", "split", "lang", "label", "text"]]
    sample["label"] = sample.label.map(LABELS)
    sample["text"] = sample.text.str.slice(0, 120)
    lines.append(tab(sample.reset_index(drop=True)))
    out_path.write_text("".join(lines))
    log(f"audit written to {out_path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--tweeteval-train-cap", type=int, default=16000)
    ap.add_argument("--shopee-cap-per-class", type=int, default=3000)
    ap.add_argument("--min-chars", type=int, default=3)
    args = ap.parse_args()

    stats = {}
    cache = str(ROOT / "data" / "raw")
    log("downloading datasets...")
    df = load_sources(cache)
    stats["loaded_rows"] = len(df)

    log("normalizing...")
    df["text"] = df.text_raw.map(normalize)
    short = df.text.str.len() < args.min_chars
    stats["dropped_empty_or_short"] = int(short.sum())
    df = df[~short]

    df = assign_split(df, args.seed)
    log("exact dedup within splits...")
    df = exact_dedup(df, stats)
    log("cross-split exact dedup...")
    df = cross_split_dedup(df, stats)
    log("MinHash near-dup scan (train vs val+test)...")
    df = near_dedup(df, stats)
    log("applying stratified caps...")
    df = apply_caps(df, stats, args.tweeteval_train_cap,
                    args.shopee_cap_per_class, args.seed)

    df["lang"] = df.text.map(guess_lang)
    df["n_words"] = df.text.str.split().str.len()

    out_dir = ROOT / "data" / "processed"
    out_dir.mkdir(parents=True, exist_ok=True)
    cols = ["text", "label", "source", "lang"]
    for split in ("train", "val", "test"):
        part = df[df.split == split][cols].reset_index(drop=True)
        part.to_parquet(out_dir / f"{split}.parquet")
        log(f"{split}: {len(part)} rows -> {out_dir / f'{split}.parquet'}")

    # hard guarantees
    train_texts = set(df[df.split == "train"].text)
    eval_texts = set(df[df.split != "train"].text)
    assert not (train_texts & eval_texts), "train/eval exact overlap survived!"
    vt = df[df.split == "val"].text
    assert not (set(vt) & set(df[df.split == "test"].text)), "val/test overlap!"

    fertility = tokenizer_fertility(df)
    (ROOT / "reports").mkdir(exist_ok=True)
    write_audit(df, stats, fertility, ROOT / "reports" / "data_audit.md", args.seed)
    log("done.")


if __name__ == "__main__":
    main()
