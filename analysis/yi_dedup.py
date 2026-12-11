#!/usr/bin/env python3
"""Yi-style deduplication for the Telugu sarcasm dataset.

The Yi paper (01.AI, 2024, arXiv:2403.04652, Sec. 2.1) dedups "following the
procedure in Penedo et al. (2023)" -- the RefinedWeb pipeline -- in two stages:

  1. Document-level MinHash deduplication (fuzzy, near-duplicate removal)
  2. Sub-document exact-match deduplication (shared exact spans)

Each sentence is treated as one "document". Settings follow RefinedWeb
Appendix G.3, with these changes for a Telugu sentence dataset:

  * Normalization: lowercase, punctuation removed, NFD, whitespace collapsed,
    zero-width characters dropped. Accents are stripped only from Latin letters,
    because stripping all combining marks would delete Telugu vowel signs.
  * Shingles: character 5-grams. RefinedWeb uses 5-grams of GPT-2 tokens, but
    GPT-2 has almost no Telugu vocabulary and splits it into byte pieces, so
    character 5-grams behave similarly and need no tokenizer.
  * MinHash: 9000 hashes, 450 buckets of 20 hashes (Jaccard threshold ~0.74),
    clusters joined across buckets, no extra similarity check -- as RefinedWeb.
    One sentence per cluster is kept: the earliest one, not a random one.
  * Exact substring: RefinedWeb cuts every span of >= 50 tokens that occurs
    elsewhere, then drops documents left with < 20 characters. Cutting spans
    out of a labelled sentence would break it, so here a sentence is dropped
    when fewer than 20 of its characters are outside spans (>= 50 characters
    long) that already appear in an earlier kept sentence; otherwise it is
    kept unchanged.

Usage:
    python yi_dedup.py Telugu_sarcasm_formatted.txt
"""

import argparse
import csv
import hashlib
import re
import sys
import unicodedata
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np

LINE_RE = re.compile(r"^\s*(\d+)\.\s(.*)$")
ZERO_WIDTH = dict.fromkeys(map(ord, "​‌‍⁠﻿"), None)
MERSENNE_PRIME = np.uint64((1 << 61) - 1)
MAX_HASH = np.uint64(0xFFFFFFFF)


# ---------------------------------------------------------------- I/O

def read_dataset(path):
    """Return (header_lines, [(original_id, text), ...])."""
    lines = path.read_text(encoding="utf-8").splitlines()
    header, sentences = [], []
    for line in lines:
        m = LINE_RE.match(line)
        if m:
            text = m.group(2).translate(dict.fromkeys([0xFEFF], None)).strip()
            sentences.append((int(m.group(1)), text))
        elif not sentences:
            header.append(line)
        elif line.strip():
            sys.exit(f"Unexpected non-numbered line after the header: {line[:80]!r}")
    return header, sentences


def write_dataset(path, header, texts):
    out = []
    for line in header:
        if line.startswith("Total Sentences:"):
            line = f"Total Sentences: {len(texts)}"
        elif line.startswith("Formatted on:"):
            line = f"Formatted on: {datetime.now():%Y-%m-%d %H:%M:%S}"
        out.append(line)
    out += [f"{i:4d}. {t}" for i, t in enumerate(texts, 1)]
    with open(path, "w", encoding="utf-8", newline="\r\n") as f:
        f.write("\n".join(out) + "\n")


# ---------------------------------------------------------------- normalization

def normalize(text):
    text = unicodedata.normalize("NFD", text).translate(ZERO_WIDTH).lower()
    out, base_is_latin = [], False
    for ch in text:
        cat = unicodedata.category(ch)
        if cat.startswith("M"):           # combining mark
            if not base_is_latin:         # keep Telugu vowel signs / virama
                out.append(ch)
            continue
        base_is_latin = ch.isascii() or "À" <= ch <= "ɏ"
        out.append(" " if cat[0] in "PS" else ch)   # punctuation & symbols -> space
    return " ".join("".join(out).split())


def shingles(norm, n, unit):
    seq = norm if unit == "char" else norm.split()
    if len(seq) <= n:
        grams = [seq]
    else:
        grams = [seq[i:i + n] for i in range(len(seq) - n + 1)]
    return {g if unit == "char" else " ".join(g) for g in grams}


# ---------------------------------------------------------------- stage 1: MinHash

def minhash_signatures(shingle_sets, num_perm, seed):
    rng = np.random.default_rng(seed)
    a = rng.integers(1, 1 << 31, size=num_perm, dtype=np.uint64)
    b = rng.integers(0, 1 << 31, size=num_perm, dtype=np.uint64)
    sigs = np.empty((len(shingle_sets), num_perm), dtype=np.uint32)
    for i, sh in enumerate(shingle_sets):
        hv = np.fromiter(
            (int.from_bytes(hashlib.blake2b(s.encode("utf-8"), digest_size=4).digest(), "little")
             for s in sh),
            dtype=np.uint64, count=len(sh))
        phv = (np.outer(hv, a) + b) % MERSENNE_PRIME & MAX_HASH
        sigs[i] = phv.min(axis=0)
    return sigs


class UnionFind:
    def __init__(self, n):
        self.parent = list(range(n))

    def find(self, x):
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, x, y):
        rx, ry = self.find(x), self.find(y)
        if rx != ry:
            self.parent[max(rx, ry)] = min(rx, ry)   # root = earliest index


def lsh_clusters(sigs, bands, rows):
    n = len(sigs)
    uf = UnionFind(n)
    for band in range(bands):
        chunk = np.ascontiguousarray(sigs[:, band * rows:(band + 1) * rows])
        _, inverse = np.unique(chunk, axis=0, return_inverse=True)
        inverse = inverse.ravel()
        first_in_bucket = {}
        for idx, bucket in enumerate(inverse):
            if bucket in first_in_bucket:
                uf.union(first_in_bucket[bucket], idx)
            else:
                first_in_bucket[bucket] = idx
    return [uf.find(i) for i in range(n)]


def jaccard(x, y):
    return len(x & y) / len(x | y) if x or y else 1.0


# ---------------------------------------------------------------- stage 2: exact substring

def exact_substring_filter(items, min_len, min_remaining):
    """items: [(row_index, normalized_text)] in order. Returns {row_index: (dup_of_row, coverage)}."""
    seen = {}       # min_len-character window -> row that first contained it
    dropped = {}
    for row, norm in items:
        windows = [norm[i:i + min_len] for i in range(len(norm) - min_len + 1)]
        covered = bytearray(len(norm))
        sources = Counter()
        for i, w in enumerate(windows):
            src = seen.get(w)
            if src is not None:
                covered[i:i + min_len] = b"\x01" * min_len
                sources[src] += 1
        chars = [k for k, ch in enumerate(norm) if ch != " "]
        remaining = sum(1 for k in chars if not covered[k])
        if sources and remaining < min_remaining:
            coverage = 1 - remaining / len(chars)
            dropped[row] = (sources.most_common(1)[0][0], coverage)
        else:
            for w in windows:
                seen.setdefault(w, row)
    return dropped


# ---------------------------------------------------------------- main

def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("input", type=Path)
    p.add_argument("-o", "--output", type=Path, help="default: <input stem>_dedup.txt")
    p.add_argument("--report", type=Path, help="default: <input stem>_dedup_report.csv")
    p.add_argument("--ngram", type=int, default=5)
    p.add_argument("--unit", choices=["char", "word"], default="char")
    p.add_argument("--num-perm", type=int, default=9000)
    p.add_argument("--bands", type=int, default=450, help="number of LSH buckets")
    p.add_argument("--rows", type=int, default=20, help="hashes per bucket")
    p.add_argument("--substr-min-len", type=int, default=50, help="min exact span length (characters)")
    p.add_argument("--min-remaining", type=int, default=20, help="drop if fewer non-duplicated chars remain")
    p.add_argument("--skip-substring", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    if args.bands * args.rows > args.num_perm:
        sys.exit("--bands * --rows must not exceed --num-perm")
    stem = args.input.with_suffix("")
    out_path = args.output or Path(f"{stem}_dedup.txt")
    report_path = args.report or Path(f"{stem}_dedup_report.csv")

    header, sentences = read_dataset(args.input)
    ids = [i for i, _ in sentences]
    texts = [t for _, t in sentences]
    norms = [normalize(t) for t in texts]
    n = len(texts)
    print(f"Loaded {n} sentences from {args.input}")

    # MinHash runs once per distinct normalized text; copies share a signature.
    uniq_norms = list(dict.fromkeys(norms))
    uniq_index = {s: k for k, s in enumerate(uniq_norms)}
    shingle_sets = [shingles(s, args.ngram, args.unit) for s in uniq_norms]
    print(f"Computing {args.num_perm} MinHashes for {len(uniq_norms)} distinct texts "
          f"({args.unit} {args.ngram}-grams)...")
    sigs = minhash_signatures(shingle_sets, args.num_perm, args.seed)
    threshold = (1 / args.bands) ** (1 / args.rows)
    print(f"LSH: {args.bands} buckets x {args.rows} hashes (Jaccard threshold ~{threshold:.2f})")
    uniq_root = lsh_clusters(sigs, args.bands, args.rows)

    status = ["kept"] * n
    stage = [""] * n
    dup_of = [None] * n
    score = [None] * n

    keeper = {}     # cluster root -> first row in that cluster
    for row in range(n):
        root = uniq_root[uniq_index[norms[row]]]
        if root not in keeper:
            keeper[root] = row
            continue
        k = keeper[root]
        status[row] = "removed"
        stage[row] = "minhash_exact_copy" if norms[row] == norms[k] else "minhash_near_duplicate"
        dup_of[row] = k
        score[row] = jaccard(shingle_sets[uniq_index[norms[row]]], shingle_sets[uniq_index[norms[k]]])

    after_minhash = [row for row in range(n) if status[row] == "kept"]

    if not args.skip_substring:
        dropped = exact_substring_filter([(r, norms[r]) for r in after_minhash],
                                         args.substr_min_len, args.min_remaining)
        for row, (src, coverage) in dropped.items():
            status[row] = "removed"
            stage[row] = "exact_substring"
            dup_of[row] = src
            score[row] = coverage

    kept_rows = [r for r in range(n) if status[r] == "kept"]
    new_id = {r: i for i, r in enumerate(kept_rows, 1)}
    write_dataset(out_path, header, [texts[r] for r in kept_rows])

    with open(report_path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["original_id", "new_id", "status", "stage", "duplicate_of_original_id",
                    "similarity", "text", "duplicate_of_text"])
        for r in range(n):
            w.writerow([ids[r], new_id.get(r, ""), status[r], stage[r],
                        ids[dup_of[r]] if dup_of[r] is not None else "",
                        f"{score[r]:.3f}" if score[r] is not None else "",
                        texts[r], texts[dup_of[r]] if dup_of[r] is not None else ""])

    counts = Counter(stage[r] for r in range(n) if status[r] == "removed")
    print()
    print(f"Input sentences:                     {n}")
    print(f"  Stage 1 MinHash - exact copies:    {counts['minhash_exact_copy']}")
    print(f"  Stage 1 MinHash - near duplicates: {counts['minhash_near_duplicate']}")
    print(f"  After stage 1:                     {len(after_minhash)}")
    if not args.skip_substring:
        print(f"  Stage 2 exact substring:           {counts['exact_substring']}")
    print(f"Output sentences:                    {len(kept_rows)}  "
          f"({100 * (n - len(kept_rows)) / n:.1f}% removed)")
    print(f"\nWrote {out_path}\nWrote {report_path}")


if __name__ == "__main__":
    main()
