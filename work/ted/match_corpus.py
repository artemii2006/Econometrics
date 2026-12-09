"""Match publicly released parallel sentences to TED IDs without approximate titles."""
import collections
import json
import re
import unicodedata
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
TOKEN = re.compile(r"[^\W\d_]+(?:['’][^\W\d_]+)*", re.UNICODE)

def norm(text):
    text = unicodedata.normalize('NFKC', str(text)).replace('’', "'")
    return ' '.join(TOKEN.findall(text.lower()))

def main():
    d = pd.read_pickle(ROOT / 'english.pkl').reset_index(drop=True)
    texts = [norm(t) for t in d.transcript]
    inverted = collections.defaultdict(set)
    for i, t in enumerate(texts):
        for w in set(t.split()):
            inverted[w].add(i)
    with zipfile.ZipFile(ROOT / 'en_de_download') as z:
        raw = z.read('en_de.txt').decode('utf-8-sig')
    blocks = [b.splitlines() for b in re.split(r'\r?\n\s*\r?\n', raw.strip())]
    pairs = [b for b in blocks if len(b) == 2]
    labels = np.full(len(pairs), -1, dtype=int)
    for j, (en, de) in enumerate(pairs):
        q = norm(en)
        words = q.split()
        if len(words) < 6:
            continue
        choices = sorted({w for w in words if w in inverted}, key=lambda w: len(inverted[w]))
        if len(choices) < 3:
            continue
        candidates = set(inverted[choices[0]])
        for w in choices[1:4]:
            candidates.intersection_update(inverted[w])
        matches = [i for i in candidates if f' {q} ' in f' {texts[i]} ']
        if len(matches) == 1:
            labels[j] = matches[0]
        if j % 50000 == 0:
            print('matched', j, flush=True)
    anchors = labels >= 0
    # Short / punctuation-edited pairs are accepted only between two identical anchors.
    left = np.maximum.accumulate(np.where(anchors, np.arange(len(labels)), -1))
    right = np.minimum.accumulate(np.where(anchors, np.arange(len(labels)), len(labels))[::-1])[::-1]
    filled = 0
    for j in np.flatnonzero(~anchors):
        l, r = left[j], right[j]
        if l >= 0 and r < len(labels) and r - l <= 30 and labels[l] == labels[r]:
            labels[j] = labels[l]
            filled += 1
    grouped = collections.defaultdict(list)
    for j, label in enumerate(labels):
        if label >= 0:
            grouped[label].append(j)
    records = []
    for label, indices in grouped.items():
        row = d.iloc[label].to_dict()
        row['transcript_original_en'] = row.pop('transcript')
        row['transcript_en'] = ' '.join(pairs[j][0] for j in indices)
        row['transcript_de'] = ' '.join(pairs[j][1] for j in indices)
        row['parallel_pairs'] = len(indices)
        row['exact_anchor_pairs'] = int(anchors[indices].sum())
        orig_words = texts[label].split()
        paired_words = norm(row['transcript_en']).split()
        row['en_length_ratio'] = len(paired_words) / max(len(orig_words), 1)
        # Fraction of original 5-grams found in matched English; catches fragments/duplicates.
        original_grams = {tuple(orig_words[k:k+5]) for k in range(len(orig_words)-4)}
        paired_grams = {tuple(paired_words[k:k+5]) for k in range(len(paired_words)-4)}
        row['en_ngram_coverage'] = len(original_grams & paired_grams) / max(len(original_grams), 1)
        records.append(row)
    out = pd.DataFrame(records)
    out.to_pickle(ROOT / 'paired_all.pkl')
    kept = out[(out.native_lang == 'en') & (out.en_length_ratio.between(.85, 1.15))
               & (out.en_ngram_coverage >= .85) & (out.exact_anchor_pairs >= 10)].copy()
    kept.to_pickle(ROOT / 'paired_clean.pkl')
    audit = {'english_rows': len(d), 'parallel_blocks': len(blocks),
             'malformed_blocks_excluded': len(blocks)-len(pairs),
             'exact_unique_anchor_pairs': int(anchors.sum()), 'neighbor_filled_pairs': filled,
             'matched_talks_before_filters': len(out), 'matched_talks_after_filters': len(kept),
             'filters': 'native_lang=en; .85<=English length ratio<=1.15; original English 5-gram coverage>=.85; >=10 exact unique anchors',
             'coverage_summary': kept.en_ngram_coverage.describe().to_dict(),
             'ratio_summary': kept.en_length_ratio.describe().to_dict()}
    (ROOT / 'match_audit.json').write_text(json.dumps(audit, indent=2))
    print(json.dumps(audit, indent=2))

if __name__ == '__main__':
    main()
