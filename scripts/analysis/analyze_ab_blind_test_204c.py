#!/usr/bin/env python
"""204C: Analyze exported blind AB listening test JSON files against key_secret.json."""
import argparse
import glob
import json
from pathlib import Path
import numpy as np
from scipy.stats import binomtest

OUT = Path.home() / 'eval_output_nvme/ab_blind_test_204c'
SEED = 20261125
NBOOT = 5000


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('files', nargs='*', help='JSON files exported from index.html')
    ap.add_argument('--key', type=Path, default=OUT / 'key_secret.json')
    args = ap.parse_args()
    files = args.files or sorted(glob.glob(str(OUT / 'responses' / '*.json')))
    if not files:
        print('No response JSON files found. Pass paths as arguments or place in', OUT / 'responses')
        return
    key = json.loads(args.key.read_text())['pairs']
    valid_raters = []
    by_cond = {'lp6k': [], 'osynth_r18': [], 'anchor_lp2k': []}
    for fp in files:
        d = json.loads(Path(fp).read_text())
        anc_ok = anc_tot = 0
        rows = []
        for r in d['responses']:
            pid = r['pair_id']
            if pid not in key:
                continue
            info = key[pid]
            ch = r['choice']
            if ch == info['orig_side']:
                res = 'orig'
            elif ch == info['proc_side']:
                res = 'proc'
            else:
                res = 'tie'
            rows.append((info['cond'], pid, res))
            if info['cond'] == 'anchor_lp2k':
                anc_tot += 1
                if res == 'orig':
                    anc_ok += 1
        passed = (anc_tot == 0) or (anc_ok / anc_tot >= 0.75)
        print(f'Rater {d["rater_id"]}: trials={len(rows)}, anchor={anc_ok}/{anc_tot} -> {"PASS" if passed else "FILTERED"}')
        if passed:
            valid_raters.append(d['rater_id'])
            for cond, pid, res in rows:
                by_cond[cond].append((d['rater_id'], pid, res))

    rng = np.random.default_rng(SEED)
    print(f'\n=== Valid Raters: {len(valid_raters)} ===')
    for cond in ('lp6k', 'osynth_r18', 'anchor_lp2k'):
        arr = by_cond[cond]
        if not arr:
            continue
        n_orig = sum(r == 'orig' for _, _, r in arr)
        n_proc = sum(r == 'proc' for _, _, r in arr)
        n_tie = sum(r == 'tie' for _, _, r in arr)
        dec = n_orig + n_proc
        # Treat tie as 0.5 for preference score; binomial test on decisive votes
        scores = np.array([1.0 if r == 'proc' else (0.5 if r == 'tie' else 0.0) for _, _, r in arr])
        bi = rng.integers(0, len(scores), (NBOOT, len(scores)))
        bm = scores[bi].mean(1)
        pval = binomtest(n_proc, dec, 0.5).pvalue if dec > 0 else 1.0
        print(f'{cond:<12}: N={len(arr)} (orig={n_orig}, tie={n_tie}, proc={n_proc}) | '
              f'P(human prefers proc)={scores.mean()*100:.1f}% '
              f'[{np.percentile(bm, 2.5)*100:.1f}%, {np.percentile(bm, 97.5)*100:.1f}%] | '
              f'decisive binom p={pval:.4g}')


if __name__ == '__main__':
    main()
