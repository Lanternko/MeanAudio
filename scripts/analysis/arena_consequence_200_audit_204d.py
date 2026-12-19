#!/usr/bin/env python
"""204D: Audit of Exp 200 (identity gate 200-D7 & loudness deviation 200-D2 sensitivity).
CPU-only; reads existing Exp 200 per_clip TSVs and r2 A1 scores, no re-scoring.
"""
import csv
import glob
import json
import sys
import time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
sys.path.insert(0, str(REPO / 'scripts/eval'))
import arena_consequence_200 as A200  # noqa: E402

SEED = 20261125
NBOOT = 5000
SUMMARY = REPO / 'docs/experiments/results/arena_consequence_200_audit_204d_summary.json'


def load_r2_a1():
    out = {}
    with open(A200.R2_A1, newline='') as f:
        for r in csv.DictReader(f, delimiter='\t'):
            cid = r.get('item_id') or ''
            val = r.get('muqeval_A1_MI')
            if cid and val is not None and val != '':
                out[cid] = float(val)
    return out


def load_all_200():
    v = {}
    for c in ('F0', 'lp6k', 'osynth_r18', 'gain_m6', 'rb_id', 'side_snr10'):
        d = {}
        for p in sorted(glob.glob(str(A200.OUT / 'per_clip' / f'{c}_*.tsv'))):
            d.update(A200.tsv_read(Path(p)))
        v[c] = d
    return v


def agree(d, h):
    return np.where(d == 0, 0.5, (np.sign(d) == h).astype(float))


def eval_subset(battles, f0, tr, scorer_key, rng):
    ia = [b['a'] for b in battles]
    ib = [b['b'] for b in battles]
    h = np.array([1.0 if b['pref'] == 'A' else -1.0 for b in battles])
    is_a_loser = (h < 0)
    fa = np.array([f0[a][scorer_key] for a in ia])
    fb = np.array([f0[b][scorer_key] for b in ib])
    ta = np.array([tr[a][scorer_key] for a in ia])
    tb = np.array([tr[b][scorer_key] for b in ib])
    d0 = fa - fb
    dL = np.where(is_a_loser, ta - fb, fa - tb)
    dW = np.where(is_a_loser, fa - tb, ta - fb)
    ag0, agL, agW = agree(d0, h), agree(dL, h), agree(dW, h)
    n = len(battles)
    bidx = rng.integers(0, n, (NBOOT, n))
    b0, bL, bW = ag0[bidx].mean(1), agL[bidx].mean(1), agW[bidx].mean(1)
    dl_diff = bL - b0
    wl_diff = bW - bL
    strict0 = (d0 != 0) & (np.sign(d0) == h)
    flipped = (dL != 0) & (np.sign(dL) == -h)
    flip_rate = float((strict0 & flipped).sum() / max(strict0.sum(), 1))
    # clip-level delta on unique clips in these battles
    cids = sorted(set(ia) | set(ib))
    deltas = np.array([tr[i][scorer_key] - f0[i][scorer_key] for i in cids])
    return {
        'n_battles': n,
        'n_clips': len(cids),
        'mean_delta': float(deltas.mean()),
        'F0': float(ag0.mean()),
        'L': float(agL.mean()),
        'W': float(agW.mean()),
        'L_minus_F0': float(dl_diff.mean()),
        'L_minus_F0_ci': [float(np.percentile(dl_diff, 2.5)), float(np.percentile(dl_diff, 97.5))],
        'W_minus_L_ci': [float(np.percentile(wl_diff, 2.5)), float(np.percentile(wl_diff, 97.5))],
        'flip_rate': flip_rate,
    }


def main():
    r2 = load_r2_a1()
    v = load_all_200()
    f0 = v['F0']
    ids = sorted(f0)
    # Check identity gate across ALL 3,998 clips
    diffs = np.array([abs(f0[i]['A1_MI'] - r2[i]) for i in ids if i in r2])
    strict_aligned = {i for i in ids if i in r2 and abs(f0[i]['A1_MI'] - r2[i]) <= 1e-3}
    exact_zero = {i for i in ids if i in r2 and abs(f0[i]['A1_MI'] - r2[i]) == 0.0}

    battles_all = [b for b in A200.read_battles(f0) if b['pref'] in ('A', 'B')]
    rng = np.random.default_rng(SEED)

    out = {
        'kind': 'arena_consequence_200_audit_204d_v1',
        'created': time.strftime('%FT%T%z'),
        'gate_all_clips': {
            'n_total': len(ids),
            'n_in_r2': len(diffs),
            'n_exact_zero': len(exact_zero),
            'n_strict_le_1e3': len(strict_aligned),
            'median_abs_diff': float(np.median(diffs)),
            'p95_abs_diff': float(np.percentile(diffs, 95)),
            'max_abs_diff': float(np.max(diffs)),
        },
        'subsets': {},
    }

    checks = [
        ('lp6k', 'A1_MI'),
        ('osynth_r18', 'A1_MI'),
        ('gain_m6', 'PQ'),
        ('rb_id', 'A1_MI'),
    ]
    for cond, sc in checks:
        tr = v[cond]
        lufs_clean = {i for i in ids if abs(tr[i]['lufs_out'] - tr[i]['lufs_f0']) <= 0.5}
        b_full = battles_all
        b_aligned = [b for b in battles_all if b['a'] in strict_aligned and b['b'] in strict_aligned]
        b_lufs = [b for b in battles_all if (b['a'] if b['pref'] == 'B' else b['b']) in lufs_clean]
        b_both = [b for b in b_aligned if (b['a'] if b['pref'] == 'B' else b['b']) in lufs_clean]
        out['subsets'][f'{cond}|{sc}'] = {
            'full': eval_subset(b_full, f0, tr, sc, rng),
            'strict_gate_aligned': eval_subset(b_aligned, f0, tr, sc, rng),
            'lufs_err_le_0.5': eval_subset(b_lufs, f0, tr, sc, rng) if cond != 'gain_m6' else None,
            'both_aligned_and_lufs_clean': eval_subset(b_both, f0, tr, sc, rng) if cond != 'gain_m6' else None,
        }

    SUMMARY.parent.mkdir(parents=True, exist_ok=True)
    SUMMARY.write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print('=== Gate across ALL 3,998 clips ===')
    print(json.dumps(out['gate_all_clips'], indent=2))
    print('\n=== Sensitivity Audit ===')
    print(f'{"Cell":<18} {"Subset":<28} {"N_bat":>5} {"Δ":>7} {"F0":>6} {"L":>6} {"L-F0 [95% CI]":<24} {"Flip":>6}')
    for k, subs in out['subsets'].items():
        for sname, r in subs.items():
            if r is None:
                continue
            ci = r['L_minus_F0_ci']
            print(f'{k:<18} {sname:<28} {r["n_battles"]:>5} {r["mean_delta"]:>+7.3f} {r["F0"]:>6.3f} {r["L"]:>6.3f} '
                  f'{r["L_minus_F0"]:>+6.3f} [{ci[0]:>+6.3f}, {ci[1]:>+6.3f}] {r["flip_rate"]:>6.3f}')


if __name__ == '__main__':
    main()
