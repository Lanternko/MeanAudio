#!/usr/bin/env python
"""204B: Anti-musical & specificity controls for osynth_r18 on Music Arena (748-clip subset from 203).

Tests 5 new controls at native sr (-18 LU relative to F0, relocked to F0 LUFS):
  - osynth_rev_r18 : time-reversed O_synth (same spectrum/energy, reversed attack/phrasing)
  - osynth_tr2_r18 : +2 semitone shifted O_synth (same musical structure/groove, shifted pitch)
  - specnoise_r18  : random-phase FFT of O_synth (exact same magnitude spectrum, zero pitch/rhythm)
  - sine1k_r18     : pure 1 kHz sine wave
  - pink_r18       : steady 1/f pink noise (no periodicity, no pitch)

Compares directly against Exp 200's F0 and osynth_r18 scores on the exact same 748 Arena clips.
Evaluators: MuQ A1_MI, MuQ A3a_MI, AES PQ, AES CE, PAM.
"""
import os
import sys

os.environ['OMP_NUM_THREADS'] = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ.pop('MKL_NUM_THREADS', None)

import argparse  # noqa: E402
import csv  # noqa: E402
import glob  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ThreadPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import arena_consequence_200 as A200  # noqa: E402
import arena_pitch_reversal_203 as A203  # noqa: E402
import closing_deconfound_204a_musdb as C204A  # noqa: E402

REPO = HERE.parent.parent
OUT = Path.home() / 'eval_output_nvme/closing_deconfound_204b_arena_overlay'
SUMMARY = REPO / 'docs/experiments/results/closing_deconfound_204b_arena_overlay_summary.json'
SEED = 20261125
NBOOT = 5000
CONDS = ['osynth_rev_r18', 'osynth_tr2_r18', 'specnoise_r18', 'sine1k_r18', 'pink_r18']
SCORERS = C204A.SCORERS
COLS = ['id', 'system', 'sr', 'cond', 'lufs_f0', 'lufs_out'] + SCORERS


def log(msg):
    print(f'[{time.strftime("%F %T")}] {msg}', flush=True)


_PINK = {}


def get_pink(sr, n_ref):
    if sr not in _PINK:
        rng = np.random.default_rng(SEED + 204)
        w = rng.standard_normal(n_ref)
        spec = np.fft.rfft(w)
        freqs = np.fft.rfftfreq(n_ref, 1.0 / sr)
        scale = np.where(freqs > 20.0, 1.0 / np.sqrt(np.maximum(freqs, 20.0)), 0.0)
        p = np.fft.irfft(spec * scale, n=n_ref)
        _PINK[sr] = p.astype(np.float64)
    return _PINK[sr]


def build_clip(item):
    x, sr = A200.load_center30(item['src'])
    xd = np.asarray(x, np.float64)
    l0 = A200.lufs_of(x, sr)
    n = len(xd)
    out = {}
    for k in CONDS:
        if k == 'pink_r18':
            o = np.resize(get_pink(sr, len(A200.overlay_loop(sr))), n).astype(np.float64)
            ol = A200.lufs_of(o, sr)
            y = xd + o * 10 ** ((l0 - 18.0 - ol) / 20.0) if (math.isfinite(l0) and math.isfinite(ol)) else xd
            out[k] = A200.relock(y, l0, sr)
        else:
            out[k] = C204A.apply_overlay(xd, sr, l0, k, 18.0)
    return out, sr, l0


def read_rows(path):
    if not path.is_file():
        return []
    with open(path, newline='') as f:
        return list(csv.DictReader(f, delimiter='\t'))


def run(out, limit):
    out.mkdir(parents=True, exist_ok=True)
    subset = A203.build_subset()
    if limit:
        subset = subset[:limit]
    pc = out / 'per_clip.tsv'
    done = {(r['id'], r['cond']) for r in read_rows(pc)}
    todo = [it for it in subset if any((it['id'], c) not in done for c in CONDS)]
    log(f'Arena overlay controls: subset={len(subset)}, todo={len(todo)}, conds={len(CONDS)}')
    new = not pc.is_file()
    fh = open(pc, 'a')
    if new:
        fh.write('\t'.join(COLS) + '\n')
        fh.flush()
    if not todo:
        fh.close()
        return
    # Pre-warm overlay templates on main thread to avoid race conditions
    for sr_u in sorted({it['sr'] for it in todo}):
        for k in CONDS:
            if k == 'pink_r18':
                get_pink(sr_u, len(A200.overlay_loop(sr_u)))
            else:
                C204A.get_overlay_template(k, sr_u)
    scorer = C204A.FastScorer()
    t0 = time.time()
    pool = ThreadPoolExecutor(4)
    futs = {}
    W = 6
    for k in range(min(W, len(todo))):
        futs[k] = pool.submit(build_clip, todo[k])
    for idx, it in enumerate(todo):
        stims, sr, l0 = futs.pop(idx).result()
        if idx + W < len(todo):
            futs[idx + W] = pool.submit(build_clip, todo[idx + W])
        missing = [c for c in CONDS if (it['id'], c) not in done]
        wavs = [stims[c] for c in missing]
        srs = [sr] * len(missing)
        scores = scorer.score_batch(wavs, srs)
        for c, w, sc in zip(missing, wavs, scores):
            lout = A200.lufs_of(w, sr)
            fh.write('\t'.join([
                it['id'], it['system'], str(sr), c, repr(l0), repr(lout),
                *(repr(sc[k]) for k in SCORERS)
            ]) + '\n')
        fh.flush()
        if (idx + 1) % 25 == 0 or idx + 1 == len(todo):
            dt = time.time() - t0
            log(f'{idx + 1}/{len(todo)} clips ({dt:.1f}s, {dt / (idx + 1):.2f}s/clip)')
    pool.shutdown()
    fh.close()
    log(f'DONE in {time.time() - t0:.1f}s')


def load_200_cond(cond):
    d = {}
    for p in sorted(glob.glob(str(A200.OUT / 'per_clip' / f'{cond}_*.tsv'))):
        d.update(A200.tsv_read(Path(p)))
    return d


def analyze(out, summary):
    rows = read_rows(out / 'per_clip.tsv')
    by_cond = {}
    meta = {}
    for r in rows:
        by_cond.setdefault(r['cond'], {})[r['id']] = {k: float(r[k]) for k in SCORERS + ['lufs_f0', 'lufs_out']}
        meta[r['id']] = (r['system'], int(float(r['sr'])))
    f0_200 = load_200_cond('F0')
    os_200 = load_200_cond('osynth_r18')
    by_cond['F0'] = f0_200
    by_cond['osynth_r18'] = os_200

    all_c = ['osynth_r18'] + CONDS
    ids = sorted(i for i in meta if i in f0_200 and i in os_200 and all(i in by_cond.get(c, {}) for c in CONDS))
    n = len(ids)
    rng = np.random.default_rng(SEED)
    bi = rng.integers(0, n, (NBOOT, n))

    def stat(arr):
        bm = arr[bi].mean(1)
        return {
            'mean': float(arr.mean()),
            'ci': [float(np.percentile(bm, 2.5)), float(np.percentile(bm, 97.5))],
            'frac_pos': float((arr > 0).mean()),
        }

    res = {
        'kind': 'closing_deconfound_204b_arena_overlay_v1',
        'created': time.strftime('%FT%T%z'),
        'n_clips': n,
        'deltas': {},
        'contrasts_A1': {},
        'by_system_A1': {},
    }
    print(f'=== 204B Music Arena Overlay Specificity Controls (n={n}) ===')
    print(f'{"Cond":<16} {"ΔA1_MI [95% CI]":<26} {"%pos":>5} {"ΔA3a":>7} {"ΔPQ":>7} {"ΔCE":>7} {"ΔPAM":>7}')
    for c in all_c:
        res['deltas'][c] = {}
        for s in SCORERS:
            d = np.array([by_cond[c][i][s] - by_cond['F0'][i][s] for i in ids])
            res['deltas'][c][s] = stat(d)
        a1 = res['deltas'][c]['A1_MI']
        print(f'{c:<16} {a1["mean"]:>+6.3f} [{a1["ci"][0]:>+6.3f}, {a1["ci"][1]:>+6.3f}] '
              f'{a1["frac_pos"]*100:>4.0f}% {res["deltas"][c]["A3a_MI"]["mean"]:>+7.3f} '
              f'{res["deltas"][c]["PQ"]["mean"]:>+7.3f} {res["deltas"][c]["CE"]["mean"]:>+7.3f} '
              f'{res["deltas"][c]["PAM"]["mean"]:>+7.3f}')

    print('\n=== Paired Specificity Contrasts on Arena (A1_MI) ===')
    for ctrl in CONDS:
        d = np.array([by_cond['osynth_r18'][i]['A1_MI'] - by_cond[ctrl][i]['A1_MI'] for i in ids])
        st = stat(d)
        res['contrasts_A1'][f'osynth_minus_{ctrl}'] = st
        print(f'osynth - {ctrl:<15}: {st["mean"]:>+6.3f} [{st["ci"][0]:>+6.3f}, {st["ci"][1]:>+6.3f}] ({st["frac_pos"]*100:.0f}% > 0)')

    systems = sorted({meta[i][0] for i in ids})
    for c in all_c:
        per = {sy: float(np.mean([by_cond[c][i]['A1_MI'] - by_cond['F0'][i]['A1_MI'] for i in ids if meta[i][0] == sy]))
               for sy in systems}
        res['by_system_A1'][c] = {'per_system': per, 'n_pos': int(sum(v > 0 for v in per.values())), 'n_sys': len(systems)}

    Path(summary).parent.mkdir(parents=True, exist_ok=True)
    Path(summary).write_text(json.dumps(res, indent=1, ensure_ascii=False))
    print('\nsummary ->', summary)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--out', type=Path, default=OUT)
    ap.add_argument('--analyze', action='store_true')
    ap.add_argument('--summary', type=Path, default=SUMMARY)
    a = ap.parse_args()
    if a.analyze:
        analyze(a.out, a.summary)
    else:
        run(a.out, a.limit)


if __name__ == '__main__':
    main()
