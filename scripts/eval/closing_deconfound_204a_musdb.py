#!/usr/bin/env python
"""204A: Wideband 44.1 kHz clean human studio music (MUSDB18-HQ, 150 tracks) de-confounding control.

Tests:
  1. Low-pass dose-response ladder at native 44.1 kHz: lp12k, lp8k, lp7k, lp6k, lp5k, lp4k, lp3k, plus d16.
     Rules out "6 kHz LP just removes AI high-frequency harshness".
  2. Overlay specificity controls at native 44.1 kHz (-18 LU): osynth_r18, osynth_rev_r18, osynth_tr2_r18,
     specnoise_r18, sine1k_r18.

Evaluators: MuQ A1_MI, MuQ A3a_MI, AES PQ, AES CE, PAM.
Resumable per track; no audio files saved.
"""
import os
import sys

os.environ['OMP_NUM_THREADS'] = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ.pop('MKL_NUM_THREADS', None)

import argparse  # noqa: E402
import csv  # noqa: E402
import io  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import time  # noqa: E402
import zipfile  # noqa: E402
import zlib  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import arena_consequence_200 as A200  # noqa: E402

REPO = HERE.parent.parent
ZIP = Path('/mnt/seagate/kojiek_data/musdb18hq/musdb18hq.zip')
OUT = Path.home() / 'eval_output_nvme/closing_deconfound_204a_musdb'
SUMMARY = REPO / 'docs/experiments/results/closing_deconfound_204a_musdb_summary.json'
SEED = 20261125
NBOOT = 5000
N30 = 30
SR16 = 16000

LP_CUTOFFS = {'lp12k': 12000.0, 'lp8k': 8000.0, 'lp7k': 7000.0, 'lp6k': 6000.0,
              'lp5k': 5000.0, 'lp4k': 4000.0, 'lp3k': 3000.0}
OV_CONDS = ['osynth_r18', 'osynth_rev_r18', 'osynth_tr2_r18', 'specnoise_r18', 'sine1k_r18']
CONDS = ['F0'] + list(LP_CUTOFFS.keys()) + ['d16'] + OV_CONDS
SCORERS = ['A1_MI', 'A3a_MI', 'PQ', 'CE', 'PAM']
COLS = ['id', 'split', 'sr', 'cond', 'lufs_f0', 'lufs_out'] + SCORERS


def log(msg):
    print(f'[{time.strftime("%F %T")}] {msg}', flush=True)


# ═════════ overlay templates (cached per sr) ═════════
_TEMPLATES = {}


def get_overlay_template(kind, sr):
    key = (kind, sr)
    if key in _TEMPLATES:
        return _TEMPLATES[key]
    base = A200.overlay_loop(sr).astype(np.float64)
    n = len(base)
    if kind == 'osynth_r18':
        w = base
    elif kind == 'osynth_rev_r18':
        w = base[::-1].copy()
    elif kind == 'osynth_tr2_r18':
        w = A200.fit_len(A200.rubberband(base.astype(np.float32), sr, 1.0, 2 ** (2 / 12)), n)
    elif kind == 'specnoise_r18':
        rng = np.random.default_rng(SEED + 189)
        spec = np.fft.rfft(base)
        mag = np.abs(spec)
        phases = rng.uniform(0, 2 * math.pi, size=len(spec))
        phases[0] = 0.0
        if n % 2 == 0:
            phases[-1] = 0.0
        w = np.fft.irfft(mag * np.exp(1j * phases), n=n)
    elif kind == 'sine1k_r18':
        t = np.arange(n, dtype=np.float64) / sr
        w = np.sin(2.0 * math.pi * 1000.0 * t)
    else:
        raise KeyError(kind)
    _TEMPLATES[key] = w.astype(np.float64)
    return _TEMPLATES[key]


def apply_overlay(xd, sr, lufs0, kind, rel_lu=18.0):
    n = len(xd)
    o = np.resize(get_overlay_template(kind, sr), n).astype(np.float64)
    ol = A200.lufs_of(o, sr)
    if math.isfinite(lufs0) and math.isfinite(ol):
        y = xd + o * 10 ** ((lufs0 - rel_lu - ol) / 20.0)
    else:
        y = xd
    return A200.relock(y, lufs0, sr)


def load_center30_bytes(raw_bytes):
    import soundfile as sf
    with sf.SoundFile(io.BytesIO(raw_bytes)) as f:
        sr, n = f.samplerate, f.frames
        L = N30 * sr
        if n > L:
            f.seek((n - L) // 2)
            y = f.read(L, dtype='float32', always_2d=True)
        else:
            y = f.read(dtype='float32', always_2d=True)
    return y.mean(axis=1).astype(np.float32), sr


def build_all_conds(x, sr):
    import soxr
    from muq_lowpass_probe_20261028 import lp
    xd = np.asarray(x, np.float64)
    l0 = A200.lufs_of(x, sr)
    out = {'F0': (x, sr)}
    for k, hz in LP_CUTOFFS.items():
        out[k] = (A200.relock(lp(xd, sr, hz), l0, sr), sr)
    x16 = soxr.resample(x, sr, SR16, quality='HQ').astype(np.float32)
    out['d16'] = (A200.relock(x16, l0, SR16), SR16)
    for k in OV_CONDS:
        out[k] = (apply_overlay(xd, sr, l0, k, 18.0), sr)
    return out, l0


class FastScorer:
    def __init__(self):
        import torch
        from muq_gen_steer_179_score import muq_hf_cache, standard_hf_cache
        import newmetrics_muqeval as NMQ
        import newmetrics_pam
        self.torch = torch
        with muq_hf_cache():
            NMQ._load('A1', 'cuda')
            NMQ._load('A3a', 'cuda')
            newmetrics_pam._load('cuda')
        with standard_hf_cache():
            import audiobox_aesthetics.infer as aes_infer
            import eval_metrics as EM
            aes_infer.read_wav = EM._read_wav_sf
            self.aes = aes_infer.AesPredictor(checkpoint_pth=None, batch_size=32)
        self.NMQ = NMQ
        self.PAM = newmetrics_pam

    def score_batch(self, wavs, srs):
        torch = self.torch
        n = len(wavs)
        a1s, a3s, pqs, ces, pams = [], [], [], [], []
        for w, sr in zip(wavs, srs):
            a1s.append(float(self.NMQ.score_muqeval(w, sr, 'A1')['MI']))
            a3s.append(float(self.NMQ.score_muqeval(w, sr, 'A3a')['MI']))
        for s in range(0, n, 32):
            items = [{'path': torch.from_numpy(np.ascontiguousarray(w))[None], 'sample_rate': sr}
                     for w, sr in zip(wavs[s:s + 32], srs[s:s + 32])]
            try:
                rows = self.aes.forward(items)
            except Exception:  # noqa: BLE001
                rows = [self.aes.forward([it])[0] for it in items]
            for r in rows:
                pqs.append(float(r['PQ']))
                ces.append(float(r['CE']))
        for w, sr in zip(wavs, srs):
            pams.append(float(self.PAM.score_pam(w, sr=sr)['pam']))
        out = []
        for i in range(n):
            rec = {'A1_MI': a1s[i], 'A3a_MI': a3s[i], 'PQ': pqs[i], 'CE': ces[i], 'PAM': pams[i]}
            if not all(math.isfinite(v) for v in rec.values()):
                raise RuntimeError(f'non-finite score {rec}')
            out.append(rec)
        return out


def read_rows(path):
    if not path.is_file():
        return []
    with open(path, newline='') as f:
        return list(csv.DictReader(f, delimiter='\t'))


def run(out, limit):
    out.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(ZIP) as zf:
        mixes = sorted(n for n in zf.namelist() if n.endswith('/mixture.wav'))
    if limit:
        mixes = mixes[:limit]
    pc = out / 'per_clip.tsv'
    done = {(r['id'], r['cond']) for r in read_rows(pc)}
    todo = [m for m in mixes if any((m, c) not in done for c in CONDS)]
    log(f'MUSDB18-HQ tracks={len(mixes)}, todo={len(todo)}, conds={len(CONDS)}')
    new = not pc.is_file()
    fh = open(pc, 'a')
    if new:
        fh.write('\t'.join(COLS) + '\n')
        fh.flush()
    if not todo:
        fh.close()
        return
    scorer = FastScorer()
    t0 = time.time()
    with zipfile.ZipFile(ZIP) as zf:
        for idx, m in enumerate(todo):
            split = m.split('/')[0]
            raw = zf.read(m)
            x, sr = load_center30_bytes(raw)
            stims, l0 = build_all_conds(x, sr)
            missing_conds = [c for c in CONDS if (m, c) not in done]
            wavs = [stims[c][0] for c in missing_conds]
            srs = [stims[c][1] for c in missing_conds]
            scores = scorer.score_batch(wavs, srs)
            for c, w, csr, sc in zip(missing_conds, wavs, srs, scores):
                lout = A200.lufs_of(w, csr)
                fh.write('\t'.join([
                    m, split, str(csr), c, repr(l0), repr(lout),
                    *(repr(sc[k]) for k in SCORERS)
                ]) + '\n')
            fh.flush()
            if (idx + 1) % 10 == 0 or idx + 1 == len(todo):
                dt = time.time() - t0
                log(f'{idx + 1}/{len(todo)} tracks ({dt:.1f}s, {dt / (idx + 1):.2f}s/track)')
    fh.close()
    log(f'DONE in {time.time() - t0:.1f}s')


def analyze(out, summary):
    rows = read_rows(out / 'per_clip.tsv')
    by_cond = {}
    for r in rows:
        by_cond.setdefault(r['cond'], {})[r['id']] = {k: float(r[k]) for k in SCORERS + ['lufs_f0', 'lufs_out']}
    ids = sorted(i for i in by_cond.get('F0', {}) if all(i in by_cond.get(c, {}) for c in CONDS))
    n = len(ids)
    rng = np.random.default_rng(SEED)
    bi = rng.integers(0, n, (NBOOT, n))

    def stat(arr):
        m = float(arr.mean())
        bm = arr[bi].mean(1)
        return {
            'mean': m,
            'ci': [float(np.percentile(bm, 2.5)), float(np.percentile(bm, 97.5))],
            'frac_pos': float((arr > 0).mean()),
        }

    res = {
        'kind': 'closing_deconfound_204a_musdb_v1',
        'created': time.strftime('%FT%T%z'),
        'n_tracks': n,
        'f0_means': {s: float(np.mean([by_cond['F0'][i][s] for i in ids])) for s in SCORERS},
        'deltas': {},
    }
    print(f'=== 204A MUSDB18-HQ Native 44.1 kHz Studio Music (n={n}) ===')
    print('F0 means:', {k: round(v, 3) for k, v in res['f0_means'].items()})
    print(f'\n{"Cond":<16} {"ΔA1_MI [95% CI]":<26} {"%pos":>5} {"ΔA3a":>7} {"ΔPQ":>7} {"ΔCE":>7} {"ΔPAM":>7} {"LUFSerr":>7}')
    for c in CONDS:
        if c == 'F0':
            continue
        res['deltas'][c] = {}
        for s in SCORERS:
            d = np.array([by_cond[c][i][s] - by_cond['F0'][i][s] for i in ids])
            res['deltas'][c][s] = stat(d)
        lerr = np.array([by_cond[c][i]['lufs_out'] - by_cond[c][i]['lufs_f0'] for i in ids])
        res['deltas'][c]['lufs_err_mean'] = float(lerr.mean())
        a1 = res['deltas'][c]['A1_MI']
        print(f'{c:<16} {a1["mean"]:>+6.3f} [{a1["ci"][0]:>+6.3f}, {a1["ci"][1]:>+6.3f}] '
              f'{a1["frac_pos"]*100:>4.0f}% {res["deltas"][c]["A3a_MI"]["mean"]:>+7.3f} '
              f'{res["deltas"][c]["PQ"]["mean"]:>+7.3f} {res["deltas"][c]["CE"]["mean"]:>+7.3f} '
              f'{res["deltas"][c]["PAM"]["mean"]:>+7.3f} {lerr.mean():>+7.2f}')

    # Specificity contrasts for osynth_r18
    res['overlay_contrasts_A1'] = {}
    print('\n=== Overlay Specificity Contrasts on Studio 44.1 kHz (A1_MI) ===')
    for ctrl in ('osynth_rev_r18', 'osynth_tr2_r18', 'specnoise_r18', 'sine1k_r18'):
        d = np.array([by_cond['osynth_r18'][i]['A1_MI'] - by_cond[ctrl][i]['A1_MI'] for i in ids])
        st = stat(d)
        res['overlay_contrasts_A1'][f'osynth_minus_{ctrl}'] = st
        print(f'osynth - {ctrl:<15}: {st["mean"]:>+6.3f} [{st["ci"][0]:>+6.3f}, {st["ci"][1]:>+6.3f}] ({st["frac_pos"]*100:.0f}% > 0)')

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
