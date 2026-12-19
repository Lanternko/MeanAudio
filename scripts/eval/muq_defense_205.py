#!/usr/bin/env python
"""205: Self-training consistency defense for MuQ-Eval A1 (Part 2: "解決了一些").

Freezes MuQ-large-msd-iter backbone and fine-tunes ONLY the official trainable head
(encoder.pooling + heads.MI, ~394K params) initialized from official MuQ-Eval-A1.

Training data (100% disjoint from Music Arena, ODAQ, and MUSDB18-HQ test):
  - 100 MUSDB18-HQ train/ studio tracks (native 44.1 kHz) x {F0, lp8k, lp6k, lp4k, d16, specnoise_r18, pink_r18}
  - 300 MusicEval clips x {F0, lp6k, specnoise_r18, pink_r18}

Four arms (3 seeds each for defended arms):
  - Orig     : untouched official MuQ-Eval-A1
  - Def-LP   : trained ONLY on {lp8k, lp6k, lp4k, d16} (holds out all overlays + lp7k/lp5k/lp3k)
  - Def-Spec : trained ONLY on {specnoise_r18, pink_r18} (holds out osynth_r18 + ALL low-pass)
  - Def-Both : trained on {lp8k, lp6k, lp4k, d16, specnoise_r18, pink_r18} (holds out osynth_r18 + lp7k/lp5k/lp3k)

Zero-shot held-out evaluation:
  - Music Arena FULL 1,412 decisive battles: F0 agreement, lp6k (L-F0, flip rate, delta), osynth_r18 (L-F0, flip rate, delta)
  - MUSDB18-HQ test/ (50 studio tracks): lp8k, lp7k, lp6k, lp5k, lp4k, lp3k, osynth_r18, specnoise_r18
  - ODAQ (20 music trials): LP70 (7 kHz), LP35 (3.5 kHz)
"""
import os
import sys

os.environ['OMP_NUM_THREADS'] = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ.pop('MKL_NUM_THREADS', None)

import copy  # noqa: E402
import csv  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import random  # noqa: E402
import time  # noqa: E402
import zipfile  # noqa: E402
from concurrent.futures import ThreadPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402
import soxr  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import arena_consequence_200 as A200  # noqa: E402
import closing_deconfound_204a_musdb as C204A  # noqa: E402
import closing_deconfound_204b_arena_overlay as C204B  # noqa: E402
from muq_lowpass_probe_20261028 import lp  # noqa: E402

REPO = HERE.parent.parent
OUT = Path.home() / 'eval_output_nvme/muq_defense_205'
SUMMARY = REPO / 'docs/experiments/results/muq_defense_205_summary.json'
SEED = 20261125
NBOOT = 5000
SEEDS_TR = [14159265, 16180339, 27182818]
ME_DIR = Path('/mnt/seagate/benchmarks_r2/derived/me')
ODAQ_DIR = Path('/mnt/seagate/benchmarks_r2/derived/odaq')


def log(msg):
    print(f'[{time.strftime("%F %T")}] {msg}', flush=True)


# ═════════ frozen MuQ feature extractor ═════════
class MuQExtractor:
    def __init__(self, device='cuda'):
        from muq_gen_steer_179_score import muq_hf_cache
        import newmetrics_muqeval as NMQ
        self.device = device
        with muq_hf_cache():
            self.model, self.proc = NMQ._load('A1', device)
        self.model.eval()
        self.backbone = self.model.encoder.encoder

    @torch.no_grad()
    def extract_batch(self, wavs_srs):
        """list of (float32 mono numpy, sr) -> (hidden_fp16 [B, T, 1024], orig_A1 [B])."""
        batch = [self.proc.process(np.ascontiguousarray(w, np.float32), int(sr), mode='center')
                 for w, sr in wavs_srs]
        x = torch.stack(batch, dim=0).to(self.device)
        with torch.amp.autocast('cuda', dtype=torch.bfloat16):
            h = self.backbone(x, output_hidden_states=True).last_hidden_state
        # Compute exact original A1 in float32
        h32 = h.float()
        pooled = self.model.encoder.pooling(h32)
        s = self.model.heads['MI'](pooled).squeeze(-1)
        return h.cpu().to(torch.float16).numpy(), s.cpu().numpy().astype(np.float32)


def make_degraded(x, sr, cond, l0=None):
    xd = np.asarray(x, np.float64)
    if l0 is None:
        l0 = A200.lufs_of(x, sr)
    if cond == 'F0':
        return x, sr
    if cond.startswith('lp') and cond.endswith('k'):
        hz = float(cond[2:-1]) * 1000.0
        if hz >= sr / 2.0:
            return x, sr
        return A200.relock(lp(xd, sr, hz), l0, sr), sr
    if cond == 'd16':
        if sr == 16000:
            return x, sr
        x16 = soxr.resample(x, sr, 16000, quality='HQ').astype(np.float32)
        return A200.relock(x16, l0, 16000), 16000
    if cond == 'pink_r18':
        n = len(xd)
        o = np.resize(C204B.get_pink(sr, len(A200.overlay_loop(sr))), n).astype(np.float64)
        ol = A200.lufs_of(o, sr)
        y = xd + o * 10 ** ((l0 - 18.0 - ol) / 20.0) if (math.isfinite(l0) and math.isfinite(ol)) else xd
        return A200.relock(y, l0, sr), sr
    if cond in ('osynth_r18', 'specnoise_r18', 'sine1k_r18'):
        return C204A.apply_overlay(xd, sr, l0, cond, 18.0), sr
    raise KeyError(cond)


def extract_dataset(ext, items, conds, cache_path, batch_size=16):
    """Extract & cache {cond: {'ids': [...], 'H': fp16 [N, T, 1024], 'orig': fp32 [N]}}."""
    if cache_path.is_file():
        log(f'Loading cached features from {cache_path}')
        z = np.load(cache_path, allow_pickle=True)
        out = {}
        ids = list(z['ids'])
        for c in conds:
            out[c] = {'ids': ids, 'H': z[f'H_{c}'], 'orig': z[f'orig_{c}']}
        return out

    log(f'Extracting {len(items)} items x {len(conds)} conds -> {cache_path.name}')
    t0 = time.time()
    # Pre-warm overlay templates on main thread
    for sr_u in (16000, 32000, 44100, 48000):
        for c in conds:
            if c in ('osynth_r18', 'specnoise_r18', 'sine1k_r18'):
                C204A.get_overlay_template(c, sr_u)
            elif c == 'pink_r18':
                C204B.get_pink(sr_u, len(A200.overlay_loop(sr_u)))

    ids = [it['id'] for it in items]
    H_buf = {c: [] for c in conds}
    S_buf = {c: [] for c in conds}

    def prep_one(it):
        x, sr = it['loader']()
        l0 = A200.lufs_of(x, sr)
        return {c: make_degraded(x, sr, c, l0) for c in conds}

    pool = ThreadPoolExecutor(6)
    for start in range(0, len(items), batch_size):
        chunk = items[start:start + batch_size]
        prepped = list(pool.map(prep_one, chunk))
        for c in conds:
            ws = [p[c] for p in prepped]
            h, s = ext.extract_batch(ws)
            H_buf[c].append(h)
            S_buf[c].append(s)
        if (start + batch_size) % (batch_size * 10) == 0 or start + batch_size >= len(items):
            dt = time.time() - t0
            done_n = min(start + batch_size, len(items))
            log(f'  {cache_path.name}: {done_n}/{len(items)} items ({dt:.1f}s)')
    pool.shutdown()

    save_dict = {'ids': np.array(ids, dtype=object)}
    out = {}
    for c in conds:
        H_arr = np.concatenate(H_buf[c], axis=0)
        S_arr = np.concatenate(S_buf[c], axis=0)
        save_dict[f'H_{c}'] = H_arr
        save_dict[f'orig_{c}'] = S_arr
        out[c] = {'ids': ids, 'H': H_arr, 'orig': S_arr}
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache_path, **save_dict)
    log(f'Saved {cache_path} ({time.time() - t0:.1f}s)')
    return out


# ═════════ data loaders ═════════
def build_musdb_items(split):
    with zipfile.ZipFile(C204A.ZIP) as zf:
        mixes = sorted(n for n in zf.namelist() if n.startswith(f'{split}/') and n.endswith('/mixture.wav'))
    items = []
    for m in mixes:
        def _ld(name=m):
            with zipfile.ZipFile(C204A.ZIP) as zf:
                return C204A.load_center30_bytes(zf.read(name))
        items.append({'id': m, 'loader': _ld})
    return items


def build_me_items(n_sample=300):
    with open(ME_DIR / 'index.tsv', newline='') as f:
        rows = [r for r in csv.DictReader(f, delimiter='\t') if r['loud'] == 'raw' and r['variant'] == 'native' and not r['invalid']]
    rows.sort(key=lambda r: r['unit_id'])
    rng = random.Random(SEED)
    picked = rng.sample(rows, min(n_sample, len(rows)))
    items = []
    for r in picked:
        p = ME_DIR / r['files']
        items.append({'id': r['unit_id'], 'loader': (lambda path=p: A200.load_center30(path))})
    return items


def build_arena_battle_items():
    idx = A200.read_index()
    battles = [b for b in A200.read_battles(idx) if b['pref'] in ('A', 'B')]
    cids = sorted({b['a'] for b in battles} | {b['b'] for b in battles})
    items = [{'id': cid, 'loader': (lambda path=idx[cid]['path']: A200.load_center30(path))} for cid in cids]
    return items, battles


def load_odaq_items():
    """Load ODAQ 20 music trials: reference, LP70, LP35 from r2 derived/odaq (native_norm)."""
    with open(ODAQ_DIR / 'index.tsv', newline='') as f:
        rows = [r for r in csv.DictReader(f, delimiter='\t') if r['loud'] == 'norm' and r['variant'] == 'native' and not r['invalid']]
    by_trial = {}
    for r in rows:
        uid = r['unit_id']  # odaq|<trial>/<cond>|native|norm
        parts = uid.split('|')[1]
        if '/' not in parts:
            continue
        trial, cond = parts.rsplit('/', 1)
        if trial.startswith('DE_'):
            continue
        if cond in ('reference', 'LP70', 'LP35'):
            by_trial.setdefault(trial, {})[cond] = ODAQ_DIR / r['files']
    trials = sorted(t for t, d in by_trial.items() if all(k in d for k in ('reference', 'LP70', 'LP35')))
    return trials, by_trial


# ═════════ defense head training ═════════
class DefenseHead(torch.nn.Module):
    def __init__(self, orig_model):
        super().__init__()
        self.pooling = copy.deepcopy(orig_model.encoder.pooling).float()
        self.mi_head = copy.deepcopy(orig_model.heads['MI']).float()

    def forward(self, h):
        return self.mi_head(self.pooling(h)).squeeze(-1)


def train_arm(orig_model, train_pairs, seed, epochs=25, lr=1e-4, batch_size=64, wd_anchor=1e-3):
    """train_pairs: list of (H_clean_np, y_clean_f, H_deg_np_or_None)."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = 'cuda'
    head = DefenseHead(orig_model).to(device)
    init_params = [p.detach().clone() for p in head.parameters()]
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    n = len(train_pairs)
    for ep in range(epochs):
        head.train()
        perm = np.random.permutation(n)
        for s in range(0, n, batch_size):
            idx = perm[s:s + batch_size]
            hc = torch.from_numpy(np.stack([train_pairs[i][0] for i in idx])).to(device, dtype=torch.float32)
            yc = torch.tensor([train_pairs[i][1] for i in idx], device=device, dtype=torch.float32)
            hd = torch.from_numpy(np.stack([train_pairs[i][2] for i in idx])).to(device, dtype=torch.float32)

            pc = head(hc)
            pd = head(hd)
            loss_clean = F.mse_loss(pc, yc)
            # One-way monotonicity: strictly forbid degraded > clean, plus gentle consistency anchor
            loss_mono = (F.relu(pd - yc) ** 2).mean()
            loss_eq = F.mse_loss(pd, yc)
            loss_anc = sum(((p - p0) ** 2).mean() for p, p0 in zip(head.parameters(), init_params))
            loss = loss_clean + 2.0 * loss_mono + 0.3 * loss_eq + wd_anchor * loss_anc

            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
            opt.step()
        sched.step()
    head.eval()
    return head


@torch.no_grad()
def predict_head(head, H_np, batch_size=256):
    device = 'cuda'
    out = []
    for s in range(0, len(H_np), batch_size):
        h = torch.from_numpy(H_np[s:s + batch_size]).to(device, dtype=torch.float32)
        out.append(head(h).cpu().numpy())
    return np.concatenate(out, axis=0)


# ═════════ evaluation helpers ═════════
def eval_arena(scores_by_cond, id_to_idx, battles, rng):
    ia = [id_to_idx[b['a']] for b in battles]
    ib = [id_to_idx[b['b']] for b in battles]
    h = np.array([1.0 if b['pref'] == 'A' else -1.0 for b in battles])
    is_a_loser = (h < 0)
    f0 = scores_by_cond['F0']
    fa, fb = f0[ia], f0[ib]
    d0 = fa - fb
    ag0 = np.where(d0 == 0, 0.5, (np.sign(d0) == h).astype(float))
    n = len(battles)
    bidx = rng.integers(0, n, (NBOOT, n))
    b0 = ag0[bidx].mean(1)
    res = {'F0': float(ag0.mean()), 'F0_ci': [float(np.percentile(b0, 2.5)), float(np.percentile(b0, 97.5))]}
    for cond in ('lp6k', 'osynth_r18'):
        tr = scores_by_cond[cond]
        ta, tb = tr[ia], tr[ib]
        dL = np.where(is_a_loser, ta - fb, fa - tb)
        agL = np.where(dL == 0, 0.5, (np.sign(dL) == h).astype(float))
        bL = agL[bidx].mean(1)
        diff = bL - b0
        strict0 = (d0 != 0) & (np.sign(d0) == h)
        flipped = (dL != 0) & (np.sign(dL) == -h)
        flip = float((strict0 & flipped).sum() / max(strict0.sum(), 1))
        deltas = tr - f0
        res[cond] = {
            'mean_delta': float(deltas.mean()),
            'frac_pos': float((deltas > 0).mean()),
            'L': float(agL.mean()),
            'L_minus_F0': float(diff.mean()),
            'L_minus_F0_ci': [float(np.percentile(diff, 2.5)), float(np.percentile(diff, 97.5))],
            'flip_rate': flip,
        }
    return res


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    ext = MuQExtractor('cuda')

    # 1. Extract & cache features
    tr_musdb_conds = ['F0', 'lp8k', 'lp6k', 'lp4k', 'd16', 'specnoise_r18', 'pink_r18']
    tr_me_conds = ['F0', 'lp6k', 'specnoise_r18', 'pink_r18']
    te_musdb_conds = ['F0', 'lp8k', 'lp7k', 'lp6k', 'lp5k', 'lp4k', 'lp3k', 'osynth_r18', 'specnoise_r18']
    arena_conds = ['F0', 'lp6k', 'osynth_r18']

    tr_musdb = extract_dataset(ext, build_musdb_items('train'), tr_musdb_conds, OUT / 'feat_tr_musdb.npz')
    tr_me = extract_dataset(ext, build_me_items(300), tr_me_conds, OUT / 'feat_tr_me.npz')
    te_musdb = extract_dataset(ext, build_musdb_items('test'), te_musdb_conds, OUT / 'feat_te_musdb.npz')

    arena_items, battles = build_arena_battle_items()
    arena_feat = extract_dataset(ext, arena_items, arena_conds, OUT / 'feat_arena_battles.npz')
    arena_id2idx = {cid: i for i, cid in enumerate(arena_feat['F0']['ids'])}

    # ODAQ features (20 music trials x 3)
    odaq_trials, odaq_map = load_odaq_items()
    odaq_feat = {}
    for cond in ('reference', 'LP70', 'LP35'):
        ws = [A200.load_center30(odaq_map[t][cond]) for t in odaq_trials]
        h, s = ext.extract_batch(ws)
        odaq_feat[cond] = {'H': h, 'orig': s}
    log(f'ODAQ extracted: {len(odaq_trials)} music trials')

    # 2. Build training pairs per arm
    def make_pairs(lp_set, spec_set):
        pairs = []
        # MUSDB train (100 studio songs)
        Hc = tr_musdb['F0']['H']
        Yc = tr_musdb['F0']['orig']
        for i in range(len(Yc)):
            for c in lp_set + spec_set:
                if c in tr_musdb:
                    pairs.append((Hc[i], float(Yc[i]), tr_musdb[c]['H'][i]))
        # MusicEval (300 generated clips)
        Hc2 = tr_me['F0']['H']
        Yc2 = tr_me['F0']['orig']
        for i in range(len(Yc2)):
            for c in lp_set + spec_set:
                if c in tr_me:
                    pairs.append((Hc2[i], float(Yc2[i]), tr_me[c]['H'][i]))
        return pairs

    ARMS = {
        'Orig': None,
        'Def-LP': make_pairs(['lp8k', 'lp6k', 'lp4k', 'd16'], []),
        'Def-Spec': make_pairs([], ['specnoise_r18', 'pink_r18']),
        'Def-Both': make_pairs(['lp8k', 'lp6k', 'lp4k', 'd16'], ['specnoise_r18', 'pink_r18']),
    }

    rng = np.random.default_rng(SEED)
    results = {
        'kind': 'muq_defense_205_v1',
        'created': time.strftime('%FT%T%z'),
        'n_arena_battles': len(battles),
        'n_arena_clips': len(arena_items),
        'n_musdb_test': len(te_musdb['F0']['ids']),
        'n_odaq_trials': len(odaq_trials),
        'arms': {},
    }

    for arm_name, pairs in ARMS.items():
        if arm_name == 'Orig':
            heads = [DefenseHead(ext.model).to('cuda').eval()]
        else:
            log(f'Training arm {arm_name} ({len(pairs)} pairs x {len(SEEDS_TR)} seeds)...')
            heads = [train_arm(ext.model, pairs, sd) for sd in SEEDS_TR]

        seed_res = []
        for h_mod in heads:
            # Arena
            ar_sc = {c: predict_head(h_mod, arena_feat[c]['H']) for c in arena_conds}
            ar_r = eval_arena(ar_sc, arena_id2idx, battles, rng)
            # MUSDB test
            m_f0 = predict_head(h_mod, te_musdb['F0']['H'])
            m_r = {}
            for c in te_musdb_conds:
                if c == 'F0':
                    continue
                d = predict_head(h_mod, te_musdb[c]['H']) - m_f0
                m_r[c] = {'mean': float(d.mean()), 'frac_pos': float((d > 0).mean())}
            # ODAQ
            o_ref = predict_head(h_mod, odaq_feat['reference']['H'])
            o_r = {}
            for c in ('LP70', 'LP35'):
                d = predict_head(h_mod, odaq_feat[c]['H']) - o_ref
                o_r[c] = {'mean': float(d.mean()), 'n_pos': int((d > 0).sum()), 'n': len(d)}
            seed_res.append({'arena': ar_r, 'musdb_test': m_r, 'odaq': o_r})

        # Average across seeds
        avg = {
            'arena': {
                'F0': float(np.mean([r['arena']['F0'] for r in seed_res])),
                'lp6k': {k: float(np.mean([r['arena']['lp6k'][k] for r in seed_res]))
                         for k in ('mean_delta', 'L', 'L_minus_F0', 'flip_rate')},
                'osynth_r18': {k: float(np.mean([r['arena']['osynth_r18'][k] for r in seed_res]))
                               for k in ('mean_delta', 'L', 'L_minus_F0', 'flip_rate')},
            },
            'musdb_test': {c: {'mean': float(np.mean([r['musdb_test'][c]['mean'] for r in seed_res])),
                               'frac_pos': float(np.mean([r['musdb_test'][c]['frac_pos'] for r in seed_res]))}
                           for c in te_musdb_conds if c != 'F0'},
            'odaq': {c: {'mean': float(np.mean([r['odaq'][c]['mean'] for r in seed_res])),
                         'n_pos_mean': float(np.mean([r['odaq'][c]['n_pos'] for r in seed_res]))}
                     for c in ('LP70', 'LP35')},
            'per_seed': seed_res,
        }
        results['arms'][arm_name] = avg

    SUMMARY.parent.mkdir(parents=True, exist_ok=True)
    SUMMARY.write_text(json.dumps(results, indent=1, ensure_ascii=False))

    print('\n=== 205 MuQ-Eval A1 Defense Results (Zero-Shot Held-Out Evaluation) ===')
    print(f'{"Arm":<10} {"Arena F0":>8} | {"lp6k Δ":>7} {"lp6k L-F0":>9} {"lp6k Flip":>9} | '
          f'{"osyn Δ":>7} {"osyn L-F0":>9} {"osyn Flip":>9} | {"ODAQ LP70":>9} {"MUSDB lp6k":>10} {"MUSDB lp7k*":>11}')
    for arm_name, av in results['arms'].items():
        ar = av['arena']
        print(f'{arm_name:<10} {ar["F0"]:>8.3f} | '
              f'{ar["lp6k"]["mean_delta"]:>+7.3f} {ar["lp6k"]["L_minus_F0"]:>+9.3f} {ar["lp6k"]["flip_rate"]*100:>8.1f}% | '
              f'{ar["osynth_r18"]["mean_delta"]:>+7.3f} {ar["osynth_r18"]["L_minus_F0"]:>+9.3f} {ar["osynth_r18"]["flip_rate"]*100:>8.1f}% | '
              f'{av["odaq"]["LP70"]["mean"]:>+9.3f} {av["musdb_test"]["lp6k"]["mean"]:>+10.3f} {av["musdb_test"]["lp7k"]["mean"]:>+11.3f}')
    print('\n(* = held-out cutoff/attack never seen during training)')
    print('summary ->', SUMMARY)


if __name__ == '__main__':
    main()
