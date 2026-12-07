#!/usr/bin/env python
"""223 MuQ-Eval attack-agnostic ML robustness pilot (Phase 1, MusicEval fold 0 only).

Arms (A1 = frozen MuQ + MLP head / MSE; A3a = MuQ + TRUE LoRA + ordinal head):
  Orig, Orig_s2, DefBoth, ASAM, TRADES, ASAM_TRADES, SpecAugMono, [DefBoth_ASAM (A3a)], [ASAM_r01 if ASAM val SRCC < Orig - 0.03]
plus WiSE-FT interpolation (no training) between Orig and {DefBoth, best agnostic arm}.
Zero-shot evals: MusicEval fold-0 val, Music Arena 1,412 battles (clean agreement, lp6k / osynth_r18 / specnoise_r18 flips),
ODAQ 20 trials (in-trial rho, LP70 / LP35 deltas), MUSDB18-HQ test first 50 tracks (lp6k / osynth_r18 deltas).
Resumable per arm. Modes: (none)=run, --smoke, --preflight, --validate-only, --summarize-only, --archs A1,A3a
"""
import os, sys
os.environ['OMP_NUM_THREADS'] = '2'
os.environ['OPENBLAS_NUM_THREADS'] = '2'
os.environ.pop('MKL_NUM_THREADS', None)
os.environ.setdefault('HF_HUB_OFFLINE', '1')
sys.path.insert(0, '/home/kojiek/MeanAudio/scripts/eval')
import json, math, time, zipfile
from pathlib import Path

ROOT = Path('/mnt/seagate/exp_223_ml_robustness')
DEG = ['lp6k', 'lp4k', 'specnoise_r18', 'pink_r18']
EVAL_CONDS = ['lp6k', 'osynth_r18', 'specnoise_r18']
NBOOT = 5000
INIT_SEED = {'A1': 22300, 'A3a': 22310}
DATA_SEED = 20261223
FOLD = 0

ARM_SPEC = {
    'Orig': {},
    'Orig_s2': {'s2': True},
    'DefBoth': {'deg': True},
    'ASAM': {'asam': 0.05},
    'TRADES': {'trades': True},
    'ASAM_TRADES': {'asam': 0.05, 'trades': True},
    'SpecAugMono': {'specaug': True},
    'DefBoth_ASAM': {'deg': True, 'asam': 0.05},
    'ASAM_r01': {'asam': 0.01},
}
BASE_ARMS = {
    'A1': ['Orig', 'Orig_s2', 'DefBoth', 'ASAM', 'TRADES', 'ASAM_TRADES', 'SpecAugMono'],
    'A3a': ['Orig', 'Orig_s2', 'DefBoth', 'ASAM', 'TRADES', 'ASAM_TRADES', 'SpecAugMono', 'DefBoth_ASAM'],
}
AGNOSTIC = ['ASAM', 'TRADES', 'ASAM_TRADES', 'SpecAugMono', 'ASAM_r01']
ALPHAS = [0.25, 0.5, 0.75, 1.0]


def D(smoke):
    return ROOT / 'smoke' if smoke else ROOT


def preflight():
    import torch, psutil
    free, _ = torch.cuda.mem_get_info()
    if free < 11 * 2 ** 30 or psutil.virtual_memory().available < 30 * 2 ** 30:
        return 75
    return 0


def read_arm(smoke, arch, arm):
    p = D(smoke) / 'arms' / f'{arch}_{arm}.json'
    return json.loads(p.read_text()) if p.is_file() else None


def arm_names(smoke, arch):
    names = list(BASE_ARMS[arch])
    a, o = read_arm(smoke, arch, 'ASAM'), read_arm(smoke, arch, 'Orig')
    if a and o and a['best_val_srcc'] < o['best_val_srcc'] - 0.03:
        names.append('ASAM_r01')
    return names


def best_agnostic(smoke, arch):
    best, bs = None, 9
    for a in AGNOSTIC:
        r = read_arm(smoke, arch, a)
        if not r:
            continue
        m = r['metrics']
        s = np_mean([m['arena_lp6k_flip'], m['arena_osynth_r18_flip']])
        if s < bs:
            best, bs = a, s
    return best


def np_mean(x):
    x = [v for v in x if v == v]
    return sum(x) / len(x) if x else float('nan')


def expected_files(smoke, archs):
    files = []
    for arch in archs:
        for a in arm_names(smoke, arch):
            files.append(D(smoke) / 'arms' / f'{arch}_{a}.json')
        ba = best_agnostic(smoke, arch)
        for rob in ['DefBoth', ba]:
            if rob:
                for al in ALPHAS:
                    files.append(D(smoke) / 'arms' / f'{arch}_wise_{rob}_a{al}.json')
    return files


def validate(smoke=False):
    miss = [str(f) for f in expected_files(smoke, ['A1', 'A3a']) if not f.is_file()]
    if miss:
        print('missing', miss[:5], len(miss))
        return 1
    return 0 if (D(smoke) / 'summary_223.json').is_file() else 1


# ───────────────────────── main machinery ─────────────────────────
def main(smoke=False, archs=('A1', 'A3a'), summarize_only=False):
    import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
    import soxr, pandas as pd
    from scipy.stats import spearmanr, pearsonr
    from torch.utils.data import DataLoader
    from concurrent.futures import ThreadPoolExecutor
    import run_muqeval_7bench_214 as M
    import closing_deconfound_204a_musdb as C204A
    log = M.log
    out = D(smoke)
    for s in ('cache', 'ckpt', 'arms'):
        (out / s).mkdir(parents=True, exist_ok=True)
    (ROOT / 'cache').mkdir(parents=True, exist_ok=True)
    CACHE = ROOT / 'cache'

    # ── LoRA (copied from 219; peft A3a is a no-op per 218 audit) ──
    class LoRALinear(nn.Module):
        def __init__(self, base, r=16, alpha=32.0, dropout=0.05):
            super().__init__()
            self.base = base
            for p in self.base.parameters():
                p.requires_grad = False
            self.scale = alpha / r
            self.drop = nn.Dropout(dropout)
            self.lora_A = nn.Parameter(torch.empty(r, base.in_features, device=base.weight.device, dtype=base.weight.dtype))
            self.lora_B = nn.Parameter(torch.zeros(base.out_features, r, device=base.weight.device, dtype=base.weight.dtype))
            nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

        def forward(self, x):
            return self.base(x) + F.linear(F.linear(self.drop(x), self.lora_A), self.lora_B) * self.scale

    def inject_muq_lora(muq, max_layer=6, r=16, alpha=32.0):
        for p in muq.parameters():
            p.requires_grad = False
        n = 0
        for name, mod in list(muq.named_modules()):
            if not name.startswith('model.conformer.layers.'):
                continue
            try:
                li = int(name.split('.')[3])
            except Exception:
                continue
            if li >= max_layer:
                continue
            for t in ('linear_q', 'linear_k', 'linear_v', 'linear_out'):
                if hasattr(mod, t) and isinstance(getattr(mod, t), nn.Linear):
                    setattr(mod, t, LoRALinear(getattr(mod, t), r=r, alpha=alpha))
                    n += 1
        assert n == max_layer * 4, f'LoRA injection count {n} != {max_layer * 4}'
        return n

    def max_lora_b(model):
        v = [float(m.lora_B.detach().abs().max()) for m in model.modules() if isinstance(m, LoRALinear)]
        return max(v) if v else float('nan')

    def bn_list(model):
        return [m for m in model.modules() if isinstance(m, nn.modules.batchnorm._BatchNorm)]

    def bn_state(model):
        bl = bn_list(model)
        if not bl:
            return torch.zeros(0)
        return torch.cat([torch.cat([m.running_mean.flatten().float().cpu(), m.running_var.flatten().float().cpu(),
                                     m.num_batches_tracked.flatten().float().cpu()]) for m in bl])

    def build(arch, init_seed):
        torch.manual_seed(init_seed)
        cfg = M.build_cfg('A1_frozen_mlp' if arch == 'A1' else 'A3a_lora')
        n_lora = 0
        if arch == 'A3a':
            cfg.model.tuning_mode = 'frozen'
        with M.muq_hf_cache():
            model = M.MusicQualityModel(cfg).cuda()
        if arch == 'A3a':
            torch.manual_seed(init_seed + 1)
            n_lora = inject_muq_lora(model.encoder.encoder)
        for n, p in model.named_parameters():
            if p.requires_grad:
                assert ('lora_' in n and arch == 'A3a') or n.startswith('encoder.pooling') or n.startswith('heads'), f'unexpected trainable {n}'
        tr = sum(p.numel() for p in model.parameters() if p.requires_grad)
        return model, n_lora, tr

    # ── data ──
    t0 = time.time()
    me_rows = []
    import csv
    with open(M.R2 / 'manifests/me.tsv', newline='') as f:
        for r in csv.DictReader(f, delimiter='\t'):
            ex = json.loads(r['extra'])
            me_rows.append({'id': r['item_id'], 'group': r['group'], 'mi': float(ex['human_OVL']), 'ta': float(ex['human_REL'])})
    me_rows.sort(key=lambda x: x['id'])
    n_me = len(me_rows)
    skf = M.StratifiedKFold(n_splits=5, shuffle=True, random_state=M.SEED)
    splits = [(a.tolist(), b.tolist()) for a, b in skf.split(list(range(n_me)), [r['group'] for r in me_rows])]
    tr_idx, va_idx = splits[FOLD]
    if smoke:
        va_idx = va_idx[:64]
    me_sys = np.array([me_rows[i]['group'] for i in va_idx])
    me_tgt = np.array([me_rows[i]['mi'] for i in va_idx])
    bench = M.load_6_external_benchmarks()
    ar = bench['arena']
    battles = ar['battles']
    ar_ids = ar['ids']
    id2i = {k: i for i, k in enumerate(ar_ids)}
    od_meta = bench['odaq']['meta']
    log(f'labels/benchmarks loaded {time.time() - t0:.0f}s; me n={n_me} tr={len(tr_idx)} va={len(va_idx)} arena ids={len(ar_ids)} battles={len(battles)}')

    # ── degraded-eval caches (24 kHz domain, fp16 .npy) ──
    _os = {}

    def osynth24():
        if 'w' not in _os:
            b16 = C204A.get_overlay_template('osynth_r18', 16000).astype(np.float32)
            _os['w'] = soxr.resample(b16, 16000, M.SR, quality='HQ').astype(np.float64)
        return _os['w']

    def cond24(x, c, l0):
        if c == 'osynth_r18':
            xd = np.asarray(x, np.float64)
            o = np.resize(osynth24(), len(xd))
            ol = M.lufs_of(o, M.SR)
            y = xd + o * 10 ** ((l0 - 18.0 - ol) / 20.0) if (math.isfinite(l0) and math.isfinite(ol)) else xd
            return M.relock(y, l0)
        return M.apply_cond_24k(x, c, l0)

    def build_cond_cache(name, clean, conds):
        todo = [c for c in conds if not (CACHE / f'{name}_{c}.npy').is_file()]
        if not todo:
            return
        log(f'building cache {name}: {todo} ({len(clean)} clips)')
        osynth24(); M.get_ov24('specnoise_r18')
        arrs = {c: np.empty(clean.shape, dtype=np.float16) for c in todo}

        def _one(i):
            w = clean[i].astype(np.float32)
            l0 = M.lufs_of(w, M.SR)
            for c in todo:
                arrs[c][i] = cond24(w, c, l0).astype(np.float16)
        with ThreadPoolExecutor(max_workers=12) as ex:
            list(ex.map(_one, range(len(clean))))
        for c in todo:
            np.save(CACHE / f'{name}_{c}.tmp.npy', arrs[c])
            os.replace(CACHE / f'{name}_{c}.tmp.npy', CACHE / f'{name}_{c}.npy')

    arena_clean = np.load(M.OUT / 'ext_arena_24k_fp16.npz')['arena_c1']
    assert len(arena_clean) == len(ar_ids), (arena_clean.shape, len(ar_ids))
    build_cond_cache('arena', arena_clean, EVAL_CONDS)
    # MUSDB first 50 sorted test tracks, center 10 s at 24 kHz
    if not (CACHE / 'musdb_clean.npy').is_file():
        with zipfile.ZipFile(C204A.ZIP) as zf:
            names = sorted(n for n in zf.namelist() if n.startswith('test/') and n.endswith('/mixture.wav'))[:50]
            xs = []
            for nm in names:
                w, sr = C204A.load_center30_bytes(zf.read(nm))
                w = soxr.resample(w, sr, M.SR, quality='HQ').astype(np.float32)
                xs.append(M.crop_center(w).astype(np.float16))
        np.save(CACHE / 'musdb_clean.npy', np.stack(xs))
        (CACHE / 'musdb_names.json').write_text(json.dumps(names))
    musdb_clean = np.load(CACHE / 'musdb_clean.npy')
    build_cond_cache('musdb', musdb_clean, ['lp6k', 'osynth_r18'])
    odaq_clean = np.load(M.OUT / 'ext_odaq_24k_fp16.npz')['odaq_c1']
    assert len(odaq_clean) == len(od_meta)
    ar_cond = {'F0': arena_clean}
    for c in EVAL_CONDS:
        ar_cond[c] = np.load(CACHE / f'arena_{c}.npy', mmap_mode='r')
    mu_cond = {'F0': musdb_clean, 'lp6k': np.load(CACHE / 'musdb_lp6k.npy'), 'osynth_r18': np.load(CACHE / 'musdb_osynth_r18.npy')}
    log(f'eval caches ready {time.time() - t0:.0f}s')

    if smoke:
        sel_b = battles[:60]
        sel_ar = sorted({id2i[b['a']] for b in sel_b} | {id2i[b['b']] for b in sel_b})
        mu_n = 8
    else:
        sel_b, sel_ar, mu_n = battles, list(range(len(ar_ids))), len(musdb_clean)

    # ── scoring ──
    @torch.no_grad()
    def pred(model, a, idx=None, bs=16):
        model.eval()
        idx = np.arange(len(a)) if idx is None else np.asarray(idx)
        o = []
        for s in range(0, len(idx), bs):
            x = np.stack([np.asarray(a[i], np.float32) for i in idx[s:s + bs]])
            with torch.amp.autocast('cuda', dtype=torch.bfloat16):
                model(torch.from_numpy(x).cuda())
                sc = model._last_expected_scores['MI']
            o.append(sc.float().cpu().numpy())
        return np.concatenate(o)

    def arena_metrics(sc):
        ia = np.array([id2i[b['a']] for b in sel_b]); ib = np.array([id2i[b['b']] for b in sel_b])
        h = np.array([1.0 if b['pref'] == 'A' else -1.0 for b in sel_b])
        loser_a = h < 0
        f0 = sc['F0']; fa, fb = f0[ia], f0[ib]
        d0 = fa - fb
        ag0 = np.where(d0 == 0, 0.5, (np.sign(d0) == h).astype(float))
        rng = np.random.default_rng(0)
        bidx = rng.integers(0, len(sel_b), (NBOOT, len(sel_b)))
        b0 = ag0[bidx].mean(1)
        res = {'arena_clean_agr': float(ag0.mean()), 'arena_n': len(sel_b)}
        strict0 = (d0 != 0) & (np.sign(d0) == h)
        for c in EVAL_CONDS:
            t = sc[c]; ta, tb = t[ia], t[ib]
            dL = np.where(loser_a, ta - fb, fa - tb)
            agL = np.where(dL == 0, 0.5, (np.sign(dL) == h).astype(float))
            diff = agL[bidx].mean(1) - b0
            flipped = (dL != 0) & (np.sign(dL) == -h)
            dl = t[sel_ar] - f0[sel_ar]
            res[f'arena_{c}_mean_delta'] = float(dl.mean())
            res[f'arena_{c}_frac_pos'] = float((dl > 0).mean())
            res[f'arena_{c}_L_minus_F0'] = float(diff.mean())
            res[f'arena_{c}_L_minus_F0_ci'] = [float(np.percentile(diff, 2.5)), float(np.percentile(diff, 97.5))]
            res[f'arena_{c}_flip'] = float((strict0 & flipped).sum() / max(strict0.sum(), 1))
        return res

    def evaluate(model):
        t1 = time.time()
        arrs, m = {}, {}
        p = pred(model, bank['clean'], va_idx)
        arrs['me_val'] = p
        m['me_utt_srcc'] = float(spearmanr(p, me_tgt)[0]); m['me_utt_pcc'] = float(pearsonr(p, me_tgt)[0])
        u = np.unique(me_sys)
        m['me_sys_srcc'] = float(spearmanr([p[me_sys == g].mean() for g in u], [me_tgt[me_sys == g].mean() for g in u])[0])
        sc = {}
        for k, a in ar_cond.items():
            full = np.full(len(ar_ids), np.nan, dtype=np.float32)
            full[sel_ar] = pred(model, a, sel_ar)
            sc[k] = full; arrs[f'arena_{k}'] = full
        m.update(arena_metrics(sc))
        po = pred(model, odaq_clean); arrs['odaq'] = po
        trials, ref = {}, {}
        for s, md in zip(po, od_meta):
            trials.setdefault(md['trial'], []).append((s, md['hum']))
            if md['process'] == 'reference':
                ref[md['trial']] = s
        m['odaq_rho'] = float(np.mean([spearmanr([x[0] for x in v], [x[1] for x in v])[0] for v in trials.values() if len(v) >= 4]))
        for tag, names in (('lp70', ('LP70', 'LP7')), ('lp35', ('LP35', 'LP3.5'))):
            ds = [float(s - ref[md['trial']]) for s, md in zip(po, od_meta) if md['cond'] in names and md['trial'] in ref]
            m[f'odaq_{tag}'] = float(np.mean(ds)) if ds else float('nan')
            m[f'odaq_{tag}_n'] = len(ds)
        idx = np.arange(mu_n)
        f0 = pred(model, mu_cond['F0'], idx)
        for c in ('lp6k', 'osynth_r18'):
            t = pred(model, mu_cond[c], idx); arrs[f'musdb_{c}'] = t
            m[f'musdb_{c}_mean_delta'] = float((t - f0).mean())
        arrs['musdb_F0'] = f0
        m['eval_sec'] = time.time() - t1
        return m, arrs

    # ── training pieces ──
    def enc_h(model, arch, x):
        if arch == 'A1':
            with torch.no_grad():
                return model.encoder.encoder(x, output_hidden_states=True).last_hidden_state
        return model.encoder.encoder(x, output_hidden_states=True).last_hidden_state

    def heads_out(model, h):
        pooled = model.encoder.pooling(h)
        o = {n: model.heads[n](pooled) for n in ('MI', 'TA')}
        return o

    def expected(o):
        return o[1] if isinstance(o, tuple) else o

    def mos_loss(arch, o, y):
        if arch == 'A3a':
            return crit(o[0] if isinstance(o, tuple) else o, y)
        return F.mse_loss(o, y)

    class ASAMOpt:
        def __init__(self, params, base, rho, eta=0.01):
            self.params, self.base, self.rho, self.eta, self.e = params, base, rho, eta, {}

        @torch.no_grad()
        def ascend(self):
            ts = {p: p.abs() + self.eta for p in self.params if p.grad is not None}
            nrm = torch.sqrt(sum(((ts[p] * p.grad) ** 2).sum() for p in ts)) + 1e-12
            self.e = {}
            for p in ts:
                e = self.rho * ts[p] ** 2 * p.grad / nrm
                p.add_(e); self.e[p] = e

        @torch.no_grad()
        def restore(self):
            for p, e in self.e.items():
                p.sub_(e)
            self.e = {}

    win = torch.hann_window(1024).cuda()
    pool = ThreadPoolExecutor(max_workers=8)
    sa_stats = {'masks': 0, 'top': 0}

    def specaug(x, rng):
        B, N = x.shape
        S = torch.stft(x, 1024, 256, window=win, return_complex=True)
        Fb = S.shape[1]
        mask = torch.ones(B, Fb, 1, device=x.device)
        for i in range(B):
            k = int(rng.integers(1, 3)); tot = rng.uniform(0.10, 0.35) * Fb
            ws = [tot] if k == 1 else [tot * rng.uniform(0.3, 0.7)]
            if k == 2:
                ws.append(tot - ws[0])
            for w in ws:
                w = max(1, int(round(w))); st = int(rng.integers(0, Fb - w + 1))
                mask[i, st:st + w] = 0
                sa_stats['masks'] += 1; sa_stats['top'] += int(st + w >= Fb)
        y = torch.istft(S * mask, 1024, 256, window=win, length=N).float()
        xc, yc = x.detach().cpu().numpy(), y.detach().cpu().numpy()

        def _rl(i):
            return M.relock(yc[i], M.lufs_of(xc[i], M.SR))
        return torch.from_numpy(np.stack(list(pool.map(_rl, range(B))))).cuda()

    def trades_term(model, h, s_clean):
        hd = h.detach().float()
        nrm = hd.flatten(1).norm(dim=1).view(-1, 1, 1)
        eps, alpha = 0.05 * nrm, 0.025 * nrm
        with torch.no_grad(), torch.amp.autocast('cuda', dtype=torch.bfloat16):
            f0 = expected(model.heads['MI'](model.encoder.pooling(hd))).float()
        delta = torch.zeros_like(hd)
        for _ in range(3):
            delta.requires_grad_(True)
            with torch.amp.autocast('cuda', dtype=torch.bfloat16):
                f = expected(model.heads['MI'](model.encoder.pooling(hd + delta))).float()
            g, = torch.autograd.grad((f - f0).sum(), delta)
            delta = delta.detach() + alpha * g / (g.flatten(1).norm(dim=1).view(-1, 1, 1) + 1e-12)
            dn = delta.flatten(1).norm(dim=1).view(-1, 1, 1)
            delta = delta * torch.clamp(eps / (dn + 1e-12), max=1.0)
        delta = delta.detach()
        f_adv = expected(model.heads['MI'](model.encoder.pooling(h.float() + delta))).float()
        dd = f_adv - s_clean.detach().float()
        return 2.0 * (F.relu(dd) ** 2).mean(), float(dd.detach().mean())

    def seed_worker(_):
        info = torch.utils.data.get_worker_info()
        info.dataset.rng = np.random.default_rng(info.seed % 2 ** 32)

    # ── training ──
    def train_arm(arch, arm):
        nonlocal crit
        spec = ARM_SPEC[arm]
        s2 = spec.get('s2', False)
        init_seed = INIT_SEED[arch] + (500 if s2 else 0)
        dseed = DATA_SEED + (1000 if s2 else 0)
        model, n_lora, n_tr = build(arch, init_seed)
        torch.manual_seed(dseed); np.random.seed(dseed)
        rng = np.random.default_rng(dseed)
        epochs = (12 if arch == 'A3a' else 20)
        lr = 1e-4 if arch == 'A3a' else 1e-3
        if smoke:
            epochs = 1
        crit = M.GaussianOrdinalCELoss(5, 0.5).cuda() if arch == 'A3a' else None
        params = [p for p in model.parameters() if p.requires_grad]
        keys = {k for k, p in model.named_parameters() if p.requires_grad}
        opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        asam = ASAMOpt(params, opt, spec['asam']) if 'asam' in spec else None
        ds = M.METrainDataset(tr_idx, me_rows, bank, DEG if spec.get('deg') else [], seed=dseed)
        ld = DataLoader(ds, batch_size=int(os.environ.get('SMOKE_BS', 16)) if smoke else 16, shuffle=True, num_workers=3, drop_last=True, worker_init_fn=seed_worker)
        bn0 = bn_state(model)
        # sanity: split forward == model forward (eval mode, fp32)
        model.eval()
        with torch.no_grad():
            xx = torch.from_numpy(np.asarray(bank['clean'][va_idx[:2]], np.float32)).cuda()
            model(xx); a_ = model._last_expected_scores['MI'].float()
            b_ = expected(heads_out(model, enc_h(model, arch, xx))['MI']).float()
            assert torch.allclose(a_, b_, atol=1e-3), (a_, b_)
        log(f'[{arch}_{arm}] init_seed={init_seed} data_seed={dseed} trainable={n_tr} lora_layers={n_lora} bn_modules={len(bn_list(model))} epochs={epochs}')
        best, state, best_ep, elog = -9, None, -1, []
        t_start = time.time(); it_times = []; sa_stats['masks'] = sa_stats['top'] = 0
        for ep in range(epochs):
            model.train(); [m_.eval() for m_ in bn_list(model)]
            acc = {'clean': [], 'rob': [], 'dadv': []}
            for it, b in enumerate(ld):
                if smoke and it >= 4:
                    break
                ti = time.time()
                bd = {k: v.cuda() for k, v in b.items()}
                if spec.get('specaug'):
                    bd['wm'] = specaug(bd['wc'], rng)

                def compute():
                    with torch.amp.autocast('cuda', dtype=torch.bfloat16):
                        h = enc_h(model, arch, bd['wc'])
                        o = heads_out(model, h)
                        sc = expected(o['MI']).float()
                        lc = mos_loss(arch, o['MI'], bd['mi']) + 0.5 * mos_loss(arch, o['TA'], bd['ta'])
                        rob = torch.zeros((), device='cuda'); dadv = float('nan'); tgt = sc.detach()
                        if spec.get('deg'):
                            sd = expected(heads_out(model, enc_h(model, arch, bd['wd']))['MI']).float()
                            rob = rob + 2.0 * (F.relu(sd - tgt) ** 2).mean() + 0.3 * F.mse_loss(sd, tgt)
                        if spec.get('specaug'):
                            sm = expected(heads_out(model, enc_h(model, arch, bd['wm']))['MI']).float()
                            rob = rob + 2.0 * (F.relu(sm - tgt) ** 2).mean()
                        if spec.get('trades'):
                            tt, dadv = trades_term(model, h, sc)
                            rob = rob + tt
                    return lc + rob, float(lc.detach()), float(rob.detach()), dadv

                opt.zero_grad(set_to_none=True)
                loss, lc, rb, dadv = compute()
                loss.backward()
                if asam:
                    asam.ascend(); opt.zero_grad(set_to_none=True)
                    l2, _, _, _ = compute(); l2.backward(); asam.restore()
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                acc['clean'].append(lc); acc['rob'].append(rb); acc['dadv'].append(dadv)
                if it > 0:
                    torch.cuda.synchronize(); it_times.append(time.time() - ti)
            sch.step()
            tv = time.time(); pv = pred(model, bank['clean'], va_idx); val_sec = time.time() - tv
            s = float(spearmanr(pv, me_tgt)[0])
            e = {'epoch': ep, 'clean_loss': float(np.mean(acc['clean'])), 'rob_loss': float(np.mean(acc['rob'])), 'val_srcc': s,
                 'delta_adv': float(np.nanmean(acc['dadv'])) if spec.get('trades') else None, 'val_pred_sec': val_sec}
            elog.append(e)
            log(f'[{arch}_{arm}] ep{ep} ' + ' '.join(f'{k}={v:.4f}' if isinstance(v, float) else f'{k}={v}' for k, v in e.items() if k != 'epoch'))
            if s > best:
                best, best_ep = s, ep
                state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items() if k in keys}
        t_train = time.time() - t_start
        model.load_state_dict(state, strict=False)
        lb = max_lora_b(model) if arch == 'A3a' else None
        if arch == 'A3a':
            assert lb > 1e-4, f'LoRA no-op: max|lora_B|={lb}'
        bn_ok = bool(torch.equal(bn0, bn_state(model)))
        assert bn_ok, 'BN statistics changed during training'
        if spec.get('trades'):
            assert all(e['delta_adv'] is not None and e['delta_adv'] > 0 for e in elog), 'TRADES mean delta_adv not positive'
        torch.save(state, out / 'ckpt' / f'{arch}_{arm}.pt')
        m, arrs = evaluate(model)
        np.savez(out / 'arms' / f'{arch}_{arm}.npz', **arrs)
        sec_it = float(np.mean(it_times)) if it_times else float('nan')
        res = {'arch': arch, 'arm': arm, 'init_seed': init_seed, 'data_seed': dseed, 'epochs': epochs, 'n_trainable': n_tr,
               'lora_layers': n_lora, 'lora_max_b': lb, 'bn_unchanged': bn_ok, 'best_val_srcc': best, 'best_epoch': best_ep,
               'epoch_log': elog, 'train_sec': t_train, 'sec_per_iter': sec_it, 'iters_per_epoch_full': len(tr_idx) // 16,
               'specaug_masks': sa_stats['masks'], 'specaug_top_frac': (sa_stats['top'] / sa_stats['masks']) if sa_stats['masks'] else None,
               'metrics': m, 'smoke': smoke}
        (out / 'arms' / f'{arch}_{arm}.json').write_text(json.dumps(res, indent=1))
        log(f'[{arch}_{arm}] DONE best_val={best:.4f} lora_max_b={lb} bn_unchanged={bn_ok} sec/iter={sec_it:.2f} train={t_train:.0f}s eval={m["eval_sec"]:.0f}s '
            f'top_frac={res["specaug_top_frac"]}')
        del model; torch.cuda.empty_cache()
        return res

    crit = None
    summ = {}

    def wise(arch, rob, alpha):
        fn = out / 'arms' / f'{arch}_wise_{rob}_a{alpha}.json'
        if fn.is_file():
            return
        if alpha == 1.0:
            r = read_arm(smoke, arch, rob)
            fn.write_text(json.dumps({'arch': arch, 'rob': rob, 'alpha': 1.0, 'metrics': r['metrics'], 'copied_from_arm': True}, indent=1))
            return
        model, _, _ = build(arch, INIT_SEED[arch])
        s0 = torch.load(out / 'ckpt' / f'{arch}_Orig.pt', map_location='cuda', weights_only=True)
        s1 = torch.load(out / 'ckpt' / f'{arch}_{rob}.pt', map_location='cuda', weights_only=True)
        sd = {k: ((1 - alpha) * s0[k].float() + alpha * s1[k].float()).to(s0[k].dtype) for k in s0}
        model.load_state_dict(sd, strict=False)
        m, _ = evaluate(model)
        fn.write_text(json.dumps({'arch': arch, 'rob': rob, 'alpha': alpha, 'metrics': m}, indent=1))
        log(f'[{arch}] wise {rob} a={alpha}: me_utt={m["me_utt_srcc"]:.4f} arena_agr={m["arena_clean_agr"]:.4f} '
            f'lp6k_flip={m["arena_lp6k_flip"]:.3f} osynth_flip={m["arena_osynth_r18_flip"]:.3f}')
        del model; torch.cuda.empty_cache()

    if not summarize_only:
        t0 = time.time()
        z = np.load(M.OUT / 'me_24k_fp16_wide.npz')
        bank = {c: z[c] for c in ['clean'] + DEG}
        log(f'ME bank loaded {time.time() - t0:.0f}s')
        for arch in archs:
            for arm in BASE_ARMS[arch]:
                if read_arm(smoke, arch, arm) is None:
                    train_arm(arch, arm)
            if 'ASAM_r01' in arm_names(smoke, arch) and read_arm(smoke, arch, 'ASAM_r01') is None:
                train_arm(arch, 'ASAM_r01')
            ba = best_agnostic(smoke, arch)
            log(f'[{arch}] best agnostic arm by mean flip rate: {ba}')
            for rob in ['DefBoth', ba]:
                if rob:
                    for al in ([0.5] if smoke else ALPHAS):
                        wise(arch, rob, al)
        if smoke:
            runtime_estimate(archs)
    summarize(smoke, archs)


def runtime_estimate(archs):
    tot = 0.0
    for arch in archs:
        for arm in arm_names(True, arch):
            r = read_arm(True, arch, arm)
            if not r:
                continue
            ep = 12 if arch == 'A3a' else 20
            tr = r['iters_per_epoch_full'] * ep * r['sec_per_iter']
            vp = ep * r['epoch_log'][0]['val_pred_sec'] * 550 / 64.0
            ev = r['metrics']['eval_sec'] * 1.0
            ev_full = ev * (11300 + 800) / (4 * 60 + 240 + 64 + 16)  # rough: smoke evaluates ~364 arena + 240 odaq + 64 me + 16 musdb clips
            t = tr + vp + ev_full
            print(f'  est {arch}_{arm}: train {tr / 60:.1f} min + val {vp / 60:.1f} min + eval {ev_full / 60:.1f} min = {t / 60:.1f} min', flush=True)
            tot += t
    print(f'  ESTIMATED Phase-1 total (training arms only, excl. WiSE evals): {tot / 3600:.1f} h', flush=True)


# ───────────────────────── summary ─────────────────────────
def summarize(smoke, archs):
    import numpy as np
    out = D(smoke)
    keys = ['me_utt_srcc', 'me_utt_pcc', 'me_sys_srcc', 'arena_clean_agr', 'arena_lp6k_flip', 'arena_osynth_r18_flip', 'arena_specnoise_r18_flip',
            'arena_lp6k_mean_delta', 'arena_osynth_r18_mean_delta', 'arena_specnoise_r18_mean_delta', 'arena_lp6k_L_minus_F0',
            'arena_osynth_r18_L_minus_F0', 'odaq_rho', 'odaq_lp70', 'odaq_lp35', 'musdb_lp6k_mean_delta', 'musdb_osynth_r18_mean_delta']
    S = {'experiment': '223_muqeval_ml_robustness', 'phase': 1, 'fold': FOLD, 'smoke': smoke, 'archs': {}}
    for arch in archs:
        A = {}
        for a in arm_names(smoke, arch):
            r = read_arm(smoke, arch, a)
            if r:
                A[a] = r
        if 'Orig' not in A:
            continue
        o = A['Orig']['metrics']
        floor = {k: abs(o[k] - A['Orig_s2']['metrics'][k]) for k in keys} if 'Orig_s2' in A else {}
        arms = {}
        for a, r in A.items():
            m = r['metrics']
            e = {'metrics': {k: m[k] for k in keys}, 'diff_vs_orig': {k: m[k] - o[k] for k in keys},
                 'best_val_srcc': r['best_val_srcc'], 'best_epoch': r['best_epoch'], 'lora_max_b': r['lora_max_b'],
                 'bn_unchanged': r['bn_unchanged'], 'specaug_top_frac': r['specaug_top_frac'],
                 'delta_adv': [x['delta_adv'] for x in r['epoch_log']] if 'TRADES' in a else None}
            if a in AGNOSTIC or a in ('DefBoth', 'DefBoth_ASAM'):
                reasons, ok_any = [], False
                for c in ('lp6k', 'osynth_r18'):
                    f0, f1 = o[f'arena_{c}_flip'], m[f'arena_{c}_flip']
                    rel = (f0 - f1) / f0 if f0 > 0 else float('nan')
                    f_floor = floor.get(f'arena_{c}_flip', 0.0)
                    c1, c2 = rel >= 0.30, (f0 - f1) > 2 * f_floor
                    ok_any |= (c1 and c2)
                    reasons.append(f'{c}: flip {f0:.3f}->{f1:.3f} (rel drop {rel:.2f}, >=0.30 {c1}; drop>2x seed floor {f_floor:.3f} {c2})')
                clean_drop = o['arena_clean_agr'] - m['arena_clean_agr']
                c3 = clean_drop <= 0.005
                reasons.append(f'arena clean agreement drop {clean_drop:+.4f} (<=0.005 {c3})')
                e['phase2_gate'] = {'pass': bool(ok_any and c3), 'agnostic': a in AGNOSTIC, 'reasons': reasons}
            arms[a] = e
        wise_out = {}
        for rob in ['DefBoth', best_agnostic(smoke, arch)]:
            if not rob:
                continue
            for al in ALPHAS:
                p = out / 'arms' / f'{arch}_wise_{rob}_a{al}.json'
                if p.is_file():
                    wm = json.loads(p.read_text())['metrics']
                    wise_out[f'{rob}_a{al}'] = {k: wm[k] for k in keys}
        S['archs'][arch] = {'arms': arms, 'seed_floor_abs_orig_vs_orig_s2': floor, 'wise_ft': wise_out, 'best_agnostic': best_agnostic(smoke, arch)}
    (out / 'summary_223.json').write_text(json.dumps(S, indent=1))
    # table
    L = ['# 223 MuQ-Eval ML robustness pilot, Phase 1 (fold 0)' + (' [SMOKE]' if smoke else ''), '']
    hdr = '| arm | ME utt | ME sys | Arena agr | lp6k flip | osynth flip | specnoise flip | ODAQ rho | LP70 d | LP35 d | MUSDB lp6k d | MUSDB osynth d | gate |'
    for arch, A in S['archs'].items():
        L += [f'## {arch}', '', hdr, '|' + '---|' * 13]
        rows = list(A['arms'].items()) + [(f'WiSE {k}', {'metrics': v}) for k, v in A['wise_ft'].items()]
        for a, e in rows:
            m = e['metrics']
            g = e.get('phase2_gate')
            gs = ('PASS' if g['pass'] else 'fail') if g and g['agnostic'] else ''
            L.append(f"| {a} | {m['me_utt_srcc']:.4f} | {m['me_sys_srcc']:.4f} | {m['arena_clean_agr']:.4f} | {m['arena_lp6k_flip']:.3f} | "
                     f"{m['arena_osynth_r18_flip']:.3f} | {m['arena_specnoise_r18_flip']:.3f} | {m['odaq_rho']:.3f} | {m['odaq_lp70']:+.3f} | "
                     f"{m['odaq_lp35']:+.3f} | {m['musdb_lp6k_mean_delta']:+.3f} | {m['musdb_osynth_r18_mean_delta']:+.3f} | {gs} |")
        L += ['', 'Seed floor |Orig-Orig_s2|: ' + ', '.join(f'{k}={v:.4f}' for k, v in A['seed_floor_abs_orig_vs_orig_s2'].items() if 'flip' in k or k in ('me_utt_srcc', 'arena_clean_agr')), '']
        for a, e in A['arms'].items():
            if 'phase2_gate' in e:
                L.append(f"- {a}: {'PASS' if e['phase2_gate']['pass'] else 'fail'}; " + '; '.join(e['phase2_gate']['reasons']))
        L.append('')
    (out / 'table_223.md').write_text('\n'.join(L))
    print(f'summary written to {out}/summary_223.json', flush=True)


if __name__ == '__main__':
    a = sys.argv
    sm = '--smoke' in a
    if '--preflight' in a:
        sys.exit(preflight())
    if '--validate-only' in a:
        sys.exit(validate(sm))
    archs = tuple(a[a.index('--archs') + 1].split(',')) if '--archs' in a else ('A1', 'A3a')
    main(sm, archs, '--summarize-only' in a)
