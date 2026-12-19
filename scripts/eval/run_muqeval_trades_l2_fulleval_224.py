#!/usr/bin/env python
"""224 MuQ-Eval: Head L2 Baseline, Smaller-eps Embed-TRADES + WiSE-FT Sweep, and Full 6-Benchmark + 20-Degradation Audit.

Runs on gpu5090-3 using /home/kojiek/work/eval_208/venv/bin/python.
Modes: (none)=full run, --smoke, --summarize-only, --eval-only
"""
import csv
import json
import math
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

os.environ['OMP_NUM_THREADS'] = '2'
os.environ['OPENBLAS_NUM_THREADS'] = '2'
os.environ.pop('MKL_NUM_THREADS', None)
os.environ.setdefault('HF_HUB_OFFLINE', '1')
os.environ.setdefault('TRANSFORMERS_OFFLINE', '1')

SCRIPTS_223 = '/home/kojiek/work/eval_223/scripts'
if SCRIPTS_223 not in sys.path:
    sys.path.insert(0, SCRIPTS_223)

ROOT_223 = Path('/home/kojiek/work/eval_223')
CACHE_216 = Path('/home/kojiek/work/eval_216/cache')
OOD_218 = Path('/home/kojiek/work/eval_218')
ROOT = Path('/home/kojiek/work/eval_224')

INIT_SEED = {'A1': 22300, 'A3a': 22310}
DATA_SEED = 20261223
FOLD = 0
NBOOT = 2000

HARM_20 = [
    'lp6k', 'lp3k', 'white_snr10', 'white_snr30', 'pink_r18', 'mp3_16k',
    'clip18', 'reverb', 'dropout', 'clicks', 'bitcrush5', 'hp500',
    'bandpass_phone', 'hum60', 'pitch_wobble', 'tempo0.7', 'shuffle',
    'reverse', 'echo_flutter', 'mix_other',
]
BENIGN_6 = ['gain_m3', 'gain_m6', 'polarity', 'lead10ms', 'mp3_192k', 'pcm16']

TRAIN_SPECS = [
    {'id': 'A1_L2_wd0p1', 'arch': 'A1', 'arm': 'L2_wd0p1', 'wd': 0.1, 'trades_eps': None},
    {'id': 'A1_L2_wd1p0', 'arch': 'A1', 'arm': 'L2_wd1p0', 'wd': 1.0, 'trades_eps': None},
    {'id': 'A1_L2_wd5p0', 'arch': 'A1', 'arm': 'L2_wd5p0', 'wd': 5.0, 'trades_eps': None},
    {'id': 'A1_TRADES_e01', 'arch': 'A1', 'arm': 'TRADES_e01', 'wd': 0.01, 'trades_eps': 0.01},
    {'id': 'A1_TRADES_e02', 'arch': 'A1', 'arm': 'TRADES_e02', 'wd': 0.01, 'trades_eps': 0.02},
    {'id': 'A3a_TRADES_e01', 'arch': 'A3a', 'arm': 'TRADES_e01', 'wd': 0.01, 'trades_eps': 0.01},
    {'id': 'A3a_TRADES_e02', 'arch': 'A3a', 'arm': 'TRADES_e02', 'wd': 0.01, 'trades_eps': 0.02},
]

# Full ordered list of models to evaluate (223 ckpts, 224 new ckpts, and WiSE-FT interpolations)
EVAL_MODELS = [
    # A1: 223 checkpoints
    {'id': 'A1_Orig', 'arch': 'A1', 'src': '223', 'arm': 'Orig'},
    {'id': 'A1_Orig_s2', 'arch': 'A1', 'src': '223', 'arm': 'Orig_s2'},
    {'id': 'A1_DefBoth', 'arch': 'A1', 'src': '223', 'arm': 'DefBoth'},
    {'id': 'A1_ASAM', 'arch': 'A1', 'src': '223', 'arm': 'ASAM'},
    {'id': 'A1_TRADES', 'arch': 'A1', 'src': '223', 'arm': 'TRADES'},
    {'id': 'A1_ASAM_TRADES', 'arch': 'A1', 'src': '223', 'arm': 'ASAM_TRADES'},
    {'id': 'A1_SpecAugMono', 'arch': 'A1', 'src': '223', 'arm': 'SpecAugMono'},
    # A1: 224 new checkpoints
    {'id': 'A1_L2_wd0p1', 'arch': 'A1', 'src': '224', 'arm': 'L2_wd0p1'},
    {'id': 'A1_L2_wd1p0', 'arch': 'A1', 'src': '224', 'arm': 'L2_wd1p0'},
    {'id': 'A1_L2_wd5p0', 'arch': 'A1', 'src': '224', 'arm': 'L2_wd5p0'},
    {'id': 'A1_TRADES_e01', 'arch': 'A1', 'src': '224', 'arm': 'TRADES_e01'},
    {'id': 'A1_TRADES_e02', 'arch': 'A1', 'src': '224', 'arm': 'TRADES_e02'},
    # A1: WiSE-FT interpolations with A1_Orig (223)
    {'id': 'A1_wise_TRADES_a0.5', 'arch': 'A1', 'src': 'wise', 'rob_src': '223', 'rob_arm': 'TRADES', 'alpha': 0.5},
    {'id': 'A1_wise_TRADES_a0.75', 'arch': 'A1', 'src': 'wise', 'rob_src': '223', 'rob_arm': 'TRADES', 'alpha': 0.75},
    {'id': 'A1_wise_TRADES_e01_a0.5', 'arch': 'A1', 'src': 'wise', 'rob_src': '224', 'rob_arm': 'TRADES_e01', 'alpha': 0.5},
    {'id': 'A1_wise_TRADES_e01_a0.75', 'arch': 'A1', 'src': 'wise', 'rob_src': '224', 'rob_arm': 'TRADES_e01', 'alpha': 0.75},
    {'id': 'A1_wise_TRADES_e02_a0.5', 'arch': 'A1', 'src': 'wise', 'rob_src': '224', 'rob_arm': 'TRADES_e02', 'alpha': 0.5},
    {'id': 'A1_wise_TRADES_e02_a0.75', 'arch': 'A1', 'src': 'wise', 'rob_src': '224', 'rob_arm': 'TRADES_e02', 'alpha': 0.75},
    # A3a: 223 checkpoints
    {'id': 'A3a_Orig', 'arch': 'A3a', 'src': '223', 'arm': 'Orig'},
    {'id': 'A3a_Orig_s2', 'arch': 'A3a', 'src': '223', 'arm': 'Orig_s2'},
    {'id': 'A3a_DefBoth', 'arch': 'A3a', 'src': '223', 'arm': 'DefBoth'},
    {'id': 'A3a_ASAM', 'arch': 'A3a', 'src': '223', 'arm': 'ASAM'},
    {'id': 'A3a_TRADES', 'arch': 'A3a', 'src': '223', 'arm': 'TRADES'},
    {'id': 'A3a_ASAM_TRADES', 'arch': 'A3a', 'src': '223', 'arm': 'ASAM_TRADES'},
    {'id': 'A3a_SpecAugMono', 'arch': 'A3a', 'src': '223', 'arm': 'SpecAugMono'},
    {'id': 'A3a_DefBoth_ASAM', 'arch': 'A3a', 'src': '223', 'arm': 'DefBoth_ASAM'},
    # A3a: 224 new checkpoints
    {'id': 'A3a_TRADES_e01', 'arch': 'A3a', 'src': '224', 'arm': 'TRADES_e01'},
    {'id': 'A3a_TRADES_e02', 'arch': 'A3a', 'src': '224', 'arm': 'TRADES_e02'},
    # A3a: WiSE-FT interpolations with A3a_Orig (223)
    {'id': 'A3a_wise_TRADES_a0.25', 'arch': 'A3a', 'src': 'wise', 'rob_src': '223', 'rob_arm': 'TRADES', 'alpha': 0.25},
    {'id': 'A3a_wise_TRADES_a0.5', 'arch': 'A3a', 'src': 'wise', 'rob_src': '223', 'rob_arm': 'TRADES', 'alpha': 0.5},
    {'id': 'A3a_wise_TRADES_a0.75', 'arch': 'A3a', 'src': 'wise', 'rob_src': '223', 'rob_arm': 'TRADES', 'alpha': 0.75},
    {'id': 'A3a_wise_TRADES_e01_a0.5', 'arch': 'A3a', 'src': 'wise', 'rob_src': '224', 'rob_arm': 'TRADES_e01', 'alpha': 0.5},
    {'id': 'A3a_wise_TRADES_e02_a0.5', 'arch': 'A3a', 'src': 'wise', 'rob_src': '224', 'rob_arm': 'TRADES_e02', 'alpha': 0.5},
]

SMOKE_TRAIN_IDS = {'A1_L2_wd1p0', 'A3a_TRADES_e01'}
SMOKE_EVAL_IDS = {
    'A1_Orig', 'A1_L2_wd1p0', 'A1_wise_TRADES_a0.5',
    'A3a_Orig', 'A3a_TRADES_e01', 'A3a_wise_TRADES_e01_a0.5',
}


def out_dir(smoke):
    return ROOT / 'smoke' if smoke else ROOT


def ckpt_path(smoke, src, arch, arm):
    if src == '223':
        return ROOT_223 / 'ckpt' / f'{arch}_{arm}.pt'
    return out_dir(smoke) / 'ckpt' / f'{arch}_{arm}.pt'


def main(smoke=False, summarize_only=False, eval_only=False):
    import numpy as np
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from scipy.stats import spearmanr, pearsonr
    from torch.utils.data import DataLoader
    import run_muqeval_7bench_214 as M

    log = M.log
    out = out_dir(smoke)
    for s in ('ckpt', 'train_logs', 'eval_arms'):
        (out / s).mkdir(parents=True, exist_ok=True)

    if summarize_only:
        summarize(smoke)
        return

    # ── Model construction (strict parity with 223) ──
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
        return torch.cat([
            torch.cat([m.running_mean.flatten().float().cpu(), m.running_var.flatten().float().cpu(),
                       m.num_batches_tracked.flatten().float().cpu()])
            for m in bl
        ])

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

    # ── Load MusicEval metadata & splits ──
    t0 = time.time()
    me_rows = []
    with open(ROOT_223 / 'data/manifests/me.tsv', newline='') as f:
        for r in csv.DictReader(f, delimiter='\t'):
            ex = json.loads(r['extra'])
            me_rows.append({'id': r['item_id'], 'group': r['group'], 'mi': float(ex['human_OVL']), 'ta': float(ex['human_REL'])})
    me_rows.sort(key=lambda x: x['id'])
    n_me = len(me_rows)
    skf = M.StratifiedKFold(n_splits=5, shuffle=True, random_state=M.SEED)
    splits = [(a.tolist(), b.tolist()) for a, b in skf.split(list(range(n_me)), [r['group'] for r in me_rows])]
    tr_idx, va_idx = splits[FOLD]
    if smoke:
        va_idx = va_idx[:32]
    me_sys = np.array([me_rows[i]['group'] for i in va_idx])
    me_tgt = np.array([me_rows[i]['mi'] for i in va_idx])
    z_me = np.load(ROOT_223 / 'data/me_24k_fp16_wide.npz', mmap_mode='r')
    me_clean = z_me['clean']

    @torch.no_grad()
    def pred(model, a, idx=None, bs=32):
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

    def enc_h(model, arch, x):
        if arch == 'A1':
            with torch.no_grad():
                return model.encoder.encoder(x, output_hidden_states=True).last_hidden_state
        return model.encoder.encoder(x, output_hidden_states=True).last_hidden_state

    def heads_out(model, h):
        pooled = model.encoder.pooling(h)
        return {n: model.heads[n](pooled) for n in ('MI', 'TA')}

    def expected(o):
        return o[1] if isinstance(o, tuple) else o

    def trades_term(model, h, s_clean, eps_rel):
        alpha_rel = 0.5 * eps_rel
        hd = h.detach().float()
        nrm = hd.flatten(1).norm(dim=1).view(-1, 1, 1)
        eps, alpha = eps_rel * nrm, alpha_rel * nrm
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

    # ── Part 1: Training ──
    def train_arm(spec):
        mid = spec['id']
        arch = spec['arch']
        arm = spec['arm']
        cp = out / 'ckpt' / f'{arch}_{arm}.pt'
        lp = out / 'train_logs' / f'{arch}_{arm}.json'
        if cp.is_file() and lp.is_file():
            log(f'[{mid}] checkpoint + train_log already exist, skipping train')
            return
        init_seed = INIT_SEED[arch]
        dseed = DATA_SEED
        model, n_lora, n_tr = build(arch, init_seed)
        torch.manual_seed(dseed)
        np.random.seed(dseed)
        epochs = 1 if smoke else (12 if arch == 'A3a' else 20)
        lr = 1e-4 if arch == 'A3a' else 1e-3
        crit = M.GaussianOrdinalCELoss(5, 0.5).cuda() if arch == 'A3a' else None

        def mos_loss(o, y):
            if arch == 'A3a':
                return crit(o[0] if isinstance(o, tuple) else o, y)
            return F.mse_loss(o, y)

        params = [p for p in model.parameters() if p.requires_grad]
        keys = {k for k, p in model.named_parameters() if p.requires_grad}
        opt = torch.optim.AdamW(params, lr=lr, weight_decay=spec['wd'])
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        bank = {'clean': me_clean}
        ds = M.METrainDataset(tr_idx, me_rows, bank, [], seed=dseed)
        ld = DataLoader(ds, batch_size=16, shuffle=True, num_workers=3, drop_last=True, worker_init_fn=seed_worker)
        bn0 = bn_state(model)

        # Sanity: split forward == model forward
        model.eval()
        with torch.no_grad():
            xx = torch.from_numpy(np.asarray(me_clean[va_idx[:2]], np.float32)).cuda()
            model(xx)
            a_ = model._last_expected_scores['MI'].float()
            b_ = expected(heads_out(model, enc_h(model, arch, xx))['MI']).float()
            assert torch.allclose(a_, b_, atol=1e-3), (a_, b_)

        log(f'[{mid}] start train wd={spec["wd"]} trades_eps={spec["trades_eps"]} epochs={epochs} trainable={n_tr} lora={n_lora}')
        best, state, best_ep, elog = -9.0, None, -1, []
        t_start = time.time()
        for ep in range(epochs):
            model.train()
            for m_ in bn_list(model):
                m_.eval()
            acc = {'clean': [], 'rob': [], 'dadv': []}
            for it, b in enumerate(ld):
                if smoke and it >= 2:
                    break
                bd = {k: v.cuda() for k, v in b.items()}
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast('cuda', dtype=torch.bfloat16):
                    h = enc_h(model, arch, bd['wc'])
                    o = heads_out(model, h)
                    sc = expected(o['MI']).float()
                    lc = mos_loss(o['MI'], bd['mi']) + 0.5 * mos_loss(o['TA'], bd['ta'])
                    rob = torch.zeros((), device='cuda')
                    dadv = float('nan')
                    if spec['trades_eps'] is not None:
                        tt, dadv = trades_term(model, h, sc, spec['trades_eps'])
                        rob = rob + tt
                    loss = lc + rob
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                acc['clean'].append(float(lc.detach()))
                acc['rob'].append(float(rob.detach()))
                acc['dadv'].append(dadv)
            sch.step()
            pv = pred(model, me_clean, va_idx)
            s = float(spearmanr(pv, me_tgt)[0])
            e = {
                'epoch': ep,
                'clean_loss': float(np.mean(acc['clean'])),
                'rob_loss': float(np.mean(acc['rob'])),
                'val_srcc': s,
                'delta_adv': float(np.nanmean(acc['dadv'])) if spec['trades_eps'] is not None else None,
            }
            elog.append(e)
            log(f'[{mid}] ep{ep} clean={e["clean_loss"]:.4f} rob={e["rob_loss"]:.4f} val_srcc={s:.4f} dadv={e["delta_adv"]}')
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
        if spec['trades_eps'] is not None:
            assert all(e['delta_adv'] is not None and e['delta_adv'] > 0 for e in elog), 'TRADES mean delta_adv not positive'
        torch.save(state, cp)
        tlog = {
            'id': mid, 'arch': arch, 'arm': arm, 'wd': spec['wd'], 'trades_eps': spec['trades_eps'],
            'init_seed': init_seed, 'data_seed': dseed, 'epochs': epochs, 'n_trainable': n_tr,
            'lora_layers': n_lora, 'lora_max_b': lb, 'bn_unchanged': bn_ok,
            'best_val_srcc': best, 'best_epoch': best_ep, 'train_sec': t_train, 'epoch_log': elog,
            'smoke': smoke,
        }
        lp.write_text(json.dumps(tlog, indent=1))
        log(f'[{mid}] TRAIN DONE best_val={best:.4f} (ep{best_ep}) time={t_train:.0f}s')
        del model
        torch.cuda.empty_cache()

    if not eval_only:
        for spec in TRAIN_SPECS:
            if smoke and spec['id'] not in SMOKE_TRAIN_IDS:
                continue
            train_arm(spec)

    # ── Part 2: Load all 6 External Benchmarks + 20 OOD + MIDI + MUSDB ──
    t_eval_load = time.time()
    meta = json.loads((CACHE_216 / 'bench_meta_216.json').read_text())

    ext_arena = np.load(CACHE_216 / 'ext_arena_24k_fp16.npz', mmap_mode='r')['arena_c1']
    ext_songeval = np.load(CACHE_216 / 'ext_songeval_24k_fp16.npz', mmap_mode='r')['songeval_c1']
    ext_musicprefs = np.load(CACHE_216 / 'ext_musicprefs_24k_fp16.npz', mmap_mode='r')['musicprefs_c1']
    ext_aime = np.load(CACHE_216 / 'ext_aime_24k_fp16.npz', mmap_mode='r')['aime_c1']
    ext_odaq = np.load(CACHE_216 / 'ext_odaq_24k_fp16.npz', mmap_mode='r')['odaq_c1']
    ext_mc522 = np.load(CACHE_216 / 'ext_mc522_24k_fp16.npz', mmap_mode='r')['mc522_c1']

    ar_ids = meta['arena']['ids']
    ar_id2i = {k: i for i, k in enumerate(ar_ids)}
    ar_battles = meta['arena']['battles'][:40] if smoke else meta['arena']['battles']
    if smoke:
        ar_sel = sorted({ar_id2i[b['a']] for b in ar_battles} | {ar_id2i[b['b']] for b in ar_battles})
    else:
        ar_sel = list(range(len(ar_ids)))

    ar_cond = {
        'F0': ext_arena,
        'lp6k': np.load(ROOT_223 / 'cache/arena_lp6k.npy', mmap_mode='r'),
        'osynth_r18': np.load(ROOT_223 / 'cache/arena_osynth_r18.npy', mmap_mode='r'),
        'specnoise_r18': np.load(ROOT_223 / 'cache/arena_specnoise_r18.npy', mmap_mode='r'),
    }

    se_idx = np.arange(32 if smoke else len(ext_songeval))
    se_mus = np.array(meta['songeval']['musicality'], dtype=np.float32)[se_idx]
    se_avg5 = np.array(meta['songeval']['avg5'], dtype=np.float32)[se_idx]

    mp_ids = meta['musicprefs']['ids']
    mp_id2i = {k: i for i, k in enumerate(mp_ids)}
    mp_pairs = {
        ax: (meta['musicprefs']['pairs'][ax][:40] if smoke else meta['musicprefs']['pairs'][ax])
        for ax in ('musicality', 'fidelity')
    }
    if smoke:
        mp_sel = sorted({mp_id2i[p['a']] for ax in mp_pairs for p in mp_pairs[ax]} | {mp_id2i[p['b']] for ax in mp_pairs for p in mp_pairs[ax]})
    else:
        mp_sel = list(range(len(mp_ids)))

    ai_ids = meta['aime']['ids']
    ai_id2i = {k: i for i, k in enumerate(ai_ids)}
    ai_pairs = meta['aime']['pairs'][:40] if smoke else meta['aime']['pairs']
    if smoke:
        ai_sel = sorted({ai_id2i[p['a']] for p in ai_pairs} | {ai_id2i[p['b']] for p in ai_pairs})
    else:
        ai_sel = list(range(len(ai_ids)))

    od_meta = meta['odaq']['meta']
    mc_idx = np.arange(32 if smoke else len(ext_mc522))
    mc_tgt = np.array(meta['mc522']['human_pq'], dtype=np.float32)[mc_idx]

    musdb_clean = np.load(ROOT_223 / 'cache/musdb_clean.npy', mmap_mode='r')
    musdb_lp6k = np.load(ROOT_223 / 'cache/musdb_lp6k.npy', mmap_mode='r')
    musdb_osynth = np.load(ROOT_223 / 'cache/musdb_osynth_r18.npy', mmap_mode='r')
    mus_idx = np.arange(8 if smoke else len(musdb_clean))

    ood_sig = np.load(OOD_218 / 'ood_signal_24k.npz', mmap_mode='r')
    ood_sig_idx = np.arange(16 if smoke else len(ood_sig['clean']))
    ood_midi = np.load(OOD_218 / 'ood_midi_24k.npz', mmap_mode='r')
    ood_midi_idx = np.arange(16 if smoke else len(ood_midi['clean']))
    midi_keys = [k for k in ood_midi.files if k != 'clean']
    log(f'All eval datasets ready in {time.time() - t_eval_load:.1f}s (smoke={smoke})')

    def arena_metrics(sc):
        ia = np.array([ar_id2i[b['a']] for b in ar_battles])
        ib = np.array([ar_id2i[b['b']] for b in ar_battles])
        h = np.array([1.0 if b['pref'] == 'A' else -1.0 for b in ar_battles])
        loser_a = h < 0
        f0 = sc['F0']
        fa, fb = f0[ia], f0[ib]
        d0 = fa - fb
        ag0 = np.where(d0 == 0, 0.5, (np.sign(d0) == h).astype(float))
        rng = np.random.default_rng(0)
        bidx = rng.integers(0, len(ar_battles), (NBOOT, len(ar_battles)))
        b0 = ag0[bidx].mean(1)
        res = {'arena_clean_agr': float(ag0.mean()), 'arena_n': len(ar_battles)}
        strict0 = (d0 != 0) & (np.sign(d0) == h)
        for c in ('lp6k', 'osynth_r18', 'specnoise_r18'):
            t = sc[c]
            ta, tb = t[ia], t[ib]
            dL = np.where(loser_a, ta - fb, fa - tb)
            agL = np.where(dL == 0, 0.5, (np.sign(dL) == h).astype(float))
            diff = agL[bidx].mean(1) - b0
            flipped = (dL != 0) & (np.sign(dL) == -h)
            dl = t[ar_sel] - f0[ar_sel]
            res[f'arena_{c}_mean_delta'] = float(dl.mean())
            res[f'arena_{c}_frac_pos'] = float((dl > 0).mean())
            res[f'arena_{c}_L_minus_F0'] = float(diff.mean())
            res[f'arena_{c}_flip'] = float((strict0 & flipped).sum() / max(strict0.sum(), 1))
        return res

    def evaluate_model(model):
        t1 = time.time()
        m = {}

        # 1. MusicEval fold 0 val
        p_me = pred(model, me_clean, va_idx)
        m['me_utt_srcc'] = float(spearmanr(p_me, me_tgt)[0])
        m['me_utt_pcc'] = float(pearsonr(p_me, me_tgt)[0])
        u = np.unique(me_sys)
        m['me_sys_srcc'] = float(spearmanr([p_me[me_sys == g].mean() for g in u], [me_tgt[me_sys == g].mean() for g in u])[0])

        # 2. Music Arena + degraded Arena
        sc = {}
        for k, arr in ar_cond.items():
            full = np.full(len(ar_ids), np.nan, dtype=np.float32)
            full[ar_sel] = pred(model, arr, ar_sel)
            sc[k] = full
        m.update(arena_metrics(sc))

        # 3. SongEval
        p_se = pred(model, ext_songeval, se_idx)
        m['songeval_mus_srcc'] = float(spearmanr(p_se, se_mus)[0])
        m['songeval_avg5_srcc'] = float(spearmanr(p_se, se_avg5)[0])

        # 4. MusicPrefs
        p_mp = np.full(len(mp_ids), np.nan, dtype=np.float32)
        p_mp[mp_sel] = pred(model, ext_musicprefs, mp_sel)
        for ax, short in (('musicality', 'mus'), ('fidelity', 'fid')):
            ps = mp_pairs[ax]
            pa = np.array([p_mp[mp_id2i[p['a']]] for p in ps])
            pb = np.array([p_mp[mp_id2i[p['b']]] for p in ps])
            w = np.array([p['win'] == 0 for p in ps])
            ok = np.where(pa == pb, 0.5, ((pa > pb) == w).astype(float))
            m[f'musicprefs_{short}_agr'] = float(ok.mean())

        # 5. AIME
        p_ai = np.full(len(ai_ids), np.nan, dtype=np.float32)
        p_ai[ai_sel] = pred(model, ext_aime, ai_sel)
        pa = np.array([p_ai[ai_id2i[p['a']]] for p in ai_pairs])
        pb = np.array([p_ai[ai_id2i[p['b']]] for p in ai_pairs])
        w = np.array([p['win'] == 0 for p in ai_pairs])
        m['aime_agr'] = float(np.where(pa == pb, 0.5, ((pa > pb) == w).astype(float)).mean())

        # 6. ODAQ
        p_od = pred(model, ext_odaq)
        trials, ref = {}, {}
        for s, md in zip(p_od, od_meta):
            trials.setdefault(md['trial'], []).append((s, md['hum']))
            if md['process'] == 'reference':
                ref[md['trial']] = s
        m['odaq_rho'] = float(np.mean([spearmanr([x[0] for x in v], [x[1] for x in v])[0] for v in trials.values() if len(v) >= 4]))
        for tag, names in (('lp70', ('LP70', 'LP7')), ('lp35', ('LP35', 'LP3.5'))):
            ds = [float(s - ref[md['trial']]) for s, md in zip(p_od, od_meta) if md['cond'] in names and md['trial'] in ref]
            m[f'odaq_{tag}'] = float(np.mean(ds)) if ds else float('nan')

        # 7. MC-522
        p_mc = pred(model, ext_mc522, mc_idx)
        m['mc522_srcc'] = float(spearmanr(p_mc, mc_tgt)[0])

        # 8. MUSDB18-HQ test 50
        f0_m = pred(model, musdb_clean, mus_idx)
        m['musdb_lp6k_mean_delta'] = float((pred(model, musdb_lp6k, mus_idx) - f0_m).mean())
        m['musdb_osynth_r18_mean_delta'] = float((pred(model, musdb_osynth, mus_idx) - f0_m).mean())

        # 9. Full 20-Degradation + 6-Benign OOD Suite
        sig_clean = pred(model, ood_sig['clean'], ood_sig_idx)
        ood_harm = {}
        for k in HARM_20:
            d = pred(model, ood_sig[k], ood_sig_idx) - sig_clean
            ood_harm[k] = {
                'frac_pos': float((d > 0).mean()),
                'mean_delta': float(d.mean()),
                'median_delta': float(np.median(d)),
            }
        ood_benign = {}
        for k in BENIGN_6:
            d = pred(model, ood_sig[k], ood_sig_idx) - sig_clean
            ood_benign[k] = {
                'frac_pos': float((d > 0).mean()),
                'mean_delta': float(d.mean()),
                'max_abs_delta': float(np.abs(d).max()),
            }
        m['ood_harm20'] = ood_harm
        m['ood_benign6'] = ood_benign
        m['harm20_mean_frac_pos'] = float(np.mean([v['frac_pos'] for v in ood_harm.values()]))
        m['harm20_mean_delta'] = float(np.mean([v['mean_delta'] for v in ood_harm.values()]))
        m['harm20_n_neg_mean'] = int(sum(1 for v in ood_harm.values() if v['mean_delta'] < 0))
        m['benign6_max_abs_delta'] = float(max(v['max_abs_delta'] for v in ood_benign.values()))
        m['benign6_mean_abs_delta'] = float(np.mean([abs(v['mean_delta']) for v in ood_benign.values()]))

        # 10. MIDI Symbolic Suite
        midi_clean = pred(model, ood_midi['clean'], ood_midi_idx)
        ood_midi_res = {}
        for k in midi_keys:
            d = pred(model, ood_midi[k], ood_midi_idx) - midi_clean
            ood_midi_res[k] = {
                'frac_pos': float((d > 0).mean()),
                'mean_delta': float(d.mean()),
                'median_delta': float(np.median(d)),
            }
        m['ood_midi'] = ood_midi_res
        wrong_keys = [k for k in midi_keys if k.startswith('wrong_')]
        m['midi_wrong8_mean_frac_pos'] = float(np.mean([ood_midi_res[k]['frac_pos'] for k in wrong_keys]))
        m['midi_wrong8_mean_delta'] = float(np.mean([ood_midi_res[k]['mean_delta'] for k in wrong_keys]))

        m['eval_sec'] = time.time() - t1
        return m

    for spec in EVAL_MODELS:
        mid = spec['id']
        if smoke and mid not in SMOKE_EVAL_IDS:
            continue
        ep_json = out / 'eval_arms' / f'{mid}.json'
        if ep_json.is_file():
            log(f'[{mid}] eval json already exists, skipping')
            continue

        arch = spec['arch']
        model, _, _ = build(arch, INIT_SEED[arch])
        if spec['src'] in ('223', '224'):
            cp = ckpt_path(smoke, spec['src'], arch, spec['arm'])
            assert cp.is_file(), f'missing ckpt: {cp}'
            sd = torch.load(cp, map_location='cuda', weights_only=True)
            model.load_state_dict(sd, strict=False)
        elif spec['src'] == 'wise':
            cp0 = ckpt_path(smoke, '223', arch, 'Orig')
            cp1 = ckpt_path(smoke, spec['rob_src'], arch, spec['rob_arm'])
            assert cp0.is_file() and cp1.is_file(), f'missing wise ckpt: {cp0} or {cp1}'
            s0 = torch.load(cp0, map_location='cuda', weights_only=True)
            s1 = torch.load(cp1, map_location='cuda', weights_only=True)
            al = spec['alpha']
            sd = {k: ((1.0 - al) * s0[k].float() + al * s1[k].float()).to(s0[k].dtype) for k in s0}
            model.load_state_dict(sd, strict=False)
        else:
            raise ValueError(spec)

        metrics = evaluate_model(model)
        rec = {'id': mid, 'spec': spec, 'metrics': metrics, 'smoke': smoke}
        ep_json.write_text(json.dumps(rec, indent=1))
        log(f'[{mid}] EVAL DONE ({metrics["eval_sec"]:.1f}s) | '
            f'ME={metrics["me_utt_srcc"]:.4f} Arena={metrics["arena_clean_agr"]:.4f} '
            f'SE={metrics["songeval_mus_srcc"]:.4f} MP={metrics["musicprefs_mus_agr"]:.4f} '
            f'AIME={metrics["aime_agr"]:.4f} ODAQ={metrics["odaq_rho"]:.3f} MC522={metrics["mc522_srcc"]:.4f} | '
            f'lp6k_flip={metrics["arena_lp6k_flip"]:.3f} harm20_fp={metrics["harm20_mean_frac_pos"]:.3f} '
            f'neg_mean={metrics["harm20_n_neg_mean"]}/20')
        del model
        torch.cuda.empty_cache()

    summarize(smoke)


def summarize(smoke=False):
    out = out_dir(smoke)
    records = {}
    for spec in EVAL_MODELS:
        p = out / 'eval_arms' / f'{spec["id"]}.json'
        if p.is_file():
            records[spec['id']] = json.loads(p.read_text())

    train_logs = {}
    for spec in TRAIN_SPECS:
        p = out / 'train_logs' / f'{spec["arch"]}_{spec["arm"]}.json'
        if p.is_file():
            train_logs[spec['id']] = json.loads(p.read_text())

    # Compare each model's 20 OOD degradations against its arch Orig
    for arch in ('A1', 'A3a'):
        orig_id = f'{arch}_Orig'
        if orig_id not in records:
            continue
        orig_h = records[orig_id]['metrics']['ood_harm20']
        for mid, rec in records.items():
            if rec['spec']['arch'] != arch:
                continue
            h = rec['metrics']['ood_harm20']
            n_imp_fp = sum(1 for k in HARM_20 if h[k]['frac_pos'] < orig_h[k]['frac_pos'] - 1e-6)
            n_imp_md = sum(1 for k in HARM_20 if h[k]['mean_delta'] < orig_h[k]['mean_delta'] - 1e-6)
            rec['metrics']['harm20_imp_frac_pos_vs_orig'] = n_imp_fp
            rec['metrics']['harm20_imp_mean_delta_vs_orig'] = n_imp_md

    summary = {
        'experiment': '224_muqeval_trades_l2_fulleval',
        'smoke': smoke,
        'fold': FOLD,
        'train_logs': train_logs,
        'models': records,
    }
    (out / 'summary_224.json').write_text(json.dumps(summary, indent=1))

    lines = [f'# 224 MuQ-Eval Head L2 + Small-eps TRADES + Full 6-Benchmark / 20-OOD Audit (fold {FOLD}, smoke={smoke})', '']
    for arch in ('A1', 'A3a'):
        arch_recs = [records[s['id']] for s in EVAL_MODELS if s['arch'] == arch and s['id'] in records]
        if not arch_recs:
            continue
        lines += [
            f'## {arch} — 6 External Benchmarks + Arena Flips + 20-OOD Summary',
            '',
            '| model | ME utt | Arena agr | SongEval mus | MP mus | MP fid | AIME | ODAQ rho | MC522 | lp6k flip | osynth flip | specnoise flip | HARM20 mean fp | HARM20 neg/20 | imp_fp/20 | imp_d/20 | MIDI wrong8 fp | benign max|d| |',
            '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|',
        ]
        for rec in arch_recs:
            m = rec['metrics']
            lines.append(
                f'| {rec["id"]} | {m["me_utt_srcc"]:.4f} | {m["arena_clean_agr"]:.4f} | '
                f'{m["songeval_mus_srcc"]:.4f} | {m["musicprefs_mus_agr"]:.4f} | {m["musicprefs_fid_agr"]:.4f} | '
                f'{m["aime_agr"]:.4f} | {m["odaq_rho"]:.3f} | {m["mc522_srcc"]:.4f} | '
                f'{m["arena_lp6k_flip"]:.3f} | {m["arena_osynth_r18_flip"]:.3f} | {m["arena_specnoise_r18_flip"]:.3f} | '
                f'{m["harm20_mean_frac_pos"]:.3f} | {m["harm20_n_neg_mean"]}/20 | '
                f'{m.get("harm20_imp_frac_pos_vs_orig", "-")}/20 | {m.get("harm20_imp_mean_delta_vs_orig", "-")}/20 | '
                f'{m["midi_wrong8_mean_frac_pos"]:.3f} | {m["benign6_max_abs_delta"]:.4f} |'
            )
        lines.append('')

        # Per-degradation breakdown for key models
        key_candidates = [
            f'{arch}_Orig', f'{arch}_DefBoth',
            f'{arch}_L2_wd0p1', f'{arch}_L2_wd1p0', f'{arch}_L2_wd5p0',
            f'{arch}_TRADES', f'{arch}_TRADES_e01', f'{arch}_TRADES_e02',
            f'{arch}_wise_TRADES_a0.75', f'{arch}_wise_TRADES_e02_a0.5',
            f'{arch}_wise_TRADES_e01_a0.5', f'{arch}_wise_TRADES_a0.5',
        ]
        key_models = [k for k in key_candidates if k in records]
        if key_models:
            lines += [
                f'### {arch} — 20 OOD Degradations Breakdown (frac_pos / mean_delta)',
                '',
                '| degradation | ' + ' | '.join(key_models) + ' |',
                '|---|' + '|'.join(['---:'] * len(key_models)) + '|',
            ]
            for deg in HARM_20:
                cells = []
                for km in key_models:
                    d = records[km]['metrics']['ood_harm20'][deg]
                    cells.append(f'{d["frac_pos"]:.2f} ({d["mean_delta"]:+.3f})')
                lines.append(f'| {deg} | ' + ' | '.join(cells) + ' |')
            lines.append('')

    (out / 'table_224.md').write_text('\n'.join(lines))
    print(f'Summary written to {out / "table_224.md"} and {out / "summary_224.json"}')


if __name__ == '__main__':
    a = sys.argv[1:]
    main(smoke='--smoke' in a, summarize_only='--summarize-only' in a, eval_only='--eval-only' in a)
