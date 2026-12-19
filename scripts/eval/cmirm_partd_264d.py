#!/usr/bin/env python
"""264 Part D: does the A1* simplification (weight averaging of two defense heads +
closed-form rank-1 ME4 update) transfer to CMI-RM?  Backbone frozen, head only.

NOTE (deviation from spec, verified on a real batch): the score used by 215b is
`out['scores'][:,1]` = `score_projector(eval_audio_embedding)[:,1]`; `quality_head`
is never called in forward_raw_text. So the head studied here is `score_projector`
(LN -> Linear(768,768) -> ReLU -> Linear(768,2)), column 1.  head_score(head,e)=head(e)[:,1].

Stage 1 (featurize, GPU): cache the 768-d input of the head for every array.
Stage 2 (arms, cheap): train / edit heads on cached features and evaluate.
"""
import argparse
import copy
import csv
import gc
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, '/home/kojiek/MeanAudio/scripts/eval')
import run_cmirm_defense_215b as A  # noqa: E402  (sets OMP threads, imports torch etc.)

import numpy as np  # noqa: E402
import torch  # noqa: E402
import scipy.stats as st  # noqa: E402
from scipy.stats import spearmanr, rankdata  # noqa: E402

REPO = Path('/home/kojiek/MeanAudio')
OUT_ROOT = Path('/mnt/seagate/eval_264d_cmirm')
R2 = A.R2
CACHE214 = A.CACHE214
ME_KEYS = ['clean', 'lp6k', 'lp4k', 'specnoise_r18', 'pink_r18', 'gain_m6', 'gain_p6']
STRESS_KEYS = ['clean', 'white_snr10', 'gain_m6', 'lp6k', 'osynth_r18', 'pink_r18']
D4 = ['lp6k', 'lp4k', 'specnoise_r18', 'pink_r18']
GAINS = ['gain_m6', 'gain_p6']
MARGINS_MOS = [0.3, 0.6, 0.0125, 0.0125]
log = A.log


def head_score(head, e):
    """Exact mapping from cached feature to the 215b score: column 1 of score_projector."""
    return head(e)[:, 1]


# ----------------------------------------------------------------------------- stage 1
def featurize(out_dir, smoke):
    feats = out_dir / 'feats'
    feats.mkdir(parents=True, exist_ok=True)
    n_lim = 64 if smoke else None
    manifest_p = feats / 'manifest.json'
    manifest = json.loads(manifest_p.read_text()) if manifest_p.exists() else {'arrays': {}}

    t0 = time.time()
    bench, ext_wavs = A.load_benchmarks_and_cache()
    if smoke:
        ext_wavs = {k: v[:n_lim] for k, v in ext_wavs.items()}
    stress = A.build_arena300_stress(ext_wavs['arena_c1'])

    with A.muq_hf_cache():
        wrapper = A.newmetrics_cmirm._load('cuda', False)
    model = wrapper.model.cuda().eval()
    head_fp32 = copy.deepcopy(model.score_projector).float().eval()
    torch.save({k: v.detach().cpu() for k, v in head_fp32.state_dict().items()}, feats / 'head_orig.pt')
    cap = {}
    hk = model.score_projector.register_forward_hook(lambda m, i, o: cap.__setitem__('e', i[0].detach()))

    def run(name, arr):
        if (feats / f'{name}.npy').exists() and (feats / f'{name}.score.npy').exists():
            log(f'  skip {name}')
            return
        shp = arr.shape
        flat = arr.reshape(-1, shp[-1])
        N = len(flat)
        F_ = np.empty((N, 768), np.float32)
        S_ = np.empty(N, np.float32)
        mx = 0.0
        for s in range(0, N, 24):
            x = torch.from_numpy(flat[s:s + 24].astype(np.float32)).cuda()
            with torch.no_grad(), torch.amp.autocast('cuda', dtype=torch.bfloat16):
                q = A.forward_quality(model, x)
            e = cap['e'].float()
            with torch.no_grad():
                hs = head_score(head_fp32, e)
            d = (hs - q.float()).abs().max().item()
            mx = max(mx, d)
            if s == 0 and name == first_name[0]:
                print(f'[MAPPING] first batch max |head_score(e) - scores[:,1]| = {d:.5f} (e dtype under autocast: {cap["e"].dtype})', flush=True)
                assert d < 0.02, f'head_score mapping mismatch {d}'
            F_[s:s + 24] = e.cpu().numpy()
            S_[s:s + 24] = q.float().cpu().numpy()
        if len(shp) == 3:
            F_ = F_.reshape(shp[0], shp[1], 768)
            S_ = S_.reshape(shp[0], shp[1])
        np.save(feats / f'{name}.npy', F_)
        np.save(feats / f'{name}.score.npy', S_)
        manifest['arrays'][name] = {'shape': list(F_.shape), 'max_head_diff': mx}
        manifest_p.write_text(json.dumps(manifest, indent=1))
        log(f'  {name}: {F_.shape} maxdiff={mx:.4f}  [{time.time() - t0:.0f}s]')

    first_name = ['stress_clean']
    for k in STRESS_KEYS:
        run(f'stress_{k}', stress[k])
    for k, v in ext_wavs.items():
        run(f'ext_{k}', v)
    del stress, ext_wavs
    gc.collect()
    z = np.load(CACHE214 / 'me_24k_fp16_wide.npz')
    for k in ME_KEYS:
        if (feats / f'me_{k}.npy').exists():
            log(f'  skip me_{k}')
            continue
        arr = z[k]
        if smoke:
            arr = arr[:n_lim]
        run(f'me_{k}', arr)
        del arr
        gc.collect()
    hk.remove()
    manifest['max_head_diff_all'] = max(v['max_head_diff'] for v in manifest['arrays'].values())
    manifest['head'] = 'score_projector column 1 (quality_head unused in forward_raw_text)'
    manifest_p.write_text(json.dumps(manifest, indent=1))
    log(f'featurize done, global max head diff={manifest["max_head_diff_all"]:.4f}, {time.time() - t0:.0f}s')
    del model, wrapper
    torch.cuda.empty_cache()
    return bench


# ----------------------------------------------------------------------------- arms
def load_feats(out_dir):
    feats = out_dir / 'feats'
    Fd = {}
    for p in sorted(feats.glob('*.npy')):
        if p.name.endswith('.score.npy'):
            continue
        Fd[p.stem] = torch.from_numpy(np.load(p)).cuda()
    return Fd


def load_me_labels(n_lim=None):
    rows = []
    with open(R2 / 'manifests/me.tsv', newline='') as f:
        for r in csv.DictReader(f, delimiter='\t'):
            ex = json.loads(r['extra'])
            rows.append((r['item_id'], float(ex['human_OVL']), float(ex['human_REL'])))
    rows.sort(key=lambda x: x[0])
    ovl = np.array([r[1] for r in rows], np.float32)
    rel = np.array([r[2] for r in rows], np.float32)
    if n_lim:
        ovl, rel = ovl[:n_lim], rel[:n_lim]
    return ovl, rel


def new_head(state):
    h = copy.deepcopy(A.newmetrics_cmirm_head_template) if False else None
    return h


def make_head(state):
    h = torch.nn.Sequential(torch.nn.LayerNorm(768), torch.nn.Linear(768, 768), torch.nn.ReLU(),
                            torch.nn.Linear(768, state['3.weight'].shape[0])).cuda().float()
    h.load_state_dict({k: v.cuda().float() for k, v in state.items()})
    return h


def f_of(head, e):
    return head_score(head, e)


def train_head(kind, state0, Fme, tq, seed, epochs=30, bs=128):
    torch.manual_seed(seed)
    head = make_head(state0)
    opt = torch.optim.AdamW(head.parameters(), lr=1e-3, weight_decay=0.01)
    sigma_T = tq.std().item()
    N = len(tq)
    g = torch.Generator(device='cpu').manual_seed(seed)
    for ep in range(epochs):
        perm = torch.randperm(N, generator=g).cuda()
        tot = 0.0
        for s in range(0, N, bs):
            ix = perm[s:s + bs]
            ec = Fme['clean'][ix]
            fc = f_of(head, ec)
            loss = ((fc - tq[ix]) ** 2).mean()
            if kind == 'D':
                pen = 0.0
                for k in D4:
                    pen = pen + torch.relu(f_of(head, Fme[k][ix]) - fc.detach() + 0.1 * sigma_T).pow(2).mean()
                loss = loss + 2.0 * pen / len(D4)
                gp = 0.0
                for k in GAINS:
                    gp = gp + (f_of(head, Fme[k][ix]) - fc).pow(2).mean()
                loss = loss + 0.3 * gp / len(GAINS)
            else:  # E: embed-TRADES, 3-step L2 PGD on clean feature
                r = 0.05 * ec.norm(dim=1, keepdim=True)
                delta = torch.zeros_like(ec)
                for _ in range(3):
                    delta.requires_grad_(True)
                    gr, = torch.autograd.grad(f_of(head, ec + delta).sum(), delta)
                    gr = gr / (gr.norm(dim=1, keepdim=True) + 1e-12)
                    delta = (delta.detach() + gr * r / 2)
                    n = delta.norm(dim=1, keepdim=True)
                    delta = delta * torch.clamp(r / (n + 1e-12), max=1.0)
                fadv = f_of(head, ec + delta.detach())
                loss = loss + 2.0 * torch.relu(fadv - fc.detach()).pow(2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item() * len(ix)
        if ep in (0, epochs - 1):
            log(f'    [{kind} seed{seed}] ep{ep} loss={tot / N:.5f}')
    return {k: v.detach().clone() for k, v in head.state_dict().items()}


def avg_state(a, b):
    return {k: 0.5 * (a[k] + b[k]) for k in a}


@torch.no_grad()
def fit_me4(state, Fme, sigma_T, tq, ovl, rel, label_mode, ridge=0.3, step=0.45):
    """Port of 264 fit_me4_only to LN->Linear->ReLU->Linear head (column 1)."""
    head = make_head(state)
    ln, l1, l2 = head[0], head[1], head[3]
    U = {k: ln(Fme[k]).double() for k in ['clean'] + D4}
    z = U['clean']
    mu = z.mean(0)
    X = z - mu
    v = l2.weight[1].double()
    act = l1(ln(Fme['clean'])).double()
    g = (act > 0).double().mean(0)
    gv = g * v
    a = gv / gv.square().sum().clamp_min(1e-4)
    p = {k: f_of(head, Fme[k]).double() for k in ['clean'] + D4}
    s = sigma_T / float(np.std(ovl))
    if label_mode == 'nolab':
        t = torch.zeros_like(p['clean'])
        relv = torch.zeros_like(t)
        rel_w = 0.0
    else:
        ov = torch.from_numpy(ovl).cuda().double()
        yp = (ov - ov.mean()) / ov.std() * sigma_T + tq.double().mean()
        t = yp - p['clean']
        t = t - t.mean()
        rl = torch.from_numpy(rel).cuda().double()
        relv = (rl - rl.mean()) / rl.std() * sigma_T
        relv = relv - relv.mean()
        rel_w = -0.45
    L = X.T @ X
    reg = (L.trace() / z.shape[1]) * torch.eye(z.shape[1], dtype=torch.float64, device=z.device)
    rhs = X.T @ t + rel_w * (X.T @ relv)
    for k, m in zip(D4, MARGINS_MOS):
        D = U[k] - z
        delta = p[k] - p['clean']
        L = L + 0.25 * (D.T @ D)
        rhs = rhs - 0.25 * (D.T @ (delta + m * s))
    w = torch.linalg.solve(L + ridge * reg, rhs) * step
    new = {k: v_.clone() for k, v_ in state.items()}
    new['1.weight'] = state['1.weight'] + (a[:, None] * w[None]).float()
    new['1.bias'] = state['1.bias'] - (a * (mu @ w)).float()
    return new


@torch.no_grad()
def score_arrays(state, Fd):
    head = make_head(state)
    out = {}
    for k, e in Fd.items():
        if k.startswith('me_'):
            continue
        if e.dim() == 3:
            N, K, D = e.shape
            out[k] = f_of(head, e.reshape(N * K, D)).reshape(N, K).cpu().numpy()
        else:
            out[k] = f_of(head, e).cpu().numpy()
    return out


def evaluate_scores(sc, bench, smoke=False):
    res = {'stress_arena300': {}, 'external': {}}
    c = sc['stress_clean']
    for k in STRESS_KEYS[1:]:
        d = sc[f'stress_{k}'] - c
        res['stress_arena300'][k] = {'mean_delta': float(d.mean()), 'frac_pos': float((d > 0).mean()),
                                     'abs_mean': float(np.abs(d).mean())}
    if smoke:
        return res
    preds = {k[4:]: (v.mean(axis=1) if v.ndim == 2 else v) for k, v in sc.items() if k.startswith('ext_')}
    ex = res['external']
    for mode in ('arena_c1', 'arena_c3'):
        id2s = dict(zip(bench['arena']['ids'], preds[mode]))
        ok = np.array([(id2s[b['a']] > id2s[b['b']]) == (b['pref'] == 'A') for b in bench['arena']['battles']], bool)
        ex[mode] = {'agreement': float(ok.mean()), '_ok': ok}
    for mode in ('songeval_c1', 'songeval_c3'):
        p = preds[mode]
        ex[mode] = {'srcc_musicality': float(spearmanr(p, bench['songeval']['musicality'])[0]),
                    'srcc_avg5': float(spearmanr(p, bench['songeval']['avg5'])[0]), '_pred': p}
    id2s = dict(zip(bench['musicprefs']['ids'], preds['musicprefs_c1']))
    for ax in ('musicality', 'fidelity'):
        ps = bench['musicprefs']['pairs'][ax]
        ok = np.array([(id2s[p['audio_a'].removesuffix('.wav')] > id2s[p['audio_b'].removesuffix('.wav')]) == (p[ax] == 'a_wins')
                       for p in ps], bool)
        ex[f'musicprefs_{ax}'] = {'agreement': float(ok.mean()), '_ok': ok}
    id2s = dict(zip(bench['aime']['ids'], preds['aime_c1']))
    ok = np.array([(id2s[p['a']] > id2s[p['b']]) == (p['win'] == 0) for p in bench['aime']['pairs']], bool)
    ex['aime'] = {'agreement': float(ok.mean()), '_ok': ok}
    trials = {}
    for s, m in zip(preds['odaq_c1'], bench['odaq']['meta']):
        trials.setdefault(m['trial'], []).append((s, m['hum']))
    rhos = [float(spearmanr([x[0] for x in v], [x[1] for x in v])[0]) for v in trials.values() if len(v) >= 4]
    ex['odaq'] = {'within_trial_rho': float(np.mean(rhos))}
    p_mc = preds['mc522_c1']
    ex['mc522'] = {'srcc_human_pq': float(spearmanr(p_mc, bench['mc522']['human_pq'])[0]), '_pred': p_mc}
    return res


def avg_scores(list_sc):
    return {k: np.mean([s[k] for s in list_sc], axis=0) for k in list_sc[0]}


def boot_spearman_diff(pa, pb, y, B=2000, seed=264):
    rng = np.random.default_rng(seed)
    n = len(y)
    d = np.empty(B)
    for s in range(0, B, 200):
        idx = rng.integers(0, n, (min(200, B - s), n))
        ra = rankdata(pa[idx], axis=1)
        rb = rankdata(pb[idx], axis=1)
        ry = rankdata(y[idx], axis=1)

        def corr(x, yv):
            x = x - x.mean(1, keepdims=True)
            yv = yv - yv.mean(1, keepdims=True)
            return (x * yv).sum(1) / np.sqrt((x ** 2).sum(1) * (yv ** 2).sum(1))
        d[s:s + len(idx)] = corr(ra, ry) - corr(rb, ry)
    return d


def boot_agree_diff(oka, okb, B=2000, seed=264):
    rng = np.random.default_rng(seed)
    n = len(oka)
    diff = oka.astype(float) - okb.astype(float)
    d = np.array([diff[rng.integers(0, n, n)].mean() for _ in range(B)])
    return d


def ci(d):
    return float(d.mean()), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


def paired_boot(ra, rb, bench):
    """ra, rb are evaluate_scores results (seed-averaged scores). Returns {metric: (mean, lo, hi)} of ra - rb."""
    ea, eb = ra['external'], rb['external']
    out = {}
    for m in ('arena_c1', 'arena_c3', 'musicprefs_musicality', 'aime'):
        out[m] = ci(boot_agree_diff(ea[m]['_ok'], eb[m]['_ok']))
    out['songeval_c1'] = ci(boot_spearman_diff(ea['songeval_c1']['_pred'], eb['songeval_c1']['_pred'], bench['songeval']['musicality']))
    out['mc522'] = ci(boot_spearman_diff(ea['mc522']['_pred'], eb['mc522']['_pred'], bench['mc522']['human_pq']))
    return out


def clean(res):
    return {'stress_arena300': res['stress_arena300'],
            'external': {k: {kk: vv for kk, vv in d.items() if not kk.startswith('_')} for k, d in res['external'].items()}}


def arms(out_dir, bench, seeds, smoke):
    t0 = time.time()
    Fd = load_feats(out_dir)
    n_lim = 64 if smoke else None
    ovl, rel = load_me_labels(n_lim)
    assert len(ovl) == len(Fd['me_clean']), (len(ovl), len(Fd['me_clean']))
    Fme = {k: Fd[f'me_{k}'] for k in ME_KEYS}
    head_state0 = torch.load(out_dir / 'feats' / 'head_orig.pt')
    head_state0 = {k: v.cuda().float() for k, v in head_state0.items()}
    h0 = make_head(head_state0)
    with torch.no_grad():
        tq = f_of(h0, Fme['clean'])
    sigma_T = tq.std().item()
    log(f'teacher: sigma_T={sigma_T:.4f}, SRCC vs OVL={spearmanr(tq.cpu().numpy(), ovl)[0]:.4f}')

    states = {'Orig': [head_state0]}
    states_D, states_E, states_B = [], [], []
    for sd in seeds:
        log(f'training seed {sd}')
        d = train_head('D', head_state0, Fme, tq, sd)
        e = train_head('E', head_state0, Fme, tq, sd)
        states_D.append(d)
        states_E.append(e)
        states_B.append(avg_state(d, e))
    states['D_head'], states['E_head'], states['Base'] = states_D, states_E, states_B
    for mode in ('nolab', 'lab'):
        states[f'Orig_ME4{mode}'] = [fit_me4(head_state0, Fme, sigma_T, tq, ovl, rel, mode)]
        states[f'Base_ME4{mode}'] = [fit_me4(s, Fme, sigma_T, tq, ovl, rel, mode) for s in states_B]
    states['E_ME4nolab'] = [fit_me4(s, Fme, sigma_T, tq, ovl, rel, 'nolab') for s in states_E]

    results, seedavg = {}, {}
    for arm, sts in states.items():
        scs = [score_arrays(s, Fd) for s in sts]
        rs = [evaluate_scores(sc, bench, smoke) for sc in scs]
        results[arm] = {'per_seed': rs}
        seedavg[arm] = evaluate_scores(avg_scores(scs), bench, smoke) if not smoke else rs[0]
        for r in rs:
            for k, v in r['stress_arena300'].items():
                assert np.isfinite(v['mean_delta']), (arm, k)
        # also check ME clean teacher agreement (sanity)
        log(f'  {arm}: n={len(sts)} lp6k={np.mean([r["stress_arena300"]["lp6k"]["mean_delta"] for r in rs]):+.3f} '
            f'white={np.mean([r["stress_arena300"]["white_snr10"]["mean_delta"] for r in rs]):+.3f}')
    summary = {'experiment': 'cmirm_partd_264d', 'seeds': seeds, 'sigma_T': sigma_T, 'smoke': smoke,
               'head': 'score_projector col 1', 'arms': {}}
    for arm, d in results.items():
        summary['arms'][arm] = {'per_seed': [clean(r) for r in d['per_seed']], 'seedavg_scores': clean(seedavg[arm])}
    if smoke:
        (out_dir / 'summary.json').write_text(json.dumps(summary, indent=1))
        log(f'smoke arms OK [{time.time() - t0:.0f}s]')
        return summary

    comps = [('D_head', 'Orig'), ('E_head', 'Orig'), ('Base', 'Orig'), ('Base', 'D_head'), ('Base', 'E_head'),
             ('Orig_ME4nolab', 'Orig'), ('Orig_ME4lab', 'Orig'), ('Base_ME4nolab', 'Orig'), ('Base_ME4lab', 'Orig'),
             ('E_ME4nolab', 'Orig'),
             ('Base_ME4nolab', 'Base'), ('Base_ME4lab', 'Base'), ('E_ME4nolab', 'E_head'),
             ('Base_ME4nolab', 'D_head'), ('Base_ME4nolab', 'E_head')]
    boots = {}
    for a, b in comps:
        boots[f'{a} vs {b}'] = paired_boot(seedavg[a], seedavg[b], bench)
        log(f'  boot {a} vs {b}: arena_c1 {boots[f"{a} vs {b}"]["arena_c1"]}')
    summary['bootstrap'] = boots
    summary['elapsed_sec'] = round(time.time() - t0, 1)
    ref = json.loads((REPO / 'docs/experiments/results/cmirm_defense_215b_summary.json').read_text())['arms']
    summary['ref_215b'] = ref
    (out_dir / 'summary.json').write_text(json.dumps(summary, indent=1))
    write_report(out_dir, summary, results)
    return summary


def write_report(out_dir, S, results):
    arms_ = list(S['arms'].keys())
    ref = S['ref_215b']

    def sm(arm, path):
        vals = []
        for r in results[arm]['per_seed']:
            x = r
            for p in path:
                x = x[p]
            vals.append(x)
        return float(np.mean(vals)), float(np.std(vals)) if len(vals) > 1 else 0.0

    L = ['# 264D：A1* 簡化配方能否轉移到 CMI-RM（只動 head、骨幹凍結）', '',
         '腳本：`scripts/eval/cmirm_partd_264d.py`；資料：`/mnt/seagate/eval_264d_cmirm/summary.json`。',
         '**偏離規格**：215b 的分數是 `scores[:,1] = score_projector(eval_audio_embedding)[:,1]`，`quality_head` 在 forward_raw_text 沒被呼叫；',
         '因此這裡改動的 head 是 `score_projector`（LN→Linear768→ReLU→Linear768→2，取第 1 欄）。seed 臂為 3 seed 平均（括號內為 seed 標準差）。', '',
         '## 表一：Arena-300 劣化壓力（Δ 應為負；gain_m6 應近 0）', '',
         '| 組別 | white_snr10 Δ (升%) | gain_m6 Δ (\\|Δ\\|) | lp6k Δ | osynth_r18* Δ | pink_r18 Δ |', '|---|---:|---:|---:|---:|---:|']
    for arm in arms_:
        def g(c, f):
            return sm(arm, ['stress_arena300', c, f])[0]
        L.append(f'| `{arm}` | {g("white_snr10","mean_delta"):+.3f} ({g("white_snr10","frac_pos")*100:.0f}%) | '
                 f'{g("gain_m6","mean_delta"):+.3f} ({g("gain_m6","abs_mean"):.3f}) | {g("lp6k","mean_delta"):+.3f} | '
                 f'{g("osynth_r18","mean_delta"):+.3f} | {g("pink_r18","mean_delta"):+.3f} |')
    for r in ('CMI_SelfDistill', 'CMI_HybridME'):
        s = ref[r]['stress_arena300']
        L.append(f'| ref 215b `{r}`（全骨幹 LoRA） | {s["white_snr10"]["mean_delta"]:+.3f} ({s["white_snr10"]["frac_pos"]*100:.0f}%) | '
                 f'{s["gain_m6"]["mean_delta"]:+.3f} ({s["gain_m6"]["abs_mean"]:.3f}) | {s["lp6k"]["mean_delta"]:+.3f} | '
                 f'{s["osynth_r18"]["mean_delta"]:+.3f} | {s["pink_r18"]["mean_delta"]:+.3f} |')
    L += ['', '## 表二：外部基準（零樣本）', '',
          '| 組別 | Arena c1 / c3 | SongEval Mus c1 / c3 | MusicPrefs Mus / Fid | AIME | ODAQ ρ | MC-522 SRCC |', '|---|---:|---:|---:|---:|---:|---:|']
    for arm in arms_:
        def g(k, f):
            m, s = sm(arm, ['external', k, f])
            return f'{m:.4f}'
        L.append(f'| `{arm}` | {g("arena_c1","agreement")} / {g("arena_c3","agreement")} | '
                 f'{g("songeval_c1","srcc_musicality")} / {g("songeval_c3","srcc_musicality")} | '
                 f'{g("musicprefs_musicality","agreement")} / {g("musicprefs_fidelity","agreement")} | '
                 f'{g("aime","agreement")} | {g("odaq","within_trial_rho")} | {g("mc522","srcc_human_pq")} |')
    for r in ('CMI_SelfDistill', 'CMI_HybridME'):
        e = ref[r]['external_zeroshot']
        L.append(f'| ref 215b `{r}` | {e["arena_c1"]["agreement"]:.4f} / {e["arena_c3"]["agreement"]:.4f} | '
                 f'{e["songeval_c1"]["srcc_musicality"]:.4f} / {e["songeval_c3"]["srcc_musicality"]:.4f} | '
                 f'{e["musicprefs_musicality"]["agreement"]:.4f} / {e["musicprefs_fidelity"]["agreement"]:.4f} | '
                 f'{e["aime"]["agreement"]:.4f} | {e["odaq"]["within_trial_rho"]:.4f} | {e["mc522"]["srcc_human_pq"]:.4f} |')
    L += ['', '## 表三：配對 bootstrap（2000 次、seed 264；seed 臂用 3 seed 平均分數；Δ=左−右，[95% CI]）', '',
          '| 比較 | Arena c1 | Arena c3 | MusicPrefs Mus | AIME | SongEval Mus c1 (SRCC) | MC-522 (SRCC) |', '|---|---:|---:|---:|---:|---:|---:|']
    for name, b in S['bootstrap'].items():
        def c(m):
            x = b[m]
            star = '*' if (x[1] > 0 or x[2] < 0) else ''
            return f'{x[0]:+.4f} [{x[1]:+.4f}, {x[2]:+.4f}]{star}'
        L.append(f'| {name} | {c("arena_c1")} | {c("arena_c3")} | {c("musicprefs_musicality")} | {c("aime")} | {c("songeval_c1")} | {c("mc522")} |')
    L += ['', '`*` = CI 不跨零。', '']
    txt = '\n'.join(L) + '\n'
    (out_dir / 'report.md').write_text(txt, encoding='utf-8')
    (REPO / 'docs/experiments/results/a1star_ablation_simple_264d_cmirm_report.md').write_text(txt, encoding='utf-8')
    log('report written')


def repro_check(S):
    o = S['arms']['Orig']['per_seed'][0]
    e, s = o['external'], o['stress_arena300']
    chk = {
        'arena_c1': (e['arena_c1']['agreement'], 0.6601, 0.003),
        'arena_c3': (e['arena_c3']['agreement'], 0.6707, 0.003),
        'mc522': (e['mc522']['srcc_human_pq'], 0.3440, 0.005),
        'lp6k': (s['lp6k']['mean_delta'], -0.155, 0.01),
        'white': (s['white_snr10']['mean_delta'], -0.532, 0.02),
    }
    ok = True
    for k, (v, t, tol) in chk.items():
        good = abs(v - t) <= tol
        ok &= good
        print(f'[REPRO] {k}: {v:.4f} vs {t} (tol {tol}) -> {"OK" if good else "FAIL"}', flush=True)
    print(f'[REPRO] overall {"PASS" if ok else "FAIL"}', flush=True)
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', default='all', choices=['featurize', 'arms', 'all'])
    ap.add_argument('--smoke', action='store_true')
    ap.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2])
    a = ap.parse_args()
    out_dir = OUT_ROOT / ('smoke' if a.smoke else '')
    out_dir.mkdir(parents=True, exist_ok=True)
    bench = None
    if a.stage in ('featurize', 'all'):
        bench = featurize(out_dir, a.smoke)
    if a.stage in ('arms', 'all'):
        if bench is None:
            bench, ew = A.load_benchmarks_and_cache()
            del ew
            gc.collect()
        S = arms(out_dir, bench, a.seeds, a.smoke)
        if not a.smoke:
            repro_check(S)


if __name__ == '__main__':
    main()
