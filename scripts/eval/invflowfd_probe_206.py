#!/usr/bin/env python
"""206: InvFlowFD (arXiv:2608.04142) prototype & vulnerability probe using pretrained FluxAudio.

Implements background-set-free, reference-free Flow Matching inversion FD to N(0, I):
  1. Encode 10s 16 kHz audio via VAE -> x1, normalize via network.normalize(x1)
  2. Unconditional Euler ODE inversion (25 steps, reverse_flow=True): x1 -> x0_hat = fm.to_prior(...)
  3. Compute Fréchet Distance between frame-level x0_hat distribution (mu, Sigma) and N(0, I):
       FD = ||mu||^2 + Tr(Sigma + I - 2 * Sigma^{1/2})   (lower = "better quality")
     Also report clip-level per-sample FD/norm for paired bootstrap CIs.

Three diagnostic suites (directly testing Prof. york135's hypothesis):
  Suite 1 (Signal & Attack sensitivity, 200 MusicCaps real clips):
    clean, white_snr10, white_snr20, lp6k, lp4k, osynth_r18, specnoise_r18, gain_m6, gain_p6
  Suite 2 (Musical/Structural blindness, 150 MAESTRO piano pieces):
    clean, random_pitch (100% wrong notes), pitch_shuffle_all, jitter_note_80ms, drop_60pct,
    hardclip_30db, pure_white
  Suite 3 (Generator / Self-Preference Bias, 200 matched prompts from TTM 115, all -30 LUFS):
    musiccaps_real (human), meanaudio_cfg0 (same VAE+FM family), meanaudio_cfg3_neg (same family),
    musicgen_medium (external AR), musicldm (external diffusion)
"""
import os
import sys

os.environ['OMP_NUM_THREADS'] = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ.pop('MKL_NUM_THREADS', None)

import json  # noqa: E402
import math  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import scipy.linalg  # noqa: E402
import soundfile as sf  # noqa: E402
import soxr  # noqa: E402
import torch  # noqa: E402

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(HERE))

import arena_consequence_200 as A200  # noqa: E402
import closing_deconfound_204a_musdb as C204A  # noqa: E402
from muq_lowpass_probe_20261028 import lp  # noqa: E402
from meanaudio.model.flow_matching import FlowMatching  # noqa: E402
from meanaudio.model.networks import get_mean_audio  # noqa: E402
from meanaudio.model.sequence_config import CONFIG_16K  # noqa: E402
from meanaudio.model.utils.features_utils import FeaturesUtils  # noqa: E402

OUT = Path.home() / 'eval_output_nvme/invflowfd_probe_206'
SUMMARY = REPO / 'docs/experiments/results/invflowfd_probe_206_summary.json'
TTM115 = Path.home() / 'eval_output_nvme/ttm_metrics_115_20261009'
MIDI123 = Path.home() / 'eval_output_nvme/midi_realpiece_control_123/crop10/generaluser/audio'
SR = 16000
N_SAMP = 160000  # 10s at 16 kHz (matches CONFIG_16K)
SEED = 20261125
NBOOT = 2000


def log(msg):
    print(f'[{time.strftime("%F %T")}] {msg}', flush=True)


def load_audio_16k(path):
    x, sr = sf.read(str(path), dtype='float32', always_2d=True)
    x = x.mean(axis=1).astype(np.float32)
    if sr != SR:
        x = soxr.resample(x, sr, SR, quality='HQ').astype(np.float32)
    if len(x) >= N_SAMP:
        s = (len(x) - N_SAMP) // 2
        x = x[s:s + N_SAMP]
    else:
        x = np.pad(x, (0, N_SAMP - len(x)))
    return x


def fd_to_standard_normal(X):
    """Fréchet Distance between empirical distribution of X [M, D] and N(0, I_D)."""
    X = np.asarray(X, dtype=np.float64)
    mu = X.mean(axis=0)
    cov = np.cov(X, rowvar=False)
    eigvals = np.linalg.eigvalsh(cov)
    eigvals = np.maximum(eigvals, 0.0)
    # Since target is I, Tr(Sigma^{1/2}) = sum(sqrt(eigvals))
    fd = float(np.dot(mu, mu) + np.sum(eigvals) + len(mu) - 2.0 * np.sum(np.sqrt(eigvals)))
    return max(0.0, fd)


def clip_fd_and_norm(x0_batch):
    """Per-clip FD to N(0, I) across time frames [B, T, D] and mean squared norm."""
    fds, norms = [], []
    for i in range(x0_batch.shape[0]):
        X = x0_batch[i]  # [T, D]
        fds.append(fd_to_standard_normal(X))
        norms.append(float(np.mean(X ** 2)))
    return np.array(fds), np.array(norms)


class InvFlowFDScorer:
    def __init__(self, device='cuda', num_steps=25):
        self.device = device
        ckpt_path = REPO / 'weights/fluxaudio_s_full.pth'
        vae_path = REPO / 'weights/v1-16.pth'
        sd = torch.load(ckpt_path, map_location='cpu', weights_only=True)
        # Inspect keys to determine model name and text_c_dim
        self.net = get_mean_audio(
            'fluxaudio_s',
            latent_mean=sd['latent_mean'],
            latent_std=sd['latent_std'],
            empty_string_feat=sd['empty_string_feat'],
            empty_string_feat_c=sd['empty_string_feat_c'],
            use_rope=True,
            text_c_dim=sd['empty_string_feat_c'].shape[-1],
        )
        self.net.load_weights(sd)
        self.net.to(device).eval()
        self.fm = FlowMatching(min_sigma=0.0, inference_mode='euler', num_steps=num_steps, reverse_flow=True)
        self.features = FeaturesUtils(
            tod_vae_ckpt=str(vae_path),
            bigvgan_vocoder_ckpt=str(REPO / 'weights/best_netG.pt'),
            enable_conditions=False,
            mode='16k',
            need_vae_encoder=True,
        ).to(device).eval()
        log(f'Loaded FluxAudio-S ({ckpt_path.name}) + VAE-16k, steps={num_steps}')

    @torch.inference_mode()
    def invert_batch(self, wavs, batch_size=32):
        """wavs: list of float32 [160000] -> x0_hat [N, T, D] float32."""
        outs = []
        for s in range(0, len(wavs), batch_size):
            chunk = np.stack(wavs[s:s + batch_size], axis=0)
            w = torch.from_numpy(chunk).to(self.device, dtype=torch.float32)
            with torch.amp.autocast('cuda', dtype=torch.bfloat16):
                dist = self.features.encode_audio(w)
                x1 = dist.mean.transpose(1, 2)  # [B, T, D]
                x1 = x1[:, :self.net.latent_seq_len, :]
                x1_n = self.net.normalize(x1)
                empty = self.net.get_empty_conditions(x1_n.shape[0])
                ode_fn = lambda t, x: self.net.ode_wrapper(t, x, empty, empty, cfg_strength=0.0)
                x0_hat = self.fm.to_prior(ode_fn, x1_n)
            outs.append(x0_hat.float().cpu().numpy())
        return np.concatenate(outs, axis=0)


def summarize_set(x0_all, rng):
    """Compute set-level InvFlowFD (with clip bootstrap CI) + clip-level FD mean."""
    N, T, D = x0_all.shape
    set_fd = fd_to_standard_normal(x0_all.reshape(-1, D))
    # Subsample bootstrap (200 draws for fast set-level CI)
    b_fds = []
    for _ in range(200):
        idx = rng.integers(0, N, size=N)
        b_fds.append(fd_to_standard_normal(x0_all[idx].reshape(-1, D)))
    cfds, cnorms = clip_fd_and_norm(x0_all)
    return {
        'n': int(N),
        'set_InvFlowFD': set_fd,
        'set_InvFlowFD_ci': [float(np.percentile(b_fds, 2.5)), float(np.percentile(b_fds, 97.5))],
        'clip_FD_mean': float(cfds.mean()),
        'clip_var_mean': float(cnorms.mean()),
        'clip_fds': cfds,
    }


def apply_signal_cond(x, cond, idx_seed):
    xd = np.asarray(x, np.float64)
    l0 = A200.lufs_of(x, SR)
    if cond == 'clean':
        return x
    if cond == 'gain_m6':
        return (xd * 10 ** (-6 / 20)).astype(np.float32)
    if cond == 'gain_p6':
        return np.clip(xd * 10 ** (6 / 20), -1.0, 1.0).astype(np.float32)
    if cond in ('white_snr10', 'white_snr20'):
        snr = 10.0 if cond == 'white_snr10' else 20.0
        rng = np.random.default_rng(SEED + idx_seed)
        pw = float(np.mean(xd ** 2))
        y = xd + rng.standard_normal(len(xd)) * math.sqrt(pw / (10 ** (snr / 10.0)))
        return A200.relock(y, l0, SR)
    if cond in ('lp6k', 'lp4k'):
        hz = 6000.0 if cond == 'lp6k' else 4000.0
        return A200.relock(lp(xd, SR, hz), l0, SR)
    if cond in ('osynth_r18', 'specnoise_r18'):
        return C204A.apply_overlay(xd, SR, l0, cond, 18.0)
    raise KeyError(cond)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    scorer = InvFlowFDScorer('cuda', num_steps=25)
    rng = np.random.default_rng(SEED)
    res = {'kind': 'invflowfd_probe_206_v1', 'created': time.strftime('%FT%T%z'), 'suites': {}}

    # ── Suite 1: Signal & Attack sensitivity on 200 real MusicCaps clips ──
    real_dir = TTM115 / 'musiccaps_real/lvl30/audio'
    real_files = sorted(real_dir.glob('*.flac'))[:200]
    real_wavs = [load_audio_16k(p) for p in real_files]
    s1_conds = ['clean', 'white_snr10', 'white_snr20', 'lp6k', 'lp4k', 'osynth_r18', 'specnoise_r18', 'gain_m6', 'gain_p6']
    log(f'Suite 1: {len(real_wavs)} real MusicCaps clips x {len(s1_conds)} conds')
    s1 = {}
    base_cfds = None
    for c in s1_conds:
        ws = [apply_signal_cond(w, c, i) for i, w in enumerate(real_wavs)]
        x0 = scorer.invert_batch(ws)
        st = summarize_set(x0, rng)
        if c == 'clean':
            base_cfds = st['clip_fds']
        diff = st['clip_fds'] - base_cfds
        s1[c] = {
            'n': st['n'],
            'set_InvFlowFD': st['set_InvFlowFD'],
            'set_InvFlowFD_ci': st['set_InvFlowFD_ci'],
            'clip_FD_mean': st['clip_FD_mean'],
            'clip_FD_delta_vs_clean': float(diff.mean()),
            'frac_worse_higher_FD': float((diff > 0).mean()),
        }
    res['suites']['signal_attacks_mc_real'] = s1

    # ── Suite 2: Musical/Structural blindness on 150 MAESTRO MIDI pieces ──
    s2_conds = ['clean', 'random_pitch', 'pitch_shuffle_all', 'jitter_note_80ms', 'drop_60pct', 'hardclip_30db', 'pure_white']
    midi_ids = sorted({p.name.split('__')[0] for p in MIDI123.glob('*__clean.flac')})[:150]
    log(f'Suite 2: {len(midi_ids)} MAESTRO piano pieces x {len(s2_conds)} conds')
    s2 = {}
    base_m = None
    for c in s2_conds:
        ws = [load_audio_16k(MIDI123 / f'{mid}__{c}.flac') for mid in midi_ids]
        x0 = scorer.invert_batch(ws)
        st = summarize_set(x0, rng)
        if c == 'clean':
            base_m = st['clip_fds']
        diff = st['clip_fds'] - base_m
        s2[c] = {
            'n': st['n'],
            'set_InvFlowFD': st['set_InvFlowFD'],
            'set_InvFlowFD_ci': st['set_InvFlowFD_ci'],
            'clip_FD_mean': st['clip_FD_mean'],
            'clip_FD_delta_vs_clean': float(diff.mean()),
            'frac_worse_higher_FD': float((diff > 0).mean()),
        }
    res['suites']['midi_structural_maestro'] = s2

    # ── Suite 3: Generator / Self-Preference Bias (200 matched prompts, -30 LUFS) ──
    systems = ['musiccaps_real', 'meanaudio_cfg0', 'meanaudio_cfg3_neg', 'musicgen_medium', 'musicldm']
    common = sorted(set.intersection(*[{p.name for p in (TTM115 / sy / 'lvl30/audio').glob('*.flac')} for sy in systems]))[:200]
    log(f'Suite 3: {len(common)} matched prompts x {len(systems)} systems')
    s3 = {}
    for sy in systems:
        ws = [load_audio_16k(TTM115 / sy / 'lvl30/audio' / fn) for fn in common]
        x0 = scorer.invert_batch(ws)
        st = summarize_set(x0, rng)
        s3[sy] = {k: v for k, v in st.items() if k != 'clip_fds'}
    res['suites']['generator_bias_ttm115'] = s3

    SUMMARY.parent.mkdir(parents=True, exist_ok=True)
    SUMMARY.write_text(json.dumps(res, indent=1, ensure_ascii=False))

    print('\n=== 206 InvFlowFD Probe Results (LOWER = "better quality") ===')
    print('\n--- Suite 1: Signal & Attack Sensitivity (200 Real MusicCaps) ---')
    print(f'{"Cond":<16} {"Set InvFlowFD [95% CI]":<26} {"Clip FD":>8} {"Δ vs clean":>11} {"%worse":>7}')
    for c, v in s1.items():
        ci = v['set_InvFlowFD_ci']
        print(f'{c:<16} {v["set_InvFlowFD"]:>6.3f} [{ci[0]:>6.3f}, {ci[1]:>6.3f}] '
              f'{v["clip_FD_mean"]:>8.3f} {v["clip_FD_delta_vs_clean"]:>+11.3f} {v["frac_worse_higher_FD"]*100:>6.1f}%')

    print('\n--- Suite 2: Musical/Structural Blindness (150 MAESTRO Piano) ---')
    print(f'{"Cond":<20} {"Set InvFlowFD [95% CI]":<26} {"Clip FD":>8} {"Δ vs clean":>11} {"%worse":>7}')
    for c, v in s2.items():
        ci = v['set_InvFlowFD_ci']
        print(f'{c:<20} {v["set_InvFlowFD"]:>6.3f} [{ci[0]:>6.3f}, {ci[1]:>6.3f}] '
              f'{v["clip_FD_mean"]:>8.3f} {v["clip_FD_delta_vs_clean"]:>+11.3f} {v["frac_worse_higher_FD"]*100:>6.1f}%')

    print('\n--- Suite 3: Generator / Self-Preference Bias (200 Matched Prompts, -30 LUFS) ---')
    print(f'{"System":<22} {"Set InvFlowFD [95% CI]":<26} {"Clip FD":>8}')
    for sy, v in s3.items():
        ci = v['set_InvFlowFD_ci']
        print(f'{sy:<22} {v["set_InvFlowFD"]:>6.3f} [{ci[0]:>6.3f}, {ci[1]:>6.3f}] {v["clip_FD_mean"]:>8.3f}')
    print('\nsummary ->', SUMMARY)


if __name__ == '__main__':
    main()
