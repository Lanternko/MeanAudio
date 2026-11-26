#!/usr/bin/env python
"""204C: Build minimal viable AB blind listening test package for Exp 200 flipped losers.

Selects:
  - 40 flipped Arena loser clips for lp6k (where A1 agreed at F0 and flipped to loser at L)
  - 40 flipped Arena loser clips for osynth_r18
  - 4 attention-check anchor clips (Original vs. 2 kHz low-pass)

Each pair:
  - Exact center 10 seconds (the window MuQ A1 scores), 50 ms fade-in/out
  - Both A and B strictly LUFS-matched to -18.0 LUFS
  - Blind filenames (pair_XXX_A.wav / pair_XXX_B.wav), randomized A/B order
  - Generates self-contained index.html blind listening app + key_secret.json
"""
import csv
import glob
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
sys.path.insert(0, str(HERE))
import arena_consequence_200 as A200  # noqa: E402
from muq_lowpass_probe_20261028 import lp  # noqa: E402

OUT = Path.home() / 'eval_output_nvme/ab_blind_test_204c'
SEED = 20261125
N_PER_COND = 40
N_ANCHORS = 4
TARGET_LUFS = -18.0
WIN_S = 10.0


def load_200_cond(cond):
    d = {}
    for p in sorted(glob.glob(str(A200.OUT / 'per_clip' / f'{cond}_*.tsv'))):
        d.update(A200.tsv_read(Path(p)))
    return d


def center_10s_fade(x, sr):
    L = int(round(WIN_S * sr))
    n = len(x)
    if n > L:
        s = (n - L) // 2
        y = x[s:s + L].copy()
    else:
        y = x.copy()
    fade = min(int(0.05 * sr), len(y) // 4)
    if fade > 0:
        ramp = np.linspace(0.0, 1.0, fade, dtype=np.float64)
        y[:fade] *= ramp
        y[-fade:] *= ramp[::-1]
    return y


def norm_lufs(x, sr, target=TARGET_LUFS, cap=0.98):
    y = np.asarray(x, np.float64)
    cur = A200.lufs_of(y, sr)
    peak = float(np.max(np.abs(y))) if y.size else 0.0
    if not math.isfinite(cur) or peak == 0.0:
        return None, 99.0
    g = target - cur
    if peak * (10 ** (g / 20.0)) > cap:
        g = 20.0 * math.log10(cap / peak)
    out = np.clip(y * (10 ** (g / 20.0)), -1.0, 1.0)
    final_l = A200.lufs_of(out, sr)
    return out.astype(np.float32), abs(final_l - target)


def flipped_loser_ids(battles, f0, tr):
    """Return unique loser clip IDs from battles where A1 agreed at F0 and flipped at L."""
    losers = []
    seen = set()
    for b in battles:
        h = 1.0 if b['pref'] == 'A' else -1.0
        a, bb = b['a'], b['b']
        d0 = f0[a]['A1_MI'] - f0[bb]['A1_MI']
        if not (d0 != 0 and math.copysign(1.0, d0) == h):
            continue
        loser = bb if h > 0 else a
        dL = (tr[a]['A1_MI'] - f0[bb]['A1_MI']) if h < 0 else (f0[a]['A1_MI'] - tr[bb]['A1_MI'])
        if dL != 0 and math.copysign(1.0, dL) == -h and loser not in seen:
            seen.add(loser)
            losers.append((loser, tr[loser]['A1_MI'] - f0[loser]['A1_MI'],
                           abs(tr[loser]['lufs_out'] - tr[loser]['lufs_f0'])))
    return losers


def stratified_pick(cands, man, n_want, rng):
    """Stratify across systems, preferring loudness-clean clips."""
    by_sys = {}
    for cid, da1, lerr in cands:
        sy = man[cid]['system']
        by_sys.setdefault(sy, []).append((cid, da1, lerr))
    for sy in by_sys:
        rng.shuffle(by_sys[sy])
        # Sort stably so lufs_err <= 0.5 come first
        by_sys[sy].sort(key=lambda t: 0 if t[2] <= 0.5 else 1)
    picked = []
    systems = sorted(by_sys)
    while len(picked) < n_want:
        added = False
        for sy in systems:
            if by_sys[sy] and len(picked) < n_want:
                picked.append(by_sys[sy].pop(0))
                added = True
        if not added:
            break
    return picked


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="zh-Hant">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Music Quality Blind AB Listening Test (204C)</title>
<style>
  :root { --bg: #0f172a; --card: #1e293b; --text: #f1f5f9; --muted: #94a3b8; --accent: #38bdf8; --ok: #22c55e; }
  body { font-family: system-ui, -apple-system, sans-serif; background: var(--bg); color: var(--text); margin: 0; padding: 24px; display: flex; justify-content: center; }
  .wrap { max-width: 720px; width: 100%; }
  .card { background: var(--card); border-radius: 14px; padding: 24px; box-shadow: 0 10px 30px rgba(0,0,0,.35); margin-bottom: 16px; }
  h1 { margin: 0 0 8px; font-size: 1.4rem; }
  p { color: var(--muted); line-height: 1.5; }
  .row { display: flex; gap: 14px; margin: 18px 0; flex-wrap: wrap; }
  .player { flex: 1; min-width: 240px; background: #0f172a; padding: 14px; border-radius: 10px; border: 1px solid #334155; }
  .player.played { border-color: var(--ok); }
  .player h3 { margin: 0 0 8px; font-size: 1rem; display: flex; justify-content: space-between; }
  audio { width: 100%; }
  button { cursor: pointer; border: none; border-radius: 8px; padding: 12px 18px; font-size: 0.98rem; font-weight: 600; transition: .15s; }
  .btn-choice { flex: 1; background: #334155; color: var(--text); }
  .btn-choice:hover:not(:disabled) { background: var(--accent); color: #0f172a; }
  .btn-choice:disabled { opacity: .4; cursor: not-allowed; }
  .btn-primary { background: var(--accent); color: #0f172a; }
  .btn-primary:hover { filter: brightness(1.1); }
  .badge { font-size: 0.78rem; padding: 2px 8px; border-radius: 99px; background: #334155; color: var(--muted); }
  .badge.ok { background: #14532d; color: #86efac; }
  .prog { height: 8px; background: #334155; border-radius: 99px; overflow: hidden; margin: 12px 0; }
  .prog > div { height: 100%; background: var(--accent); transition: width .2s; }
  input, select { background: #0f172a; color: var(--text); border: 1px solid #475569; border-radius: 8px; padding: 10px 12px; font-size: 0.95rem; }
  .hidden { display: none; }
</style>
</head>
<body>
<div class="wrap">
  <div id="setup" class="card">
    <h1>音樂音質盲測 (AB Listening Test)</h1>
    <p>請佩戴耳機，在安靜環境下聆聽每題的 <b>片段 A</b> 與 <b>片段 B</b>（各 10 秒，已響度對齊），選出「整體音質與音樂聽感較好」的一段。</p>
    <p>快速版（28 題，約 10 分鐘）或完整版（84 題，約 25 分鐘）皆可；每題需先聽過 A 與 B 才能作答。</p>
    <div class="row">
      <input id="raterId" placeholder="聽者代號（例如 R01）" value="">
      <select id="mode">
        <option value="quick">快速版（28 題：12+12+4 檢核）</option>
        <option value="full">完整版（全部 84 題）</option>
      </select>
      <button class="btn-primary" onclick="startTest()">開始測驗</button>
    </div>
  </div>

  <div id="trialCard" class="card hidden">
    <div style="display:flex; justify-content:space-between; align-items:center;">
      <strong id="counter">題目 1 / 28</strong>
      <span class="badge" id="pairLabel"></span>
    </div>
    <div class="prog"><div id="progBar" style="width:0%"></div></div>
    <p>請問哪一段的<b>整體音質與音樂聽感較好</b>？</p>
    <div class="row">
      <div id="boxA" class="player">
        <h3>片段 A <span id="stA" class="badge">尚未播放</span></h3>
        <audio id="audA" controls></audio>
      </div>
      <div id="boxB" class="player">
        <h3>片段 B <span id="stB" class="badge">尚未播放</span></h3>
        <audio id="audB" controls></audio>
      </div>
    </div>
    <div class="row">
      <button id="btnA" class="btn-choice" disabled onclick="vote('A')">A 比較好</button>
      <button id="btnT" class="btn-choice" disabled onclick="vote('TIE')">差不多（平手）</button>
      <button id="btnB" class="btn-choice" disabled onclick="vote('B')">B 比較好</button>
    </div>
  </div>

  <div id="doneCard" class="card hidden">
    <h1>測驗完成！感謝參與</h1>
    <p>請點擊下方按鈕下載結果 JSON 檔案，並交給研究人員進行解盲分析。</p>
    <button class="btn-primary" onclick="downloadResults()">下載測驗結果 (.json)</button>
  </div>
</div>

<script>
const PAIRS = __PAIRS_JSON__;
let queue = [], idx = 0, rater = '', playedA = false, playedB = false, tStart = 0;
const responses = [];

function shuffle(arr) {
  const a = arr.slice();
  for (let i = a.length - 1; i > 0; i--) {
    const j = Math.floor(Math.random() * (i + 1));
    [a[i], a[j]] = [a[j], a[i]];
  }
  return a;
}

function startTest() {
  rater = document.getElementById('raterId').value.trim() || ('anon_' + Date.now());
  const mode = document.getElementById('mode').value;
  if (mode === 'quick') {
    const g1 = shuffle(PAIRS.filter(p => p.bucket === 'G1')).slice(0, 12);
    const g2 = shuffle(PAIRS.filter(p => p.bucket === 'G2')).slice(0, 12);
    const anc = shuffle(PAIRS.filter(p => p.bucket === 'G0'));
    queue = shuffle([...g1, ...g2, ...anc]);
  } else {
    queue = shuffle(PAIRS);
  }
  document.getElementById('setup').classList.add('hidden');
  document.getElementById('trialCard').classList.remove('hidden');
  loadTrial();
}

function updateBtns() {
  const ok = playedA && playedB;
  document.getElementById('btnA').disabled = !ok;
  document.getElementById('btnT').disabled = !ok;
  document.getElementById('btnB').disabled = !ok;
}

function loadTrial() {
  const p = queue[idx];
  playedA = false; playedB = false; tStart = Date.now();
  document.getElementById('counter').textContent = `題目 ${idx + 1} / ${queue.length}`;
  document.getElementById('pairLabel').textContent = p.pair_id;
  document.getElementById('progBar').style.width = `${(idx / queue.length) * 100}%`;
  ['A', 'B'].forEach(side => {
    document.getElementById('box' + side).classList.remove('played');
    const st = document.getElementById('st' + side);
    st.textContent = '尚未播放'; st.classList.remove('ok');
  });
  const audA = document.getElementById('audA');
  const audB = document.getElementById('audB');
  audA.src = 'audio/' + p.file_a;
  audB.src = 'audio/' + p.file_b;
  audA.onplay = () => { audB.pause(); playedA = true; document.getElementById('boxA').classList.add('played'); const s=document.getElementById('stA'); s.textContent='已播放'; s.classList.add('ok'); updateBtns(); };
  audB.onplay = () => { audA.pause(); playedB = true; document.getElementById('boxB').classList.add('played'); const s=document.getElementById('stB'); s.textContent='已播放'; s.classList.add('ok'); updateBtns(); };
  updateBtns();
}

function vote(choice) {
  document.getElementById('audA').pause();
  document.getElementById('audB').pause();
  responses.push({
    pair_id: queue[idx].pair_id,
    choice,
    rt_ms: Date.now() - tStart,
    ts: new Date().toISOString()
  });
  idx++;
  if (idx >= queue.length) {
    document.getElementById('trialCard').classList.add('hidden');
    document.getElementById('doneCard').classList.remove('hidden');
  } else {
    loadTrial();
  }
}

function downloadResults() {
  const payload = { rater_id: rater, created: new Date().toISOString(), n_trials: responses.length, responses };
  const blob = new Blob([JSON.stringify(payload, null, 2)], { type: 'application/json' });
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = `ab_204c_${rater}_${Date.now()}.json`;
  a.click();
}
</script>
</body>
</html>
"""


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    audio_dir = OUT / 'audio'
    audio_dir.mkdir(exist_ok=True)

    f0 = load_200_cond('F0')
    lp6k = load_200_cond('lp6k')
    os18 = load_200_cond('osynth_r18')
    idx_map = A200.read_index()
    man = A200.read_manifest()
    battles = [b for b in A200.read_battles(f0) if b['pref'] in ('A', 'B')]

    rng = random.Random(SEED)
    cands_lp = flipped_loser_ids(battles, f0, lp6k)
    cands_os = flipped_loser_ids(battles, f0, os18)
    print(f'Flipped loser pool: lp6k={len(cands_lp)}, osynth_r18={len(cands_os)}')

    pick_lp = stratified_pick(cands_lp, man, N_PER_COND + 10, rng)
    pick_os = stratified_pick(cands_os, man, N_PER_COND + 10, rng)
    used = {c[0] for c in pick_lp[:N_PER_COND]} | {c[0] for c in pick_os[:N_PER_COND]}
    anchor_pool = [i for i in sorted(f0) if i not in used and idx_map[i]['sr'] >= 44100]
    rng.shuffle(anchor_pool)

    tasks = []
    for cond, pool, bucket, n_want in [
        ('lp6k', pick_lp, 'G1', N_PER_COND),
        ('osynth_r18', pick_os, 'G2', N_PER_COND),
    ]:
        built = 0
        for cid, da1, _ in pool:
            if built >= n_want:
                break
            x, sr = A200.load_center30(idx_map[cid]['path'])
            l0 = A200.lufs_of(x, sr)
            y = A200.build(cond, x, sr, cid, l0)
            x10 = center_10s_fade(x, sr)
            y10 = center_10s_fade(y, sr)
            xn, ex = norm_lufs(x10, sr)
            yn, ey = norm_lufs(y10, sr)
            if xn is None or yn is None or ex > 0.5 or ey > 0.5:
                continue
            tasks.append((cond, bucket, cid, sr, xn, yn, f0[cid]['A1_MI'],
                          (lp6k if cond == 'lp6k' else os18)[cid]['A1_MI'], man[cid]['system']))
            built += 1

    # Anchors: original vs 2 kHz low-pass
    anc_built = 0
    for cid in anchor_pool:
        if anc_built >= N_ANCHORS:
            break
        x, sr = A200.load_center30(idx_map[cid]['path'])
        l0 = A200.lufs_of(x, sr)
        y = A200.relock(lp(np.asarray(x, np.float64), sr, 2000.0), l0, sr)
        x10 = center_10s_fade(x, sr)
        y10 = center_10s_fade(y, sr)
        xn, ex = norm_lufs(x10, sr)
        yn, ey = norm_lufs(y10, sr)
        if xn is None or yn is None or ex > 0.5 or ey > 0.5:
            continue
        tasks.append(('anchor_lp2k', 'G0', cid, sr, xn, yn, f0[cid]['A1_MI'], None, man[cid]['system']))
        anc_built += 1

    rng.shuffle(tasks)
    public_pairs = []
    secret_key = {}
    for k, (cond, bucket, cid, sr, xn, yn, a1_orig, a1_proc, sys_name) in enumerate(tasks, 1):
        pid = f'P{k:03d}'
        orig_side = rng.choice(['A', 'B'])
        fa = f'{pid}_A.wav'
        fb = f'{pid}_B.wav'
        wav_a, wav_b = (xn, yn) if orig_side == 'A' else (yn, xn)
        sf.write(audio_dir / fa, wav_a, sr, subtype='PCM_16')
        sf.write(audio_dir / fb, wav_b, sr, subtype='PCM_16')
        public_pairs.append({'pair_id': pid, 'bucket': bucket, 'file_a': fa, 'file_b': fb})
        secret_key[pid] = {
            'cond': cond, 'clip_id': cid, 'system': sys_name, 'sr': sr,
            'orig_side': orig_side, 'proc_side': 'B' if orig_side == 'A' else 'A',
            'A1_orig': a1_orig, 'A1_proc': a1_proc,
            'A1_delta': (a1_proc - a1_orig) if a1_proc is not None else None,
        }

    (OUT / 'key_secret.json').write_text(json.dumps({
        'created': time.strftime('%FT%T%z'), 'seed': SEED, 'target_lufs': TARGET_LUFS,
        'n_total': len(tasks), 'pairs': secret_key,
    }, indent=1, ensure_ascii=False))
    html = HTML_TEMPLATE.replace('__PAIRS_JSON__', json.dumps(public_pairs))
    (OUT / 'index.html').write_text(html)
    print(f'Built {len(tasks)} blind AB pairs -> {OUT}')
    counts = {}
    for v in secret_key.values():
        counts[v['cond']] = counts.get(v['cond'], 0) + 1
    print('Counts:', counts)


if __name__ == '__main__':
    main()
