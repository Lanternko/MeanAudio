# 224 MuQ-Eval：Head L2 Baseline、小尺度 ε Embed-TRADES＋WiSE-FT 掃描與全量 6 基準／20 項劣化完整稽核

登錄日期：2026-12-08（Phase 1.5 後續對照與完整評測；主機：`gpu5090-3`）

## 1. 研究問題（直接回應 2026-12-08 會議與實驗 223 發現）

1. **極簡 L2 Regularization Baseline（回應教授提議）**：在凍結 MuQ 骨幹的 `A1` 架構下，僅在乾淨 MusicEval fold 0 上把 `AdamW weight_decay` 提高到 `{0.1, 1.0, 5.0}`（相較 `Orig` 的 `0.01`），是否就能壓低翻盤率？還是必須靠 Embed-TRADES 針對「向上斜率」的單向對抗懲罰？
2. **縮小 Embed-TRADES 擾動尺度 ε＋WiSE-FT 權重插值**：實驗 223（$\varepsilon=0.05\|h\|_2$）在 `A1` 上雖將 Arena `lp6k` 翻盤率由 `45.6% → 11.5%`，但乾淨一致率掉 `0.028`（`WiSE-FT α=0.75` 可救回至 `0.6416`、`lp6k` 仍維持 `18.7%`）；在 `A3a` 上更因擾動過強使 `lp6k` 由 `6.1% → 14.6%`。本實驗掃描較小的 $\varepsilon \in \{0.01, 0.02\}$（$\alpha_{\text{step}}=0.5\varepsilon$，3 步 $\ell_2$ PGD）搭配 WiSE-FT，驗證是否能同時保住乾淨一致率並消除 `A3a` 的 `lp6k` 回退。
3. **全量 6 套公開人類基準＋20 項 OOD 劣化與 MIDI 稽核（補齊不縮水評測）**：將實驗 **223** 已訓練完成的 checkpoint 與本實驗 **224** 的新模型及 WiSE-FT 插值結果，全部放上完整 6 套零樣本公開人類基準（Music Arena、SongEval、MusicPrefs、AIME、ODAQ、MusicCaps-522）以及 218 的 20 項 OOD 訊號劣化、6 項良性變換、與 11 項 MIDI 符號編輯，同時報告**違法翻盤率（`frac_pos` / `flip`）**與**分數偏移幅度（`mean_delta` / `median_delta`）**。

## 2. 訓練臂（MusicEval fold 0 乾淨資料，無任何攻擊配方）

沿用與實驗 223 完全相同的切分（`StratifiedKFold(5, shuffle=True, random_state=M.SEED)` fold 0）、初始化起點（`INIT_SEED: A1=22300, A3a=22310`）、`DATA_SEED=20261223`、嚴格凍結 BatchNorm（訓練前後 running stats 逐位相同）、以及 `A3a` 真 LoRA（`linear_q/k/v/out` 0–5 層、`max|lora_B| > 1e-4` 斷言）：

| 臂名 | 架構 | `weight_decay` | Embed-TRADES $(\varepsilon_{\text{rel}}, \alpha_{\text{rel}})$ |
|---|---|---:|---|
| `A1_L2_wd0p1` | A1 | `0.1` | 無 |
| `A1_L2_wd1p0` | A1 | `1.0` | 無 |
| `A1_L2_wd5p0` | A1 | `5.0` | 無 |
| `A1_TRADES_e01` | A1 | `0.01` | `(0.01, 0.005)`，3 步，$\lambda=2.0$ |
| `A1_TRADES_e02` | A1 | `0.01` | `(0.02, 0.01)`，3 步，$\lambda=2.0$ |
| `A3a_TRADES_e01` | A3a | `0.01` | `(0.01, 0.005)`，3 步，$\lambda=2.0$ |
| `A3a_TRADES_e02` | A3a | `0.01` | `(0.02, 0.01)`，3 步，$\lambda=2.0$ |

## 3. 全量評測模型清單

- **A1（223 既有臂）**：`Orig`、`Orig_s2`、`DefBoth`、`ASAM`、`TRADES`（$\varepsilon=0.05$）、`ASAM_TRADES`、`SpecAugMono`
- **A1（224 新臂）**：`L2_wd0p1`、`L2_wd1p0`、`L2_wd5p0`、`TRADES_e01`、`TRADES_e02`
- **A1 WiSE-FT**（與 `223 A1_Orig` 插值）：`wise_TRADES_a0.5`、`wise_TRADES_a0.75`、`wise_TRADES_e01_a0.5`、`wise_TRADES_e01_a0.75`、`wise_TRADES_e02_a0.5`、`wise_TRADES_e02_a0.75`
- **A3a（223 既有臂）**：`Orig`、`Orig_s2`、`DefBoth`、`ASAM`、`TRADES`（$\varepsilon=0.05$）、`ASAM_TRADES`、`SpecAugMono`、`DefBoth_ASAM`
- **A3a（224 新臂）**：`TRADES_e01`、`TRADES_e02`
- **A3a WiSE-FT**（與 `223 A3a_Orig` 插值）：`wise_TRADES_a0.25`、`wise_TRADES_a0.5`、`wise_TRADES_a0.75`、`wise_TRADES_e01_a0.5`、`wise_TRADES_e02_a0.5`

## 4. 評測指標（100% 零樣本外部基準＋全量 OOD 套件）

1. **MusicEval fold 0 val**：`me_utt_srcc`、`me_sys_srcc`。
2. **6 套公開人類基準**（來自 `/home/kojiek/work/eval_216/cache/bench_meta_216.json` 與 `ext_*_24k_fp16.npz` `c1`）：
   - Music Arena（1,412 場）：`arena_clean_agr`，及 `lp6k`、`osynth_r18`、`specnoise_r18` 的 `flip`、`mean_delta`、`L_minus_F0`。
   - SongEval（2,399 段）：`songeval_mus_srcc`、`songeval_avg5_srcc`。
   - MusicPrefs（2,049 對）：`musicprefs_mus_agr`、`musicprefs_fid_agr`。
   - AIME（7,800 對）：`aime_agr`。
   - ODAQ（240 段）：`odaq_rho`、`odaq_lp70`、`odaq_lp35`。
   - MusicCaps-522（522 段）：`mc522_srcc`。
3. **20 項 OOD 訊號劣化＋6 項良性變換**（`/home/kojiek/work/eval_218/ood_signal_24k.npz`，300 段）：
   - 逐項輸出 `frac_pos`、`mean_delta`、`median_delta`；彙總 `harm20_mean_frac_pos`、`harm20_n_neg_mean`（20 項中有幾項平均扣分）與 `benign6_max_abs_delta`。
4. **MIDI 符號編輯套件**（`/home/kojiek/work/eval_218/ood_midi_24k.npz`，250 段）：
   - 逐項輸出 `frac_pos` 與 `mean_delta`。
5. **MUSDB18-HQ test 50 首**（`/home/kojiek/work/eval_223/cache/musdb_*.npy`）：`lp6k`、`osynth_r18` `mean_delta`。

## 5. 輸出路徑（`gpu5090-3`）

- 輸出目錄：`/home/kojiek/work/eval_224/`（`ckpt/`、`train_logs/`、`eval_arms/`、`summary_224.json`、`table_224.md`）
- 佇列：`gpu5090-3` `gq` level 2（`2-xxx_meanaudio_224-trades-l2-fulleval`）
