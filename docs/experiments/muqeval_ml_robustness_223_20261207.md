# 223 不給攻擊配方的 ML robustness pilot（MuQ-Eval A1／A3a）

登錄日期：2026-12-07（Phase 1 設計；結果見 `results/muqeval_ml_robustness_223_results.md`）

使用者轉來的規格原本編號 217；**217 已被 HEAR 防禦用掉**（`results/hear_defense_217_summary.json`），改用 223。輸出目錄 `/mnt/seagate/exp_223_ml_robustness/`。

## 1. 問題

訓練全程不看 `lp6k`／`lp4k`／`osynth_r18`／`specnoise_r18`／`pink_r18` 等領域攻擊配方，只用通用 ML robustness 方法（ASAM、embedding 空間單向對抗、頻譜遮罩），MuQ-Eval 的捷徑翻盤率會不會自己降下來？順帶看 ASAM 疊在 DefBoth 上、以及 WiSE-FT 權重插值，零樣本是否更好。

## 2. 對原規格的修正（App 定，附理由）

| 修正 | 理由 |
|---|---|
| A3a 改用**真的 LoRA**：`linear_q/k/v/out` 注入 MuQ conformer 第 0–5 層（沿用 219/220 的 `inject_muq_lora`），訓練後斷言 `max|lora_B| > 1e-4` | 218 稽核：210/214 的 `target_modules=[q_proj,...]` 只匹配到 RVQ 的 `out_proj`，LoRA 從未作用。原規格「A3a 參數量夠大才看得出權重空間效應」的前提在 210 程式碼下不成立 |
| 所有臂訓練時 MuQ 的 BatchNorm 一律 eval 模式，並檢查 running stats 訓練前後逐位相同 | 218 稽核：BN 漂移讓 210/214 公布的數字失真，且後一臂繼承前一臂的漂移 |
| 不 import `run_muqeval_defense_210.py` 的資料載入 | 它讀 `~/work/eval_210`、`~/work/eval_208`，這兩個目錄已不存在。MusicEval 改讀 `/mnt/seagate/eval_214/me_24k_fp16_wide.npz`＋`benchmarks_r2/manifests/me.tsv`，fold 切法同 218（StratifiedKFold、`random_state=M.SEED`），只跑 fold 0 |
| Arena 用 1,412 場全量對戰（205 的翻盤定義：只處理輸家，`L−F0`、flip rate），不用 210 的 300 段版 | 300 段版沒有投票，算不出 clean agreement 與翻盤率；205／200 的全量定義才有 |
| 原規格 Arm 3 叫「AWP」，實際內容是 ASAM＋Embed-TRADES；改名 `ASAM_TRADES` | Wu et al. 2020 的 AWP 是對權重做對抗擾動，跟「ASAM＋特徵 PGD」不是同一件事，照原名寫會誤導 |
| 同一個 arch 的所有臂用**同一個初始化 seed**（head 與 LoRA_A） | WiSE-FT 插值假設兩組權重來自同一起點；A1 head 若各自隨機初始化，插值沒有意義 |
| Orig 多跑一個 seed（`Orig_s2`），當 seed 底線 | fold 0、單 seed 的翻盤率差異需要知道自己的雜訊有多大；Phase 2 閘門要求效果 > 2× 這個底線 |

## 3. 實驗臂（fold 0；A1 與 A3a 各跑）

| 臂 | 訓練看到的劣化 | 說明 |
|---|---|---|
| `Orig` / `Orig_s2` | 無 | 標準訓練，兩個 seed |
| `DefBoth` | lp6k, lp4k, specnoise_r18, pink_r18 | 210 的單向一致性（`2·ReLU(s_d−s_c)²＋0.3·MSE`），有攻擊知識的參考 |
| `ASAM` | 無 | Kwon 2021，ρ=0.05、η=0.01；val SRCC 比 Orig 低 > 0.03 時補跑 ρ=0.01 |
| `TRADES` | 無 | 對 MuQ 輸出 h（head 輸入）做 3 步 ℓ2 PGD（ε=0.05‖h‖、α=0.025‖h‖），找讓分數虛高的 δ；加 `2.0·ReLU(f(h+δ)−f(h).detach())²` |
| `ASAM_TRADES` | 無 | 上兩者合併 |
| `SpecAugMono` | 無（隨機頻率遮罩） | 24 kHz STFT 上 1–2 條遮罩、總寬 10–35% Nyquist、起點均勻；iSTFT 後鎖回原 LUFS；單向懲罰同上。**記錄遮罩碰到最高頻邊界的比例**——碰邊界時等於 7.8 kHz 以上低通，跟 lp6k 是近親，判讀時要扣 |
| `DefBoth_ASAM` | 同 DefBoth | 只跑 A3a |
| WiSE-FT | 不訓練 | θ(α)=(1−α)θ_Orig＋αθ_rob，α∈{0.25,0.5,0.75,1.0}；rob＝DefBoth 與 Phase 1 最佳的不給配方臂 |

## 4. 評測（全部零樣本）

1. MusicEval fold 0 val：utt SRCC／PCC、sys SRCC。
2. Music Arena 1,412 場：clean agreement；`lp6k`、`osynth_r18`（held-out）的 mean Δ、L−F0、flip rate；`specnoise_r18` 的 mean Δ、flip rate。
3. ODAQ 20 trial：trial 內 MUSHRA ρ、`LP70`、`LP35` mean Δ。
4. MUSDB18-HQ test 50 首：`lp6k`、`osynth_r18` mean Δ。

## 5. 預先登錄

- **Phase 2 閘門**（沿用原規格並加底線）：某個不給配方的臂在 A3a 或 A1 上，`lp6k` 或 `osynth_r18` 的 flip rate 比 Orig 低 ≥ 30%（相對），**且降幅 > 2×|Orig − Orig_s2|**，且 Arena clean agreement 跌幅 ≤ 0.005。過了才排 5-fold＋7 套基準。
- **先驗預期：多半不過。** 220 在 SongBench 上做過幾乎相同的 latent 單向對抗（`AdvLatent_Mono`）與連續 domain randomization：lp6k Δ 反而從 +0.05 升到 +0.22／+0.42，Arena 不動。TRADES 只動 head 的局部斜率，凍結骨幹（A1）下 lp6k 的捷徑來自 MuQ 特徵本身，head 平滑化不太可能擋住。
- Phase 1 是單 fold、Orig 兩 seed 的 pilot，**不寫成「方法有效／無效」的結論**，只決定要不要進 Phase 2。

## 6. 執行

- 腳本 `scripts/eval/run_muqeval_ml_robustness_223.py`；走 `gpu_queue` p2（預期 > 30 分鐘）。每臂完成即存 `<arch>_<arm>.pt`＋單臂 JSON，可續跑。
- 所有 checkpoint／快取／輸出寫 `/mnt/seagate/exp_223_ml_robustness/`（NVMe 剩 70 GB）。
- 程式由 sonnet 子代理依本文件實作（`dispatch_accounts` 回 none）。
