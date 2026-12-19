# 264 A1* 拆解消融＋簡單方法結果（2026-12-17）

設計：`docs/experiments/a1star_ablation_simple_264_20261217.md`。腳本與輸出在 `gpu5090-3:/home/kojiek/work/eval_236/exp264_*`（`exp264_out/report.txt`；Part A 對照的 bootstrap 用 `exp264_report_extra.py`）。dev／fresh 各 5 fold × 3 seed；以下為 fresh block（dev 同向）。

## 拆解（fresh 平均）

| arm | 做了什麼 | ME | Arena | lp6k 翻盤 | osynth 翻盤 | human PQ | SingMOS |
|---|---|---:|---:|---:|---:|---:|---:|
| Orig | 原始 head | 0.824 | 0.613 | 0.448 | 0.076 | 0.221 | 0.365 |
| D_only | 只 DefBoth | 0.825 | 0.625 | 0.299 | 0.003 | 0.236 | 0.377 |
| E_only | 只 Embed-TRADES | 0.829 | 0.633 | 0.161 | 0.011 | 0.213 | 0.200 |
| Base | D、E 權重平均 | 0.833 | 0.645 | 0.171 | 0.007 | 0.462 | 0.410 |
| E_ME4 | E＋閉式 rank-1（4 種 ME 劣化） | 0.833 | 0.632 | **0.055** | 0.011 | 0.182 | 0.222 |
| **Base_ME4** | 平均＋閉式 rank-1（4 種 ME 劣化） | 0.837 | 0.651 | 0.103 | 0.009 | 0.445 | 0.429 |
| Base_Single (A1*) | 平均＋完整閉式 | 0.837 | 0.653 | 0.071 | 0.006 | 0.476 | 0.438 |
| B_NoNatural／NoGap／NoExtraAug／NoGainInv | A1* 各拿掉一項 | ±0.001 | 0.650–0.654 | 0.056–0.075 | | | |
| B_CleanOnly | 閉式只擬合人類分數、無劣化項 | 0.838 | 0.656 | 0.111 | 0.011 | 0.536 | 0.431 |
| C1_E_LoRA | E＋梯度 rank-1 LoRA | 0.823 | 0.633 | 0.124 | 0.007 | **0.055** | 0.179 |
| C2_Base_LoRA | Base＋梯度 rank-1 LoRA | 0.836 | 0.652 | 0.149 | 0.003 | 0.380 | 0.439 |
| C3／C4 | Orig＋LoRA（±ET） | 0.80–0.82 | 0.61–0.62 | 0.33–0.37 | | | |
| C5_DE_joint | 一個 head 同時訓 D＋E | 0.827 | 0.631 | 0.116 | 0.001 | 0.206 | 0.207 |

配對 bootstrap（battle 層，fresh）：
- Base_ME4 − E_only：Arena +0.019 [+0.003, +0.035]、lp6k −0.058 [−0.073, −0.044]（相對 −36%）、osynth −0.002 跨零 → **預登錄「簡單方法成功」四條全過**。
- Base_ME4 − A1*：Arena −0.001 [−0.006, +0.004]（平手）、lp6k +0.032 [+0.026, +0.038]。
- Base − E_only：Arena +0.012 [−0.004, +0.028]；E_ME4 − E_only：Arena −0.000，lp6k −0.106。
- C1 − E_only：Arena +0.000、lp6k −0.037；C2 − E_only：Arena +0.020、lp6k −0.012 跨零 → Part C 五個梯度方法都沒過門檻。

## 判讀
1. **Arena 與人類對齊讀數（human PQ、SingMOS、SongEval）來自「D、E 權重平均」**：E_only 加上閉式只降 lp6k，Arena 不動；只有在平均過的 head 上 Arena 才升。
2. **lp6k 翻盤靠閉式 rank-1 的劣化項**：只用 4 種 ME 劣化就拿到 A1* 大部分效果；natural bank、多出的 4 種增強、Gap、gain 不變性每項只差 ±0.002 Arena／±0.015 翻盤。
3. **梯度 LoRA 換不掉閉式**：同樣 rank-1、同樣目標，梯度版在 E 上把 human PQ 打到 0.055、在 Base 上 lp6k 只降一點；差別可能在閉式的 ridge 正則（全資料一次解、按 trace 縮放）等於強力收縮。
4. **合併不能換成一起訓**：C5 同時訓 D＋E 的單一 head 行為像 E_only，不像 Base。
5. Part D（CMI-RM）未跑：權重與快取只在本機，gpu5090-3 沒有。

## 建議的簡單版本
「Base_ME4」＝兩個 head（DefBoth、Embed-TRADES）權重平均 → 用 4 種劣化（lp6k、lp4k、specnoise、pink）做一次 ridge 閉式 rank-1 更新。與 A1* Arena 平手、ME 相同，lp6k 翻盤 0.103 vs 0.071。

## Part D：CMI-RM 轉移（2026-12-17，本機，凍結骨幹、只動 head）

完整表：`docs/experiments/results/a1star_ablation_simple_264d_cmirm_report.md`（腳本 `scripts/eval/cmirm_partd_264d.py`，輸出 `/mnt/seagate/eval_264d_cmirm/`）。快取特徵算出的 Orig 重現 215b（Arena c1 0.6593 vs 0.6601、MC522 0.3441、lp6k −0.154）。

**偏差 D-1**：實際評分路徑是 `score_projector(e)[:,1]`（LN→768→ReLU→768→2），不是規格寫的 `quality_head`；改動對象改成 `score_projector`。附帶：215b 解凍的 `quality_head` 不在評分路徑上，215b 的效果全部來自骨幹 LoRA。

**判定：P1、P2 都不過 → 264 的簡化結論只限 MuQ-Eval A1。**
- P1：`Base` 對 Orig Arena c1 −0.004 [−0.014, +0.006]，沒有進步。
- P2：ME4 在 Arena 不扣分（−0.002），lp6k Δ 加深（−0.154→−0.238），但 pink（−0.309→−0.194）、white（−0.565→−0.419）、osynth（−0.291→−0.224）偵測都變弱，gain |Δ| 沒降。
- 意外的正面讀數（非預登錄）：ME4 讓零樣本人類對齊類上升——nolab（不用人類標籤）SongEval +0.016、MC-522 +0.016、ODAQ ρ 0.34→0.48；lab 版 MC-522 +0.052，但 Arena c3 −0.014（CI 不跨零）。
- head-only 的劣化偵測遠不如 215b 全骨幹 LoRA（white −0.29～−0.57 對 −1.06）。
