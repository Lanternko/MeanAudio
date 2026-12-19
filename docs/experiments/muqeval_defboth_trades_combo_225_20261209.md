# 225 MuQ-Eval：DefBoth × Embed-TRADES 互補結合（聯合訓練 vs. WiSE-FT 權重插值）

登錄日期：2026-12-09（fold 0；主機：`gpu5090-3`）

## 1. 問題與動機

實驗 224 揭露了兩種防禦明顯的互補性：
- **`DefBoth`**（低通＋頻譜噪音單向一致性）能把 20 項 OOD 訊號劣化中的 **19/20 項** 翻盤壓至負方向（`A3a_DefBoth` `HARM20 mean fp = 0.154`，`osynth` 翻盤 `0.8%`），但會拉低 ODAQ $\rho$（`0.541 → 0.360`）與部分外部基準；
- **`Embed-TRADES`** 加上 WiSE-FT 不看任何攻擊配方，就能大幅推升 6 套公開人類基準與 ODAQ $\rho$（`A1_wise_TRADES_a0.75` SongEval `0.6598 → 0.7752`、ODAQ `−0.027 → +0.290`；`A3a_TRADES_e01` Arena `0.6756`、SongEval `0.7794`），但對非低通的噪音／失真類 OOD 劣化修補有限。

本實驗直接檢驗：**「DefBoth + Embed-TRADES」的互補結合（包含兩條路線：(A) 零額外訓練的雙防禦權重插值 Merge；(B) 聯合損失訓練 Joint Training ± 與 Orig 的 WiSE-FT 插值）能否同時守住 6 套外部人類基準＋ODAQ，又維持 18–19/20 項 OOD 劣化的低翻盤率？**

## 2. 聯合訓練臂（MusicEval fold 0，`DEG = ['lp6k', 'lp4k', 'specnoise_r18', 'pink_r18']`）

沿用 223／224 完全相同的切分、種子（`INIT_SEED: A1=22300, A3a=22310`、`DATA_SEED=20261223`）、凍結 BN（bit-exact 檢查）與 `A3a` 真 LoRA（`linear_q/k/v/out` 0–5 層、`max|lora_B| > 1e-4` 斷言）：

| 臂名 | 架構 | DefBoth 一致性 | Embed-TRADES $(\varepsilon_{\text{rel}}, \alpha_{\text{rel}})$ |
|---|---|---|---|
| `A1_DefBoth_TRADES_e02` | A1 | 有（2.0 ReLU² + 0.3 MSE） | `(0.02, 0.01)`，3 步，$\lambda=2.0$ |
| `A1_DefBoth_TRADES_e05` | A1 | 有（2.0 ReLU² + 0.3 MSE） | `(0.05, 0.025)`，3 步，$\lambda=2.0$ |
| `A3a_DefBoth_TRADES_e01` | A3a | 有（2.0 ReLU² + 0.3 MSE） | `(0.01, 0.005)`，3 步，$\lambda=2.0$ |
| `A3a_DefBoth_TRADES_e02` | A3a | 有（2.0 ReLU² + 0.3 MSE） | `(0.02, 0.01)`，3 步，$\lambda=2.0$ |

## 3. 全量評測模型清單（共 18 組新模型／插值 + 224 基準對照）

- **A1 零訓練合併（`223/DefBoth` × `223/TRADES` 或 `224/TRADES_e02`）**：
  - `A1_merge_DefBoth_TRADES_a0.25`、`A1_merge_DefBoth_TRADES_a0.5`、`A1_merge_DefBoth_TRADES_a0.75`
  - `A1_merge_DefBoth_TRADESe02_a0.5`
- **A1 聯合訓練 ＋ WiSE-FT（與 `223/A1_Orig` 插值）**：
  - `A1_DefBoth_TRADES_e02`、`A1_DefBoth_TRADES_e05`
  - `A1_wise_DefBoth_TRADES_e02_a0.75`、`A1_wise_DefBoth_TRADES_e05_a0.5`、`A1_wise_DefBoth_TRADES_e05_a0.75`
- **A3a 零訓練合併（`223/DefBoth` 或 `DefBoth_ASAM` × `224/TRADES_e01/e02`）**：
  - `A3a_merge_DefBoth_TRADESe01_a0.25`、`A3a_merge_DefBoth_TRADESe01_a0.5`、`A3a_merge_DefBoth_TRADESe01_a0.75`
  - `A3a_merge_DefBothASAM_TRADESe01_a0.5`、`A3a_merge_DefBoth_TRADESe02_a0.5`
- **A3a 聯合訓練 ＋ WiSE-FT（與 `223/A3a_Orig` 插值）**：
  - `A3a_DefBoth_TRADES_e01`、`A3a_DefBoth_TRADES_e02`
  - `A3a_wise_DefBoth_TRADES_e01_a0.5`、`A3a_wise_DefBoth_TRADES_e02_a0.5`

## 4. 評測與輸出（同 224 完整套件）

1. 6 套零樣本公開人類基準（Music Arena 1,412 場、SongEval、MusicPrefs、AIME、ODAQ、MC-522）＋ MUSDB18-HQ（50 首）。
2. 20 項 OOD 訊號劣化＋6 項良性變換（`ood_signal_24k.npz`）＋ 11 項 MIDI 符號編輯（`ood_midi_24k.npz`）。
3. 輸出至 `gpu5090-3:/home/kojiek/work/eval_225/`（`summary_225.json`、`table_225.md`，並內附 224 的 `Orig`、`DefBoth`、`TRADES`、`wise_TRADES` 對照列）。
