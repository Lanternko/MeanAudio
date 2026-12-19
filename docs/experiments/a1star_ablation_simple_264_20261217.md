# 264 A1* 拆解消融＋簡單替代方法＋CMI-RM 移植（設計，2026-12-17）

> 原始設計時未排。後續已有[主結果](results/a1star_ablation_simple_264_results.md)與 [Part D 詳表](results/a1star_ablation_simple_264d_cmirm_report.md)。簡化結論限 MuQ-Eval A1，CMI-RM 未通過。

## 0. 背景：A1* 是什麼（gpu5090-3 `work/eval_236/release.json` rule `Single`）

A1* = 兩段：
1. **Base**：同一個 fold／seed 各訓一個 D（DefBoth 單向一致性，4 種劣化）與 E（Embed-TRADES，3 步、半徑 0.05、λ 2）頭，**權重平均**（`common.net`）。
2. **Rank-1 閉式更新**（`design.py system/solve/update`）：只改 A1 頭最後一層、方向固定為 rank-1，ridge 0.3、step 0.45、REL −0.45，資料＝ME clean＋8 種 ME 增強（權重 me）＋natural/generic bank，7 組目標（index 5＝Gap 0.8）。

## 1. 已經做過的消融（exp259／260／263，fresh 區塊，15 fits）

| 臂 | 拿掉／改了什麼 | Arena 一致率 | lp6k 翻盤 | ME OOF |
|---|---|---|---|---|
| Orig | — | 0.616（dev） | 0.478（dev） | 0.825 |
| Base（D+E 合併） | 沒有 rank-1 | 0.645 | 0.171 | 0.833 |
| **A1*（Single）** | — | **0.653** | **0.071** | 0.837 |
| Orig→rank-1 | 沒有 D+E 底 | 0.629（dev） | 0.305（dev） | 0.832 |
| ME4_only | 不用 natural bank、不用額外增強，只用 ME clean＋4 種劣化 | 0.651 | 0.103 | 0.837 |
| ME4_only_NoREL | 再拿掉 REL | 0.646 | 0.119 | 0.838 |
| ridge／step／REL／gain ±20% | 超參數 | 0.652–0.654 | 0.055–0.089 | 0.836–0.837 |
| UntunedDefault | 不調參 | 0.650 | 0.102 | 0.836 |
| Rank1_LoRA（梯度訓練 rank-1） | 不用閉式解 | 0.650 | 0.013（Δ −0.095，過度修正） | 0.828 |
| HeadFT（整頭微調） | — | 0.635 | 0.007（Δ −0.139） | 0.836 |

已能下的結論：**0.45 等數字不關鍵**；**閉式解本身可被梯度 rank-1 LoRA 取代**（lp6k 更好但 ME −0.009）；natural bank＋8 種增強只貢獻 lp6k 0.103→0.071；Arena 的增益大部分來自 Base。

## 2. 缺的格（本實驗要補）

### Part A：Base 裡 D 與 E 誰在出力（只評分，頭已存在 `eval_226/cv/*_{D,E}.pt`）
- A1 `D_only`、A2 `E_only`、A3 `Base`（對照）
- A4 `D+rank1`、A5 `E+rank1`（同 A1* 的 rank-1 設定，只換底）
- A6 `E+rank1_ME4`（E 底＋最精簡資料）

### Part B：rank-1 資料成分 leave-one-out（Base 底）
- B1 `NoNatural`（＝release `WithoutNatural`）、B2 `NoGap`、B3 `NoExtraAug`（8→4 種 ME 增強，保留 natural）、B4 `CleanOnly`（只用 ME clean＋natural，不給任何劣化）

### Part C：更簡單的方法（主角）
- C1 `E+LoRA1`：E 頭上加 rank-1 LoRA（最後一層），用 D 的單向損失（2·ReLU²＋0.3·MSE）＋ME MSE 訓練，early stop 看 dev Spearman；**一個損失、一個模型，沒有權重平均、沒有閉式解**
- C2 `E+LoRA1_ME4`：同 C1，劣化只用 lp6k/lp4k/specnoise/pink
- C3 `ET+D_joint`：單一頭從頭訓，損失＝MSE＋E 項＋D 項（取代「分開訓再平均」）
- C4 `E_lastlayer_rank1`：Embed-TRADES 訓練時只解凍最後一層的 rank-1 更新（把「LoRA 的洞見」放回 Embed-TRADES 本身）

### Part D：CMI-RM 移植可行性（先 pilot）
- 先確認 CMI-RM 的 quality 頭能不能拆成「凍結骨幹嵌入＋線性頭」；可以的話，在它的 pre-head 嵌入上套 C1（或 rank-1 閉式解），訓練標籤用 MusicEval，目標弱點＝194／192 Part 0 已知的輕度白噪、低通、mp3 低位元率加分
- 評估：Arena 一致率、lp6k／mp3／white_snr30 翻盤、MC-522 PQ ρ；不過關就只寫「方法依賴 MuQ-Eval 的頭部結構」

## 3. 判定（預先登錄）

- **主問題（誰貢獻最多）**：對每個成分報「拿掉後 A1* 退多少」與「加到 E_only 上進多少」兩欄，Arena 一致率與 lp6k 翻盤各一，配對 bootstrap 95% CI（以對戰為單位），dev＋fresh 都報。
- **簡單方法成功**＝C1–C4 中任一，fresh 區塊上同時：Arena 一致率 ≥ E_only＋0.005 且 CI 下界 > 0；lp6k 翻盤比 E_only 低 ≥ 30% 相對；ME OOF 跌幅 ≤ 0.005；osynth_r18 翻盤不比 E_only 差。不要求 20/20 基準全進步。
- 次要：HARM 訊號 OOD、MIDI 錯音、benign |Δ|、六個外部人類基準照 exp259 欄位全報。

## 4. 成本與執行

- Part A／B 只評分＋閉式解：約 30–40 min（沿用 exp263 harness）。Part C 每臂 30 fits 頭部訓練：約 2–3 h。Part D pilot：約 1–2 h。
- 走 gpu5090-3 的 p2 queue（>30 min），程式由 sonnet 子代理以 `exp263_causal_ablations.py` 為底實作，App 審查。

## 5. 實作與執行紀錄（2026-12-17）

- 腳本在 `gpu5090-3:/home/kojiek/work/eval_236/`：`exp264_ablation_simple.py`（Part A–C，18 arm，可依 fit×arm 續跑）、`exp264.sh`、`exp264_report.py`（含對 `E_only`／`Base_Single` 的 battle 層配對 bootstrap）。輸出 `exp264_out/`。
- **不走 gpu_queue 的理由**：本機 `~/gpu_queue` 只管本機 GPU；eval_236 的特徵（約 30 GB）只在 gpu5090-3，該機沒有 queue（exp259–263 同樣直接跑）。全量估約 20–30 分鐘，在 tmux `exp264` 跑，本機 watcher 掛 `notify_on_exit` 發通知。
- Smoke（1 dev＋1 fresh fit、2 epoch）：`Base`／`Base_ME4`／`Base_Single` 與 exp263 逐 fit 數字完全相同；廣義 `system_sw` 全開時與 `Base_Single` 預測差 0。
- 偏差：(1) 非合併 head（Orig／D／E／DE）用自己 pool 重新 pooling，只有 ME clean＋4 種 ME 劣化可用（aug／natural 沒存原始 frame）；(2) fresh Orig 與 DE 由 exp264 內的 train.py 複本重訓，未驗證能逐位重現 dev Orig；(3) **Part D 在 gpu5090-3 無法執行**（CMI-RM 權重與 215b 快取只在本機 `/mnt/seagate`），`exp264d.sh` 只是 preflight，其 DONE 標記不代表跑過；Part D 需改在本機另寫。

## 6. Part D：CMI-RM 轉移（2026-12-17 本機補做，跑之前登錄）

**為什麼本機、不走 queue**：CMI-RM 權重與 24 kHz 快取只在本機（`/mnt/seagate/eval_214`）；只做一次凍結骨幹的特徵抽取（約 4 萬段 10 秒，估 20–40 分鐘）＋只動 `quality_head` 的便宜 arm，不訓練骨幹。直接跑，tmux `exp264d`，掛 `notify_on_exit`。

**設計**：骨幹凍結，快取 `quality_head` 的輸入（`eval_audio_embedding`），只在 head 上複製 264 的配方：`D_head`（劣化單調＋音量不變，錨定原始分數）、`E_head`（embedding TRADES）、`Base`＝兩者權重平均、閉式 rank-1（`ME4nolab`＝不用人類標籤只用 4 種劣化；`ME4lab`＝加 MusicEval OVL/REL，照 264 縮放到 CMI-RM 分數尺度），套在 Orig／Base／E 上。對照列：215b 的全骨幹 LoRA（SelfDistill／HybridME）。訓練只用 MusicEval，六個外部基準全為零樣本。

**判讀（預先登錄）**：CMI_Orig 本來就會扣 lp6k，所以「修正方向錯」不適用；Part D 問的是配方能不能免費加強穩健性、會不會加分人類一致率。
- P1（平均有效）：`Base` 對 Orig 的 Arena c1 一致率 bootstrap CI 下界 > 0，且不低於 D_head／E_head 中較好者。
- P2（閉式免費）：`*_ME4*` 對其起點 Arena c1 下降 ≤ 0.005，且訓練內劣化（lp6k、pink）Δ 更負、gain_m6 |Δ| 下降；未訓練的 white_snr10／osynth_r18 不變差。
- P1、P2 都過＝轉移成立；只過 P2＝閉式部分可轉移、平均不可；都不過＝264 的結論只限 MuQ-Eval A1。
- 前提檢查：從快取特徵算出的 Orig 要重現 215b CMI_Orig（Arena c1 0.6601、MC522 0.3440、stress lp6k −0.155），否則停。
