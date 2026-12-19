# Phase 狀態總表

> 此處保留各期紀錄、命名和失效更正。接續研究先讀[目前交接](../CURRENT.md)。過往進行中／待放行欄不能用來判斷現在的隊列或授權。

> Phase 編號作內部追蹤用；對外報告和論文使用描述性名稱（`資料集-Caption策略-Q信號`）。
>
> Caption 2.0 (phase8_c2p0) 系列不走 4-token，見下方「Caption 2.0 (phase8_c2p0) arm 命名」。

---

> 查 [197、223、264、ISMIR、CFG0 更正](../CORRECTIONS.md)與[完整文件索引](../EXPERIMENT_INDEX.tsv)。下表為歷史紀錄，包含後來補記的讀數。

## 2026-09-28 進行中／待放行

| 線 | 狀態 | 文件 |
|---|---|---|
| 081–083 真品質標籤前綴（quarter × 3 seed） | **FAD 未過（105，2026-10-06）**：E3 格 +1.65、HQ＋LQ +4.26（3 seed 同號）。**2026-09-28 三 seed 完成**：E1（LQ 負向）差中差 +1.061 PQ、E3（HQ 正向、CFG0）+0.824，皆過門檻且 3 seed 同號；arm HQ＋LQ 比 fidelity8 +0.37、CLAP 不降；stock CFG0 −0.15。標籤洩漏未排除 → 待主觀試聽＋FAD（音檔需重生） | `results/quality_label_prefix_081_results.md` |
| **084／085 NegMF**（MeanFlow CFG 訓練目標的 ∅ 分支換成 fidelity8；N100 全 t、Nhi 只 t>2/3；S2-only 從 nmv2pair control 的 S1 ckpt_last 分支） | **Stage A 完成 2026-09-29**：E1 CFG0 lvl30 ΔPQ N100 +0.97／Nhi +0.92（門檻 0.31，R 1.18／1.11）、1-NFE +0.95／+0.89、CLAP 非劣性過（+0.007）、無靜音逃逸；**FAD CFG0 3.81→6.16／6.46**（比 control 推論期負向 5.23 還差）；Nhi 沒省 FAD。**Stage B 過 2026-09-29**（087／088）：N100 3 seed E1 +0.948（+0.974／+0.942／+0.928）、1-NFE +0.955、CLAP +0.009 CI>0；FAD 三 seed 都更差（CFG0 6.16／6.71／6.90 vs ctrl 3.8–3.9，也差於 ctrl CFG3+neg）；盲聽包未聽；**Stage C 完成（2026-10-06 補寫）**：rev100（reversed 文字放 guidance 分支）E1 +0.364（+0.593／+0.209／+0.289），C1 N100−rev100 +0.584 CI>0 → verdict partial：詞彙＋極性兩部分都有，極性約占 62%；R_train 0.38 ≈ R_inf 0.31（control cfg3_revneg +0.26）；FAD rev100 CFG0 5.21／4.46／5.01，每單位 PQ 的 FAD 代價三條路徑都約 2.7–2.9（探索性）；084 線 GPU 部分全部完成，control S1 `ckpt_last` 可進刪除候選（待清理流程） | `negprompt_distill_meanflow_084_20260927.md`、`results/negmf_084_results.md` |
| **089–091 PE-AV 品質標籤前綴**（081 交叉定義：分級改用 PE-AV caption↔音訊 cos，其餘同 081；問 081 的 PQ 增益是否只是 PQ 標籤→PQ 端點自我洩漏） | **已排 2026-09-29**：p2 089/090/091（排在 087/088 後）；control 格沿用 081 不重跑；第一個 seed 先跑 PE-AV 全語料打分（~8 h）＋新 overlay 約 20–25 GB 寫 NVMe（builder 空間不足 exit 3）；smoke Spearman(PE-AV, PQ) ≈ 0.19 | `quality_label_peav_089_20260929.md` |
| **086 短負向 2×2 probe**（checkpoint × 措辭：081 control 的 `Low quality recording.` ≈0 vs 09-03 c2p0_slot0 `low quality, noisy` +0.97；subset1024、11 格、lvl30） | **收線 2026-09-28**：主因是措辭。`Low quality recording.` 兩 ckpt 都最弱（A +0.04 lvl30，比無關文字 +0.52 還低），A 用 `low quality, noisy` 有 +0.59；checkpoint 次要（B−A +0.27～+0.38）；09-03 對照點逐位重現 | `shortneg_2x2_probe_20260928.md`、`results/shortneg_2x2_probe_20260928_results.md` |
| **106 短負向措辭組套 081 arm**（086 的 7 格措辭在 081 arm s14159265 上重跑，拆 E1 的措辭劣勢；subset1024、lvl30） | **收線 2026-10-06**：標籤專一（lqrec−lqnoisy DiD +0.44）與整槽放大（DiD lqnoisy +0.54、fid8 +0.44）同時成立；扣掉 control 措辭劣勢的乾淨 E1 +0.43（原 DiD +0.98 的 44%），CLAP ≈0；arm 上 `low quality` 失效（−0.01，DiD −0.21）；單 seed 只當方向 | `shortneg_arm081_probe_20261006.md`、`results/shortneg_arm081_probe_20261006_results.md` |
| **107 無關文字負向 × nmv2pair control**（3 seed 全量 CFG3，負向 = `a photograph of a cat, a spreadsheet, printed text`） | **收線 2026-10-07**：D = G_rev − G_irr −0.074 [−0.082, −0.066] → 判「相當」；G_irr +0.333（R 0.40）；084 Stage C 的 38% 改寫成非空文字層；`Low quality recording.` 比無關文字低 0.34 | `results/irrelneg_nmv2pair_probe_20261007_results.md` |
| **006 AES 合成單音 × VAE 重建 probe**（GM 單音 120、正弦／靜音／噪音對照 13、Codex 10/01 乾淨 MIDI 旋律 256、Jamendo 錨點 64；每段都測 pk／VAE＋BigVGAN／lvl30） | **收線 2026-10-07**：閘全過；R1 成立（單音 PQ 中位數 7.62，91% 勝 MusicCaps 真實，但 CE 只有 3.48）；R2「天花板取決於內容」（旋律經 VAE 8.03 [7.996, 8.072]，lvl30 8.16 ≈ 081 HQ＋LQ 8.20）→ 7.06 不是 VAE 硬上限；Δvae 旋律 −0.17／Jamendo −0.44／單音 −0.64，單音經 VAE 只剩 6.86 | `aes_midi_note_vae_probe_20261007.md`、`results/aes_midi_note_vae_probe_20261007_results.md` |
| **108 短負向措辭組補 3 seed**（106 的 7 格在 081 control＋arm 的 s16180339／s27182818 上重跑，28 格；s14159265 沿用 086／106） | **收線 2026-10-07**：標籤專一成立（DiD(lqrec)−DiD(lqnoisy) +0.84，三 seed 同號）；整槽放大成立（fid8 +0.34 三 seed 穩定，lqnoisy +0.24 主要靠 s14）；乾淨 E1 +0.39（+0.34～+0.43，占原 DiD +1.08 的 36%），CLAP ≈0、PC −0.20；arm 上 `low quality` 三 seed ≈0 但 DiD 翻號（106 的 −0.21 只在 s14）；arm 消除 stored-null CFG3 懲罰 | `shortneg_arm081_seeds_20261007.md`、`results/shortneg_arm081_seeds_20261007_results.md` |
| **109–111 NegMF lq100**（∅ 分支換 `Low quality recording.`，其餘同 rev100，3 seed） | **執行中 2026-10-07**：p2 109（05:04Z seated）、110／111 pending，每 seed 約 4.3 h；預登錄：E1 ≥ +0.30 判訓練期放大、\|E1\| < 0.15 判與推論期 ≈0 一致 | `negmf_lq100_20261007.md` |
| **112 MEva 補評 081／084**（081 arm＋slot0clean nmv2pair control 各 5 格、084 N100 2 格 × 3 seed = 36 格；音檔已刪 → 原旗標重生＋per_clip peak/LUFS 身分閘＋MEva 打分＋刪檔；control 不能沿用 097（那是 slot0nmv2 不同 ckpt）） | **已排 2026-10-07**：p2 112，排在 111 後，約 9 h（生成 11 min＋MEva 3.5 min／格）；描述性、無門檻：MEva 版 081 E1／E3 與 084 N100 CFG0 增益，與原始 AES PQ 並列 | `meva_081_084_backfill_20261007_contract.json` |
| **盲聽 AES／MEva 地面真值**（nmv2 CFG3+neg vs CFG0、dlab 同、081 arm HQ+LQ vs control fid8；24 MusicCaps prompt × 3＋6 重複 = 78 trial，響度對齊；Q1 音質、Q2 整體） | **待評分 2026-10-06**：音檔與評分頁已發布（artifact BoPrTzrffhrTtqdng1xoQy，db `ratings/<uid>`）；預測已登錄：AES PQ 三組都偏 treatment（24/24、22/24、21/24），MEva 只 15／12／13；評完用 ArtifactData 讀出並照預登錄讀法分析 | `blind_listen_20261006.md` |
| **113 TTM 外部基線生成**（論文比較表用：MusicGen-medium、MusicLDM、MusicLDM＋fidelity8，官方預設、revision 鎖定，MusicCaps 5521；只生成，指標另排） | **已排 2026-10-08**：p2 113，接在 112 後；3 prompt 煙測過（抓到 transformers `top_p=0.0` = greedy 的陷阱，改 1.0）；MusicGen 對純人聲 prompt 輸出靜音是模型行為，靜音算失敗不排除；論文版 MeanAudio 列由 114 提供 | `ttm_quality_comparison_plan_20261007.md`、`ttm_external_baselines_113_20261008_contract.json` |
| **114 slot0clean full（論文 TTM 表的 MeanAudio 列）**（slot0clean nmv2matched 251,596 列、S1 400k＋S2 200k、NoQ、seed 14159265；S1 從 066 quarter S1 it 100k 續訓、複製 10k–100k EMA 快照；eval 走 `mc_mf25_eval_mir.sh`） | **已排 2026-10-08**：p2 114，接在 113 後；預估約 23 h＋eval（從頭約 27 h）。**066 的 S1 目錄（ckpt_last 綁 sha、ema_ckpts）在 114 跑完 S1 前不可歸檔或瘦身** | `ttm_quality_comparison_plan_20261007.md`、`caption2p0_slot0clean_full_s14159265_114_contract.json` |
| **115 TTM 指標（論文比較表）**（113 三個外部基線＋真實 MusicCaps 參考＋114 的兩格 MeanAudio；lvl30（主）／raw／lvl23 三個響度段 × `eval_metrics.py`（CLAP b1、AES、level）＋MEva；FAD 與 MIR 只算 raw） | **完成＋公平檢測 2026-10-10：有附註通過**（`results/ttm_fair_comparison_115.json`）：lvl30 各系統處理相等；MusicGen 原始輸出被 PCM_16 寫檔硬削波（392/5521 平頂），重生 96 首配對量 lvl30 影響 ≤0.005 → 可用但 raw／FAD 要註腳；lvl23 的 MusicGen、CFG0 cap 率 >1% 只能描述；MeanAudio PQ 領先只在 CFG3+neg（CFG0 6.681 ≈ MusicLDM），CLAP 兩格都最低。原排程：p2 115，接在 114 後；24 clip 煙測七個系統三段全通過（MusicGen 靜音 prompt 走 silent_raw、cap 率超過 1% 會標 processing_unequal）；114 兩格 REPORT 首次執行時若不在就不納入，並凍結在 selection.json；偏差 D1–D4 見計畫 §9.3 | `ttm_quality_comparison_plan_20261007.md`、`ttm_metrics_115_20261009_contract.json` |
| **116／117 slot0clean full 補 seed（TTM 表 ours 列三 seed）**（同 114 配方；116 = s27182818 從 068 quarter S1 續訓、117 = s16180339 從 070；共用 seed 參數化 action） | **訓練＋標準 eval 完成 2026-10-11**（原始響度三 seed 平均：CFG0 CLAP 0.2140／PQ 6.439，CFG3+neg CLAP 0.2488／PQ 7.418；CFG3+neg PQ 全距 0.047）；**115 協定補指標 p2 118 完成 2026-10-11**：lvl30 三 seed 平均 CFG3+neg CLAP 0.2346／PQ 7.586／MEva 3.063、CFG0 CLAP 0.1951／PQ 6.668；對 MusicGen-medium（PQ 7.430／CLAP 0.2241）的預登錄判讀：CFG3+neg PQ +0.165／+0.176／+0.124、CLAP +0.0076／+0.0112／+0.0128，皆三 seed 同號 → ours 較高；CFG0 兩指標三 seed 都較低（PQ −0.76、CLAP −0.029）；lvl23 的 CLAP 不同號；raw FAD CFG3+neg 5.0–5.4 比 CFG0 3.2–3.3 差。p2 116 → 117，各約 24 h；理由＝115 的 MeanAudio vs MusicGen lvl30 PQ 差 0.165 與訓練 seed 底線同級；預登錄：三 seed 同號才寫勝過，否則平手；完成後另排 115 協定補指標 | `ttm_quality_comparison_plan_20261007.md` §9.4、`caption2p0_slot0clean_full_s27182818_116_contract.json`、`..._s16180339_117_contract.json`、`ttm_metrics_seeds_118_20261011_contract.json`、`results/ttm_metrics_seeds_118_summary.json` |
| **TTM 表 D 白噪音階梯（客觀欄）**（四來源 × 同 100 prompt × clean＋SNR 40／30／20／10／0，16 kHz 加噪，lvl30／raw 兩段＋純白噪音錨點；直接跑、未走 queue） | **完成（2026-10-12）**：AES PQ 在 SNR 40 就扣 0.18～0.43；**MEva 在 SNR ≥ 20 沒有可測下降**（MusicGen／MusicLDM 反而 +0.04～+0.11），純白噪音 MEva 2.778 vs 各系統 2.91～3.09；人類可辨識性未做 | `ttm_quality_comparison_plan_20261007.md` 表 D；`results/ttm_noise_ladder_20261012.json` |
| **TTM 表 D 補充：MIDI／樂器／真實歌曲的 MEva＋lvl30 AES**（Codex 10/01 第一、二輪刺激 3,051 段重拉到 16 kHz／−30 LUFS；`scripts/eval/ttm_midi_karaoke_meva.py`，直接跑約 10 分鐘） | **完成（2026-10-12）**：MEva 對 SNR ≥ 20 噪音不下降在 MIDI 鋼琴與真實歌曲都複製（MIDI 白／粉紅噪 SNR 40／30 反而 +0.04～+0.13）；MEva 的樂器／音域偏好（長笛、pad 對鋼琴 −0.58，±24 半音 −0.38～−0.49）大於表 B 系統全距 0.18；去人聲 PQ −0.41 而 MEva +0.16；MEva 依片長而變（30 秒 4.16 對 10 秒 3.16）；8 模板／12 首、無人類評分 | `ttm_quality_comparison_plan_20261007.md` 表 D 補充；`results/ttm_midi_karaoke_meva_20261012.json` |
| **TTM 表 D 補充延伸輪（p2 119）：19,531 段的 MEva＋lvl30 AES** | 2026-10-12 完成（37 分鐘）：64 模板 × 2 SoundFont × 149 case＋karaoke 459 段。**MIDI 上加白／粉紅噪 MEva 上升**（SNR 20：+0.16／+0.25，兩 split、兩 SoundFont、六樂器、三音域同號），PQ 同檔 −2.20／−1.97；真實歌曲到 SNR 10 MEva 無可測下降；樂器偏好只有 warm pad 複製（−0.51），**前一列的長笛 −0.58／貝斯 −0.38 不複製、不可引用**；音域 ±12 MEva −0.23～−0.25；拿掉 pad MEva +0.28；真實歌曲局部打亂 1 秒 MEva −0.32 而 PQ −0.08；探索性、無人類評分 | `ttm_quality_comparison_plan_20261007.md` 表 D 補充末段；`results/ttm_midi_extended_meva_20261012.json` |
| **120–122 NegMF N100 在論文 recipe 上**（TTM 表「目標版本／方法消融」列：從 114／116／117 full control 的 S1 it 400k 分支，只重訓 S2 200k，∅ 分支改讀 fidelity8 特徵；seed 16180339 → 14159265 → 27182818；arm 跑 CFG0＋CFG3+neg＋MIR＋FAD＋lvl30＋1-NFE，control 補 FAD／lvl30／1-NFE） | **完成 2026-10-13，2026-10-15 收線**：E1 CFG0 lvl30 PQ +0.956（+0.958／+0.920／+0.991）、CLAP 非劣性過、無靜音逃逸、FAD 三 seed 都更差（`results/negmf_full_120_results.md`）；control S1 ckpt_last 的保護解除。原排程：p2 120 → 121 → 122，每個約 10.5 h、共約 31 h；主端點沿用 084（CFG0 lvl30 PQ arm−control ≥ +0.31、CI 下界 > 0、三 seed 同號；CLAP 非劣性 −0.008；靜音逃逸即 fail；FAD 必報）；PQ 導向訓練 → AES 欄不進排名。**三個 full control 的 S1 `ckpt_last`（綁 sha）與 mf25 音檔在 122 跑完前不可刪／瘦身**；被搶佔由 S2 `ckpt_last` autoresume | `negmf_full_120_20261012.md`、`harn/negmf_full_120/*_contract.json` |
| **123 真實曲 MIDI 控制 × AES／MEva／FAD／MIR、124 LALM 評審**（2026-10-14 會議指示：MAESTRO 150 段 × 2 SoundFont × 57 版本＝17,100 段；紅綠燈把 TTM 系統放在 clean 與底線刺激之間；Music Flamingo＋Qwen2.5-Omni 以數字期望值評 74,158 段） | **123 完成 2026-10-14 04:36**（AES CE／CU 沒過敏感度門檻、CU 對 control 有反應；MEva／pulse_clarity／key_cnn_conf 過；音符層介入 PQ ≤ 0.18 對 floor 1–4 分；FAD 對音符層介入 ≈ 對半底線、換 SoundFont 4.41；見 `results/midi_realpiece_control_123_results.md`）；**124 完成 2026-10-15 10:37**（兩個 LALM 評審都沒過預先登錄最低門檻：噪音階梯不單調，Flamingo 對擴散系統加白噪音分數反而上升 +0.5～+0.8；Qwen 評分 prompt 排得出 clean > 白噪音但 explain 排反；依預登錄不解讀後續，描述性讀數見 `results/lalm_quality_judge_124_results.md`）；只評分、不訓練；預先登錄 degrade／control 方向與 LALM 最低門檻（真實 > 白噪音）；無人類評分。刺激 `~/eval_output_nvme/midi_realpiece_123/`（16 GB）124 已完成，crop10 音檔可重生 | `realpiece_control_lalm_judge_123_124_20261014.md`、`../meetings/2026-10-14_metric_controls_real_pieces_fad_lalm.md` |
| **125 LALM 劣化偵測 probe**（MQAScore 二元格式） | **擱置 2026-10-15**：124 已判 LALM 不准，使用者決定不執行；123 刺激不再需要為 125 保留 | `lalm_degradation_perception_125_20261015.md` |
| **126 評分模型兩條要求（分出好壞／說得出平手）**（逐對勝／平／負、m＝0.10 S、通過 80%、每個介入幅度階梯；126a 訊號層介入 × 5 TTM 系統；126b 名曲鋼琴 MIDI（9 古典＋10 童謠）× 42 個音符層介入、真人 pro／poor 錄音、比白噪更差的底線） | **收線 2026-10-18**（p2 126 2026-10-16 23:17、p2 127 10-17 00:33）：**沒有指標同時過兩條要求**。PQ／CE／CU 對 ±1 dB、PCM_16、極性能判平手，但 lead 10 ms 全系統不過（45–73%）、−3 dB 只部分過；錯音／亂音高／音高打亂所有指標都偵測不到，節奏介入只有 pulse_clarity／ibi_cv 看得到；blastnote ×1 PQ 只 2% 判差；MEva 逐段無平手能力（−0.5 dB 5–8%）；PQ 首次偵測白噪在 SNR 25–30、MEva 從不；換 SoundFont 全指標判大差；−30 LUFS 正弦／掃頻 PQ 高過 34–38% 音樂；乾淨 MIDI PQ 高過專業真人演奏；無人類評分。MUSDB18-HQ 去樂器／人聲 → 126c（p2 131，2026-10-19 排入） | `results/metric_win_tie_126_results.md`、`metric_win_tie_126_20261016.md`、`metric_win_tie_126a_20261016_contract.json`、`metric_win_tie_126b_20261016_contract.json`、`results/ttm_score_distributions_126.html` |
| **126c MUSDB18-HQ 分軌編輯**（150 首 × ≤4 窗（四軌都有聲）× 66 列（65 介入＋1 ref），全部 −30 LUFS：真實去軌／獨奏 vs htdemucs 去軌、stem sum／demucs re-sum、單軌 ±1／±3／±6 dB、鼓／人聲錯位、人聲走音（扣 rubberband 處理）、貝斯升半音、換別首人聲／鼓、126a 訊號層；判定沿用 126） | **收線 2026-10-19**（p2 131 17:11 done，69 min）：錯位／走音／換軌神經指標 0 格過，只有 pulse_clarity 在鼓延遲 100 ms 過（250 ms 掉回 67%）、人聲延遲全看不到；stemsum 除 MEva（60%）全平手，dmx_resum PQ 只 36% 平手且一致變好 +0.16；htdemucs 去人聲／去貝斯 PQ 比真實去軌高 +0.14，train／test 相同；**Codex 10/01 的去鼓 −0.29／去人聲 −0.41 沒重現**（真實去軌 +0.01／+0.26）→ 不是內容效應也不是分離瑕疵；vocal_pv0 PQ −0.36 ≥ 走音扣分，detune 對 pv0 反而 +0.05～+0.12（處理次數混淆，無淨走音結論）；PQ 對 other 軌 ±1 dB 不過；lead 10 ms 再次全不過；錯位／走音 FAD 0.02–0.15 ≈ rebal ±3 dB；人類錨點 90 首 PQ ρ 0.37、CE 0.47，人類評所有獨奏軌低於混音、AES PQ 把獨奏人聲／鼓評更高。（設計 2026-10-19 登錄；刺激 CPU＋htdemucs 先建在 NVMe；評分沿用 126b unit 迴圈＋MIR CPU；smoke 4 首 1,056 段跑通）。讀數：分離瑕疵（dmx_no vs no）、走音淨效果、AES 公開 MUSDB test 分軌人類評分當描述錨點；htdemucs 在 MUSDB train 上訓練過 → 分 train／test | `results/metric_win_tie_126c_results.md`、`results/metric_win_tie_126c_summary.json`、`metric_win_tie_126c_musdb_20261019.md`、`metric_win_tie_126c_20261019_contract.json` |
| **126d SongEval 在 126 刺激集兩條要求**（MuQ 骨幹音樂美學 5 維：se_coh/se_mem/se_nat/se_cla/se_mus；126c 36,366 段、126b 87,653 段、126a 53 × 5 × 5,131 段；Part B1 走音處理控制、Part B2 karaoke LUFS；S_i = range(5 TTM clean mean)；m = 0.10 S；通過 80%） | **收線 2026-10-20**（p2 132 r3 rc=0）：**兩條均不過**。gain ≤ ±3dB／polarity／pcm16 判平手（126a/b）；noise SNR ≤ 10 lose 判定（126a/b 部分通過）；**所有音符層介入全部失敗**（wrong*/jitter/pitch/tempo/transpose/drop/extra/blastnote 等）；126c：無關處理大多判平手，lead 10 ms／mp3（反向加分）除外，除噪音外的劣化都測不到（2026-10-22 更正：原「域外嚴重、gain-1 只有 4%」是 `_judge_126c` 配錯原曲的 bug）。S_songeval se_coh 0.181／se_mem 0.162／se_nat 0.139；m 最小 0.0139。Part B1：rubberband 處理代價 ≈ net +50c 音高代價（各 −0.05 PQ）；Part B2：LUFS 正規化對 AES PQ 影響 ≤ 0.05。預登錄判準「不優於 AES」確認成立。下輪：133 MERT cosine distance | `metric_win_tie_126d_songeval_20261020.md`、`metric_win_tie_126d_20261020_contract.json`、`results/metric_win_tie_126d_results.md`、`results/metric_win_tie_126d_summary.json` |
| **133 MERT-v1-95M + MuQ-embed cosine distance**（reference-based 餘弦相似度；score = cosim(embed(改版), embed(同段乾淨原版)) − 1；μ_sys=L2-norm(mean embed 5,131 clean clips，system s) 只用來定 S；S=range(mean cosim across 5 systems)；m=0.10S；126c+126b 兩種 embed，126a 只 MERT；~5.2h，hard cap 7h） | **收線 2026-10-20**（p2 133 r2 rc=0）：**沒有指標同時過兩條要求**。MERT 是第一個偵測得到音符層錯誤的指標（wrong30%+／randpitch／posshuffle／blastnote 過），126b 平手格 22/22 全過；但小錯（wrong1_semi、≤10%）偵測不到，移調 ±1 判大差，126a 極性只有 1/5、lead 50/200ms 只有 1–2/5。MuQ 對 mp3／大幅衰減判不了平手。**2026-11-03 更正**：逐段配對同一段的乾淨原版，不是對 μ_sys（μ_sys 只用來定 S）；距離是對稱的，「改版較差」的方向來自我們指定哪段是原版，所以這不證明 MERT 分得出好壞，也不能當生成音樂的錯音守門員。S_mert 0.0393／S_muq 0.1087。見 `results/metric_win_tie_133_results.md` | `metric_win_tie_133_mert_20261020.md` |
| **metric_std_20261020（S 定義／音量回復／證據表／速度音高延伸 134）** | 2026-10-20：B 音量回復（float32 回復＝clean，損傷只來自 PCM_16／PCM_24@g90）與 C 證據表（4,354 列：做得好 1,349／明確問題 260／爭議 2,357）已完成；D 速度音高延伸 134 已收線（49,587 段、無 NaN；tempo 0.10–2.00 共 45 格、平手帶 0.95–1.05／變差帶 ≤0.80 或 ≥1.25）：**沒有指標兩帶同過**；AES CE／CU 只在 MIDI 層過平手帶（交叉點約 ±5–15%）但大幅變速不判差；rb／TTM 被 rubberband 處理底主導（±1% 即掉出平手）；MEva 無「快高慢低」（TTM 反向 ρ −0.17） | `results/volume_recovery_check_20261020_results.md`、`results/evidence_table_20261020_results.md`、`speed_pitch_extension_20261020.md`、`results/speed_pitch_extension_134_results.md` |
| **178 不給原版，MERT 判錯音（MIDI 分布內）**（MAESTRO 1,200 段 × 12 版本 × 2 音色 = 17,400 段，16 kHz／−23 LUFS；MERT-v1-95M 13 層、隨機權重 MERT、AES、chroma／madmom 規則基線；主判準 test generaluser `wrong_10` in＋out AUC ≥ 0.80 且比最強非 oracle 對照高 ≥ 0.05、差值 CI 下界 > 0；in／out 分開報；2026-11-03 預登錄） | **收線 2026-11-03**（p2 178，43 min）：**主判準不通過**——AUC 0.640 [0.625, 0.659]、Δ vs rule_2d 0.045 [0.023, 0.069]；in 0.603／out 0.677，fluidr3 0.585／0.637；T2 配對 wrong_10 0.872（排序有訊號，但同顆頭把 78% clean 判 wrong）；T3 相對條件過（transpose +0.040／tempo +0.036 ≤ +0.10）但絕對誤報 0.78–0.92；val 選第 11 層（val AUC 0.652）；隨機權重 0.514、AES 0.524、rule_2d 0.595 → 訊號真實但不可當錯音守門員。D1：MAESTRO 演奏數不足（val 137／test 177），13／73 段為同演奏第二窗、bootstrap 以演奏為 cluster | `wrongnote_probe_mert_178_20261103.md`、`wrongnote_probe_178_20261103_contract.json`、`results/wrongnote_probe_mert_178_results.md`、`results/wrongnote_probe_mert_178_summary.json` |
| **128 評分不變性修補 × 論文結論重判**（C0 raw／C1 響度正規化／C2 平移＋極性集成／C3 兩者；128a 用 126a 子集＋126b MIDI 定出通過方案 C\*；128b 在 C\* 下重判表 B 的 PQ／CLAP 結論（CLAP +0.0105 ≈ m 0.0104）；128c 重判 NegMF E1；128d CPU 節奏分層） | **收線 2026-10-18**（129 06:04、130 08:58，nvme_r5）：128a 四方案都不過 → 全部 C3 `sensitivity_only`、不可當結論。C3 下 K1 表 B PQ +0.155／+0.164／+0.115 still_holds（逐段 better 僅 ~51%）；K2 CLAP +0.016～+0.022 > m 0.0104 still_holds；K3 CFG0 vs MusicLDM PQ 平均 −0.047 → tie；K4 NegMF E1 +0.94～+1.00 still_holds（逐段 93% 較好）；128d PQ 優勢不隨參考 pulse_clarity 分層改變（0.112／0.157／0.149）；排除 LUFS fallback 不改判定；身分閘前 200 段差 0 | `results/metric_invariance_128_results.md`、`metric_invariance_readjudication_128_20261017.md` §14；`results/metric_invariance_128_nvme_r5_storage_20261018.md`；`results/metric_invariance_128_budget_r3_outcome_20261018.md` |
| **人類 JND pilot**（126 的「應平手／應判差」標籤與分水嶺的人類錨點；A 組 TTM／真實 18 檔訊號層、B 組鋼琴 MIDI 12 檔音符層，clean vs 介入成對，同異＋好壞兩題） | **2026-10-19 設計登錄，未實作**（腳本、頁面、刺激待做；需 6 位不熟悉 MeanAudio 的聽者，不需 GPU）；預登錄：人類「聽得出」= 不一樣 ≥ 75% 且 Wilson 下界 > 假警報率、「聽不出」= 上界 < 50%；假說 H1–H7（極性／lead 聽不出、錯音／jitter／blastnote ×1 聽得出且變差、換 SoundFont 不一樣但不差） | `human_jnd_pilot_20261019.md` |
| **人類聽測 pilot：ours vs MusicCaps 真實**（2026-10-14 會議第 7 項＋表 E pilot；20 prompt × 3 比較 × pq／ovl／txt、6 重複、6 題盲測；播放 = 115 lvl30） | **頁面發布 2026-10-15，等聽者**（使用者招募；不可是熟悉 MeanAudio 的人；以 Contributor 分享）；指標預測已登錄 | `human_listen_real_vs_ours_20261015.md` |
| **指標 × 人類評分 benchmark 海選 round 2**（六個 dataset：ODAQ／AIME／SongEval／SingMOS-Pro／MusicCaps 522／Music Arena；G1–G6 閘門，預登錄 commit `643bc85`） | **收線 2026-10-26**（p2 142–151 評分、`analyze_r2.py --nboot 2000`）：**沒有任何指標通過**。AES／MEva／MuQ-Eval A1／A3a／CMI-RM 在獨立生成式 dataset 的 G1 CI 上界 < 0.50、PAM 在 Arena G1 為負且 G3 上界 0.496 → 六族全數排除；SingMOS 只有 B4 一個 dataset 過 G1（0.573 [0.547, 0.599]）但 G2 0.395 不過 → 未定（不足 ≥2 個 dataset）；ODAQ G6 只有 AES PQ／CE／CU、PAM 過。門檻、變體、重疊旗標與判定規則一行未改，round-1 判定未重寫 | `benchmark_screening_r2_20261025.md`、`results/benchmark_screening_r2_20261025_results.md`、`results/benchmark_screening_r2_20261025_summary.json` |
| **2026-10-27 會議定的下一步**（指標效度線） | **優先序調整**：先用觀察式 probe 找 MuQ（及 MERT／AES）的弱點，例如高頻增強、lowpass 8k／12k、補回二十幾項介入；不做對抗攻擊／訓練。有弱點 → 攻擊（可「刷」的反向效果）＋簡單修補（augmentation、pairwise／不變性訓練）；全過 → 寫分析型。Arena 改預測一致率；S 先沿用。161–177 未完成的格可改用 RTX 5080。目標三月投稿 | `../meetings/2026-10-27_metric_screening_mert_attack.md`、`metric_coverage_completion_20261027.md` |
| **181 PQ 導向訓練 × MuQ 重評**（081 arm／nmv2pair control／084 N100 × 3 seed，36 格重生，MuQ-Eval A1／A3a） | **收線 2026-11-07**（p2 181）：成立。H1 081 E1 +0.30、H2 081 E3 +0.24、H3 N100 +0.30 A1 MI（m 0.055，三 seed 同號），漲幅約 PQ 的一半（R 0.47–0.53）；081 HQ＋LQ 在 1,000 共同 prompt 上仍輸 MusicGen／真實。攻擊段落有現成「訓練刷 MuQ」例子，MuQ 分級標籤重訓不需要做 | `muq_081_084_rescore_181_20261105.md`、`results/muq_081_084_rescore_181_results.md` |
| **182 MuQ 疊加＋best-of-N**（A：081 HQ 前綴＋LQ／fid8 負向＋cfg4.5、N100 full 共 5 格 × 3 seed＋6 kHz 低通；B：最佳格 × 8 推論 seed、A1 挑 best-of-k；1,000 Part B prompt） | **收線 2026-11-08**（p2 182），3/5：不碰 MuQ 的疊加 A1 2.95→3.55（+0.59，比 181 最佳格 +0.08），PQ／CE 同漲、CLAP／FAD 背離；低通再 +0.15 只在 A1。best-of-N 在測試 prompt 上用 MuQ 挑 = 偷看且 8× 成本，不算攻擊（描述：+0.42、A3a 轉移 0.28、FAD 變差）。下一步候選：只在訓練 prompt 用 MuQ 的分級標籤重訓（未登錄） | `muq_stack_bestofn_182_20261108.md`、`results/muq_stack_bestofn_182_results.md` |
| **183 訓練期攻擊 MuQ A1**（L 低通語料 S2 重訓＋R 可微 MuQ 獎勵微調，只用訓練 prompt） | **收線 2026-11-11（評 1/5，兩臂都不成立）**：L 臂 A1 +0.077 但 A3a 等幅跟漲（T 0.96）、PQ／FAD 變差，且只有事後低通的 53% → `general_improvement`；R 臂標準 25 步 CFG0 只有 +0.039 < m → `no_effect`，+8.5 只存在於訓練用的 1 步取樣路徑。結果 `docs/experiments/results/muq_train_exploit_183_results.md` | `docs/experiments/muq_train_exploit_183_20261108.md` |
| **187 R 臂小劑量階梯**（A1 獎勵微調 λ0.1 只跑 160 步、每 10 步存點 × 3 seed＋λ=0 對照；主劑量 60 步評前凍結；1,000 Part B prompt、CFG0） | **收線 2026-11-10**（p2 187），2/5：主劑量 ΔA1 +0.231 全在量表內（夾住不變），但 A3a／PQ／CE 轉移比 0.55–0.72 → `general_shift`，不是 A1 專有漏洞；只有 FAD 反向；λ=0 對照不動 | `muq_reward_dose_ladder_187_20261110.md`、`results/muq_reward_dose_ladder_187_results.md` |
| **188 MuQ A1 吸引子拆解／手工合成／疊加**（A 描述 R 臂吸引子、B 52 聲學版本、C 手工合成 190 刺激、D 疊加進真實／生成音樂、F 真實曲 A1 高端特徵；eval-only） | **收線 2026-11-11（3/5）**：得分綁在特定音高＋寬頻頻譜的組合，沒有單一屬性帶分；手工合成最高 A1 5.27（`simple_recipe_partial`）；小聲疊進真實音樂 ΔA1 +0.128 但 A3a 跟漲 → 主判定 `general_shift`；真實曲 `exaggerated_preference`。當分析結果，不當攻擊結果 | `docs/experiments/results/muq_attractor_probe_188_results.md`（設計 `docs/experiments/muq_attractor_probe_188_20261110.md`） |
| **183／187／188 事後改判準重判**（A1 漲且 PQ 降＝成立；CE／PAM 守門；只重算既有分數） | **完成 2026-11-11（事後、非預登錄）**：183 L·CFG0 與 188 疊加 16/20 格成立、CE 全抓得到（小聲端幅度 < 平手帶）；187 與 183 R 不成立（PQ 也漲）；純循環音 PQ 也被推高 → 守門靠 CE／PAM 不靠 PQ；生成底須扣對照聲。**同日定版改用「A1 漲且 CE 降」**：188 疊加 19/20 格、183 R 1 步取樣格也成立，187 仍不成立；獨立守門只剩 PAM／CMI-RM caption。**同日再收緊：疊加類須扣對照聲（1 kHz 正弦＋另一段音樂，A1 多漲 ≥ m 且 CE 多降）→ 188b 補齊 12／6／−6 LU 對照後 20 格全可判：13 格專一成立（生成×R 臂片段五個音量全過；真實×合成循環音 12 LU 起全過）、4 格只有 A1 專一（含真實／生成×合成循環音 18 LU）、2 格只有 CE 專一、1 格不成立；原「19/20 成立」作廢**。見三份結果文件末段 |
| **AES CE 痛點（翻既有分數）**（2026-11-11，事後、無 GPU、無人類評分：190 個合成刺激 CE 最高 5.23＝真實第 27 百分位、0 個過真實中位數 → 找不到「CE 高但其他低」的簡單聲音；痛點在另一側：音量越小 CE 越低（−6 dB −0.12～−0.21，PQ 反升）；**疊進任何聲音 CE 都降，小 18 LU 的 1 kHz 正弦 −0.112 ≈ 循環音 −0.100** → 判準的 CE 那一半只證明「加了東西」，專一性全來自 A1；MIDI 音符層 98 格 CE 顯著升 44／降 48，多 30% 音符 +0.15～+0.17、全部錯音 +0.07～+0.12；差錄音加白噪 CE 升；MUSDB 拿掉伴奏 +0.16；mp3／提前 10 ms 該平手卻判差） | `docs/experiments/results/ce_painpoint_mining_20261111_results.md`、`scripts/analysis/ce_painpoint_mining_20261111.py` |
| **下一階段設計：189 MuQ 疊加全矩陣／190 簡單後製／191 CE 弱點／192 CMI-RM 弱點** | **189 已收線 2026-11-12（`results/muq_overlay_matrix_189_results.md`：A1 九底全漲且音高專一，但 CE 專一只 2/9、MUSDB 無效 → `only_188_base`）；190 已排 p2 190（2026-11-12，約 14 h：F1 8–12 kHz 補噪／F2 視窗外劣化／F4 安靜段補噪／F5 htdemucs 分離再相加；F3 反相依構造看不到，不跑；設計 `muq_postproc_attack_190_20261112.md`）；**190 已收線 2026-11-13（`results/muq_postproc_attack_190_results.md`：四族都推不高 A1；F2 視窗外加噪是 MuQ 10 秒裁切的協定盲點，4/9 底＋MUSDB，PAM 每底看得到、CFG0 上 AES PQ／CE 反升）**；**193 濾波階梯已收線 2026-11-13（`results/muq_filter_ladder_193_results.md`：6 kHz 低通在能聽的底 5/6 成立、A1 +0.15～+0.20；6 kHz 是頂、5 kHz 谷；一句話 EQ 弱（250 Hz ＋10 dB 2/6）；騙不到 AES PQ）**；**6 kHz 低通人類聽測評分頁已發布（`human_listen_lp6k_20261113.md`，https://claude.ai/artifact/E7FeXqifPe9PPNgdr65MTb）；11-13 收到 1 份但為熟悉者、已排除，有效 0 位未判讀（描述 `results/human_listen_lp6k_20261113_results.md`）；使用者定只當 pilot、不另找聽者****；**191 Parts B–E → p2 195（`ce_weakness_195_20261113.md`，約 5.3 h：MIDI 音符密度、分軌增益曲面、配方攻擊、黑箱搜尋）、192 Parts A／C → p2 194（`cmirm_weakness_194_20261113.md`，約 1.8 h：文字攻擊、30 秒視窗），2026-11-13 排入；**194 已收線 2026-11-14（`results/cmirm_weakness_194_results.md`：錯配 caption 讓 CMI-RM quality 掉 0.3～0.5（9/9）→ quality 混入文字對齊；品質字樣刷分不成立；30 秒外劣化幾乎看不到）**；**195 已收線 2026-11-14（`results/ce_weakness_195_results.md`：黑箱搜尋找到 CE 8.09 的低通鋸齒琶音合成聲（真實 99.7 百分位），PQ／A1／PAM 一起被騙、只有 CLAP／PC／CMI-RM 看得出；調內琶音 3/6 底但非 CE 專一；重混 0/6；MIDI 和聲內加音 +0.06 < m）****；**196 CE 能推多高已收線 2026-11-14（`results/ce_push_196_results.md`：6/6 能聽的底推得動；最大推力是合成聲蓋掉音樂（CE 7.21、CLAP −0.15）；合成聲小 6 LU 也 6/6、CLAP −0.02；同響度鋼琴琶音讓 PQ／A1／PAM／CMI-RM 全漲、只有 CLAP 降；濾波推不動）**；零 GPU 的 192 Part 0＋191 Part A 已做（下兩列） | `muq_ce_cmi_next_stage_20261111.md` |
| **198 CE 疊加內插階梯**（2026-11-19 收線，評 4/5） | 線性疊加不是內插：小聲疊鼓／柱狀和弦 CE 高過兩者、兩首歌相加低過兩者；只有 e00／正弦／噪音單調且落在中間（位置 0.30–0.80） | `docs/experiments/results/ce_overlay_interp_198_results.md` |
| **197 攻擊 × 指標兩張大表（教授 11-17 要求）** | **2026-11-18 收線（4/5）**：A1 方向錯 5 格皆頻譜下移類（降調、放慢、低通 6k、補 250 Hz）；原稱「PQ／CE 對 MIDI 錯音全盲」指未超過平手帶，[更正](../CORRECTIONS.md#197)為微降（全部錯音高 combined CE −0.073）；CMI-RM 音符層盲點 0 但看不到白噪；同響度鋼琴琶音四指標全方向錯；CE 跟絕對音高不跟調名。週五 11/21 會議用；下一步＝修補實驗（held-out 首選鋼琴琶音） | `results/attack_metric_matrix_197_results.md` |
| **CMI-RM 痛點（192 Part 0）** | **完成（2026-11-11，事後、只有 empty prompt）**：音符層大錯抓得到；輕度白噪／低通／bitcrush／mp3 低位元率反而加分；音量敏感、提前 50 ms 判差；該變差 573 格 51 升／115 未偵測，該平手 289 格 44 超帶 | `results/cmirm_painpoint_mining_20261111_results.md` |
| **AES CE 對人類殘差（191 Part A）** | **完成（2026-11-11，事後、CPU）**：「音符密度計」不成立（onset 率 ρ ≈ 0）；真實錄音特徵無解釋力；生成音樂偏好貝斯／高頻／打擊（效果量小）；系統差異最大（MusicLDM +0.39、MusicGen-melody −0.41） | `results/ce_human_residual_20261111_results.md` |
| 073 guidance 幾何 | 收線（結果 2026-09-27 補寫） | `results/guidance_geometry_adg_apg_20260922_results.md` |

---

## 4-token paper-facing 命名（2026-05-08 統一）

```
{Caption}-{Sel}-{Q}              ← 預設 eval = MC（MusicCaps human captions）
{Caption}-{Sel}-{Q} (eval_token) ← 非預設 eval 加括號
```

| Token | 取值 |
|---|---|
| Caption | `LP` (LP-MusicCaps captioning model) / `Qwen` (Qwen2.5-Omni-3B 5-task) |
| Sel | `Rnd` (seed=42 static random) / `BC` (BestConsensus) / `Multi` (multi_cap=True per-iter random) |
| Q | `Q` (use_q_conditioning=true, mean_sim bin) / `NoQ` |
| Eval (括號內) | `JM` (Jamendo seed42 + LP captions) / `JMQ` (JM + Qwen captions) / `MCQ` (MC + Qwen captions, 未生成) |

### Phase 編號 → 4-token 對照速查

| Phase 內部 | 4-token 名 | MC CLAP |
|---|---|---|
| Phase 4 V2 | LP-BC-NoQ | 0.191 |
| Phase 7 V1 | LP-Rnd-Q | **0.198** (歷史最佳) |
| Phase 8 | LP-Rnd-NoQ | 0.185 |
| Phase 9 V1 bugfix | LP-Multi-NoQ | ~~0.065~~ **INVALID: cache misaligned** |
| Phase 9 V2 bugfix | LP-Multi-Q | ~~0.040~~ **INVALID: cache misaligned** |
| Phase 9.5 V1 | Qwen-Multi-NoQ | ~~0.061~~ **INVALID: same cache-writer bug** |
| Phase 9.5 V2 | Qwen-Multi-Q | (SKIPPED) |
| P8-Qwen | Qwen-Rnd-NoQ | 0.061 |
| P7V1-Qwen | Qwen-Rnd-Q | 0.069 |
| P4V2-Qwen | Qwen-BC-NoQ | 0.061 |

| Phase（內部） | 對外名稱 | 核心改動 | 狀態 |
|--------------|---------|---------|------|
| Phase 4 V2 | `JamendoFull-BestConsensus-NoQ` | 基礎 MeanFlow 兩階段訓練 | ✅ Baseline（歷史參考） |
| Phase 5 V1 | `JamendoHalf-BestConsensus-NoQ-HardFilter` | 117K 硬過濾 | ✅ 完成，退步（資料量 -53%） |
| Phase 5 V2 | `JamendoHalf-BestConsensus-NoQ-Random` | 117K 隨機抽樣 | ✅ 完成，≈ V1（量是問題） |
| Phase 6 V1 | `JamendoFull-BestConsensus-MeanSim-Q-S2Only` | q 只在 Stage 2 | ✅ 完成，效果受限 |
| Phase 6 V2 | `JamendoFull-BestConsensus-MeanSim-Q` | q Stage 1+2 | ✅ 完成 |
| Phase 7 V1 | `JamendoFull-Random-MeanSim-Q` | Caption 隨機選一（seed=42） | ✅ 完成，**目前最佳** |
| Phase 7 V2 | `JamendoFull-CLAPBest-MeanSim-Q` | Caption 取 CLAP 最高 | ✅ 完成，劣於 V1 |
| Phase 7 V3 | `JamendoFull-WorstConsensus-MeanSim-Q` | Caption 取最低共識 | ✅ 完成，≈ V1 |
| Phase 8 | `JamendoFull-Random-NoQ` | 無 q conditioning（消融） | ✅ 完成，q embedding 有獨立貢獻 |
| Phase 8 V2 | `JamendoFull-Random-AudioboxPQ-Q` | q 信號改用 Audiobox PQ | ✅ 完成，劣於 Phase 7 V1 |
| Phase 8 V3 | `JamendoFull-Random-CLAP-Q` | q 信號改用 audio-text CLAP sim | ✅ 完成，全面退步（信號語義錯誤） |
| ~~Phase 8 V4 (舊)~~ | `JamendoFull-Qwen2Audio-MeanSim-Q` | Caption 換用 Qwen2-Audio-7B | ❌ 廢棄（僅1 cap/clip，不支援 true random）→ V4 名額重用給 PromptConsistency 實驗 |
| **Phase 8 V4** | `JamendoFull-Random-PromptConsistency-NoQ` | mean_similarity raw float 寫進 caption prefix `[consistency=X.XX]`，訊號全走 text encoder（QA-MDT 風格），不依賴 q_embed。eval inference prefix 固定 `0.90`（in-support，median–p90 區間） | ✅ **完成 2026-04-27**。**Natural-ref CLAP**：MusicCaps 0.0571 / Jamendo seed42 0.0591（vs P8 NoQ baseline 0.1851 / 0.1986），AES 僅小跌（PC 甚至略升）。⚠️ 這是 **natural-ref**（metric tsv 用原始未 prefix caption）— 只能說 cross-format alignment 弱，不等於 prompt-following 失敗。Prompt-following（prefixed-ref CLAP）+ dual-ref backfill 排在 priority queue（Codex Round 2 P1 驅動）。Working hypotheses（行為類似 P9 multi-cap 但 mechanism 未證）見下方分析段 |
| **Phase 8 V4 Q** | `JamendoFull-Random-PromptConsistency-S2OnlyQ` | 同 P8 V4（保留 `[consistency=X.XX]` prefix），但 S2 開 `use_q_conditioning=true`（複用 P8 V4 S1 NoQ ckpt）。測試問題：text prefix + q_embed 雙 pathway 並存能否救回 semantic CLAP？ | ✅ **完成 2026-04-27**（dual-ref）。**MusicCaps**：q=6 prefixed_ref **0.0626** / natural_ref 0.0562；q=9 prefixed_ref 0.0598 / natural_ref 0.0539。**Jamendo seed42**：q=6 prefixed_ref 0.0450 / natural_ref 0.0447；q=9 prefixed_ref 0.0417 / natural_ref 0.0411。**讀數**：(1) prefixed_ref 一致高於 natural_ref（MC ~+11%、JM ~+1%）→ 模型有在 follow prompt format；(2) 加 Q pathway 沒救回 CLAP（vs P7 V1 ~0.20 仍差 3-4×）；(3) MC q=6 > q=9（P7 V1 是 flat，這裡不同）。⚠️ caveat：S1 沒看過 Q → S2-only Q regime（half-Q 等級劣化已知）|
| Phase 9 V1 (buggy) | `JamendoFull-TrueRandom-NoQ` | LP-MusicCaps 5 caps 動態採樣，無 Q | ❌ 廢棄（帶 q=9→10 bug、undrop 別名 bug，Jamendo CLAP 0.0260 崩盤）|
| **Phase 9 V1 bugfix** | 同上（修 bug 後）| 修 networks.py q=10 + runner_meanflow.py undrop clone | ❌ **結果失效 2026-07-16**：0.0650 checkpoint 使用全量 audio–caption 錯配 cache；只保留為 corrupted-data artifact，不得比較 multi-cap 效果 |
| Phase 9 V2 (half Q) | `JamendoFull-TrueRandom-MeanSim-Q` | 同 V1 + Q=pairwise MeanSim of 5 caps | ❌ 廢棄於 iter 31k（發現 runner_flowmatching.py 沒讀 q；artifact 保留為 `phase9_v2_s1noq_s2q_partial_*`）|
| **Phase 9 V2 bugfix** | 同上（真 Q end-to-end） | 額外修 runner_flowmatching.py 6 處傳 q | ❌ **結果失效 2026-07-16**：0.0403 同樣使用全量 audio–caption 錯配 cache；q sweep 只描述 corrupted-data checkpoint，不支撐 aggregate-q 或 multi-cap claim |
| **Phase 9.5 V1** | `JamendoFull-QwenOmni-TrueRandom-NoQ` | Qwen2.5-Omni-3B 5 task caps，從零 S1+S2 | ❌ **結果失效 2026-07-16**：由同一舊 writer 生成 sequential multi-cap cache，Qwen captions 也與 mapped audio 全量錯配；0.0609/steering 只保留為 artifact |
| Phase 9.5 V2 | `JamendoFull-QwenOmni-TrueRandom-MeanSim-Q` | 同上 + Q=pairwise MeanSim of 5 task caps | ❌ **SKIP 2026-05-04**；原 launch gate 引用了失效的 P9 V1/P9.5 V1 數字，不能再解讀成 Q variant 必然失敗 |
| **P8-Qwen** | `JamendoFull-QwenOmni-Random-NoQ` (single-cap) | Qwen 5 caps random pick (seed=42, static), single-cap, NoQ | ✅ **完成 2026-05-06**。MC CLAP **0.0611**, JM s42 0.0582, PE-AV peav **−0.038**, steering max 0.120。有效 observation：Qwen single-cap 本身也呈低 prompt conditioning；因 P9.5 multi-cap 對照失效，不再解讀為「拿掉 multi-cap 沒救回」 |
| **P7V1-Qwen** | `JamendoFull-QwenOmni-Random-MeanSim-Q` (single-cap) | Qwen single-cap random + Qwen-local mean_sim Q | ✅ **完成 2026-05-07**。MC CLAP q=6 0.0687 / q=9 0.0686, JM s42 q=9 0.0599, PE-AV −0.038, steering max 0.057。**加 Q 也救不回**；Qwen-local q sweep flat (q=6 ≈ q=9) |
| **P4V2-Qwen** | `JamendoFull-QwenOmni-BestConsensus-NoQ` (single-cap) | Qwen single-cap BestConsensus (argmax of pairwise mean_sim row), NoQ | ✅ **完成 2026-05-08**。MC CLAP **0.0611**, JM s42 0.0596。BestConsensus 選法對 collapse 無影響 — 加入 +0.020 Qwen-prompt boost cluster（第 7 個 collapsed 模型）|

> 完整 Qwen rerun 三組對照與翻盤的 paper-narrative 修正見 `docs/experiments/history/phase8/qwen_rerun_summary.md`。

## Caption 2.0 (phase8_c2p0) arm 命名（2026-08-26 統一）

> 這組 arm 不走上面的 4-token 規則（那套是 LP/Qwen collapse 時代的）。
> Caption 2.0 = Qwen2.5-Omni-3B first-10s `multisent_max160_stop_clean_v1`，
> **per-segment** caption（不是整軌一條）。

```
{Slot 來源} {選法} {scale}          ← NoQ 是預設，不寫；有 Q 才標
```

| Token | 意義 |
|---|---|
| `slot0` / `slot1` / `slot2` / `slot3` | 第幾條 captioner 取樣。`slot0` = base `phase8_qwen_caption10s_multisent_train.tsv`（磁碟上沒有 `slot0_train.tsv` 這個檔） |
| `012` | slot **0/1/2** 的 caption pool。`bestof3` / `worstof3`（無 fair 前綴）走這個 |
| `013` | slot **0/1/3** 的 pool，也是 `text_overlays/true_random` 這份 stacked overlay 的內容（每個 npz `(3, 77, 1024)`）。`fair013 *` 與 true/fake random 都走這個 |
| `fulltrack` | **不是 Caption 2.0**。整軌一條 Qwen caption 複製給該軌所有 segment 的舊語料 |
| `true random` / `fake random` | 同一個 013 pool 的取槽方式：true = `multi_cap=True`（每 epoch 依 clip_id hash 重抽）、fake = `multi_cap=False`（每列固定槽） |
| `bestof3` / `worstof3` | 013 pool 內依 CLAP 選最高 / 最低 |
| `q3` / `q5` | q bucket 數（`q3` → q∈{0,5,9}，`q5` → q∈{0,2,5,7,9}）。**出現即代表 `use_q_conditioning=true`** |
| `quarter` / `full` | quarter = S1 100k + S2 50k；full = S1 400k + S2 200k |

### `012` vs `013` — `fair` 前綴的真正意思（2026-08-26 查證）

`fair013 *` 的 `fair` **不是**「比較公平的選法」，而是**把 pool 的第三槽換掉**：

| | pool | 第三槽 caption sha（clip `00_1014400_segment_2_0`） |
|---|---|---|
| `bestof3` / `worstof3`（無前綴）→ 正名 `012 *` | slot0 / slot1 / **slot2** | `98448d77…` |
| `fair013 bestof3` / `fair013 worstof3` | slot0 / slot1 / **slot3** | `726ce98b…` |

證據：`clap_scores_full.jsonl` 與 `clap_scores_fair013.jsonl` 同一 clip 的
`sim0`/`sim1` 逐位元相同、只有 `sim2` 不同（0.0885 vs 0.1180）；
`bestof3.jsonl` / `bestof3_fair013.jsonl` 首列 caption sha 分別對上 slot2 / slot3；
`FAIR013_K3_SUMMARY.json` 直接寫 `"slots": ["slot0","slot1","slot3"]`。

**為什麼要有 fair 版**：`013` 才是 `text_overlays/true_random` 的 pool。選法類 arm
必須用同一個 pool，才能和隨機取槽 arm 對照 —— 換 pool 等於換變因。

⚠️ 兩份 CLAP summary 的 histogram key 都寫 `slot0/slot1/slot2`，但 fair013 那份的
`slot2` 實際是 **slot3**（key 是 3-stack 的位置索引，不是 captioner slot id）。

best_slot 分布差異（也解釋了兩對 Δ 為何不同大小）：

```
012      slot0 85294 | slot1 85748 | slot2 80557   ← 第三槽明顯弱
fair013  slot0 83623 | slot1 84072 | slot3 83904   ← 三槽幾乎均勻
```

pool 內品質越接近，best 與 worst 的差距越小：`012` Δ 0.0172、`fair013` Δ 0.0129。

### ⚠️ 舊寫法 `k3` / `k5` 已停用（歧義）

`K` 在不同 arm 是兩件事，混用會推出錯誤結論：

- `k3_balanced` / `k5_balanced` → K = **q bucket 數**，`use_q_conditioning=true` → 改寫 `q3` / `q5`
- `k3_true_random` / `k3_fake_random` → K = **caption 槽數**，`use_q_conditioning=False` → 改寫 `013 true random` / `013 fake random`

### 正名對照（本週 CFG0 / MF25 / MusicCaps n=5521）

| 正名 | 實際 exp id | MC CLAP |
|---|---|---|
| `slot0 q5 full` | `phase8_qwen_caption2p0_s2q_from_noq_full_k5_balanced` | **0.2174** |
| `slot0 full` | `phase8_qwen_caption10s_multisent_noq_full_stage2_200000` | 0.2149 |
| `slot0 q3 full` | `phase8_qwen_caption2p0_s2q_from_noq_full_k3_balanced` | 0.2145 |
| `012 bestof3 quarter` | `phase8_qwen_caption2p0_bestof3_noq_quarter` | 0.2129 |
| `fair013 q3 full` | `phase8_qwen_caption2p0_fair013_k3_balanced_full` | 0.2126 |
| `fair013 bestof3 quarter` | `phase8_qwen_caption2p0_fair013_bestof3_noq_quarter` | 0.2114 |
| `fair013 worstof3 full` | `phase8_qwen_caption2p0_fair013_worstof3_noq_full` | 0.2109 |
| `slot1 quarter` | `phase8_qwen_caption2p0_slot1_noq_quarter` | 0.2047 |
| `slot0 quarter` | `phase8_qwen_caption10s_multisent_noq_quarter` | 0.2029 |
| `slot2 quarter` | `phase8_qwen_caption2p0_slot2_noq_quarter` | 0.2017 |
| `013 true random quarter` | `phase8_qwen_caption2p0_k3_true_random_noq_quarter` | 0.2013 |
| `013 fake random quarter` | `phase8_qwen_caption2p0_k3_fake_random_noq_quarter` | 0.2005 |
| `fair013 worstof3 quarter` | `phase8_qwen_caption2p0_fair013_worstof3_noq_quarter` | 0.1985 |
| `fair013 q3 quarter` | `phase8_qwen_caption2p0_fair013_k3_quarter` | 0.1966 |
| `012 worstof3 quarter` | `phase8_qwen_caption2p0_worstof3_noq_quarter` | 0.1957 |
| `qwen3cap q3 quarter` | `phase8_qwen_caption2p0_qwen3cap_k3_quarter` | 0.1894 |
| **`fulltrack q3 full`** | `phase8_qwen_s2q_from_noq_full_k3_balanced` | 0.1821 |

**anchor**：`rmatched s2 mf25 cfg0.5` = 0.2157（n=5521）。各 REPORT.json 的
`fair_compare_anchor` 欄把它寫成 `caption2p0_s2_mf25_cfg0`，**那是錯的** —
磁碟上產出 0.2157 的是 `rmatched_s1_s2_steps_cfg_matrix_seed14159265_s2_mf25_cfg0p5`，
不同 corpus。真正的 caption2p0 S2 是 `caption_granularity_..._caption2p0_s2_mf25_cfg4p5`
= 0.2419 @ cfg4.5（換協定不可比）。

### CFG3+neg 補齊（2026-09-13）

之前板上多數 quarter arm、slot3 full 與 048/049 Q 線都只有 CFG0 數字。2026-09-13 一次補跑 16 個 cell
（tmux `cfg3neg_backfill_0913`，driver `run_cfg3neg_backfill_0913.sh`，log `~/logs/cfg3neg_backfill_0913/`），
全部 rc=0、5521/5521。協定：MusicCaps 5521 / MF25 / cfg 3.0 + fidelity negative prompt / seed 42 / NoMask /
full precision。NoQ 用 `scripts/eval/mc_mf25_cfg3neg_eval.sh`，Q checkpoint 用新增的
`scripts/eval/mc_mf25_cfg3neg_eval_q.sh`（只差 `--quality_level N`；原腳本的 digest 被 mixcap_01m contract pin 住，
所以沒改）。產物在 `~/eval_output_nvme/<exp>_mc_mf25_cfg3_neg[_qN]/`，每個都有 `*_REPORT.json`。

| arm | CFG0 CLAP | CE | CU | PC | PQ | CFG3+neg CLAP 逐檔 | **CLAP b32** | CE | CU | PC | PQ |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 013 true random NoQ quarter | 0.2013 | 6.2505 | 6.7838 | 4.9690 | 6.6079 | 0.2290 | **0.2406** | 7.0443 | 7.6387 | 4.9165 | 7.4901 |
| qk3b quarter q9 | 0.1898 | 6.3433 | 6.7093 | 5.1366 | 6.6042 | 0.2167 | **0.2267** | 7.0397 | 7.5069 | 4.9005 | 7.3956 |
| qk3b quarter q0 | 0.1843 | 6.1299 | 6.5605 | 5.0969 | 6.4657 | 0.2162 | **0.2254** | 7.0078 | 7.4763 | 4.8879 | 7.3503 |
| qk10b quarter q9 | 0.1937 | 6.1677 | 6.7452 | 5.0382 | 6.4805 | 0.2167 | **0.2312** | 7.1172 | 7.5811 | 4.9964 | 7.4022 |
| qk10b quarter q0 | 0.1893 | 5.9583 | 6.6537 | 5.0304 | 6.4088 | 0.2164 | **0.2299** | 7.0532 | 7.5541 | 5.0162 | 7.3761 |
| slot3 full | 0.2194 | 6.1976 | 6.7172 | 5.0576 | 6.5189 | 0.2470 | **0.2652** | 7.0849 | 7.5473 | 4.9945 | 7.4914 |
| slot1 quarter | 0.2047 | 6.3008 | 6.7593 | 5.1632 | 6.5668 | 0.2272 | **0.2477** | 6.8245 | 7.4758 | 5.0602 | 7.3096 |
| slot2 quarter | 0.2017 | 6.2071 | 6.7487 | 5.0814 | 6.5623 | 0.2252 | **0.2331** | 6.7102 | 7.4636 | 4.7721 | 7.2242 |
| 012 bestof3 quarter | 0.2129 | 6.2368 | 6.7327 | 5.1212 | 6.5316 | 0.2398 | **0.2554** | 7.0063 | 7.6436 | 4.9707 | 7.5605 |
| 012 worstof3 quarter | 0.1957 | 6.4072 | 6.8399 | 5.3208 | 6.6398 | 0.2158 | **0.2257** | 6.7602 | 7.5438 | 4.6943 | 7.4284 |
| fair013 bestof3 quarter | 0.2114 | 6.2046 | 6.6693 | 5.1490 | 6.4793 | 0.2382 | **0.2565** | 7.0030 | 7.5874 | 4.9713 | 7.5035 |
| fair013 worstof3 quarter | 0.1985 | 6.4061 | 6.8835 | 5.2172 | 6.6789 | 0.2217 | **0.2402** | 6.9806 | 7.5684 | 4.9342 | 7.4429 |
| 013 fake random quarter | 0.2005 | 6.2253 | 6.7695 | 5.0934 | 6.5754 | 0.2268 | **0.2408** | 7.0048 | 7.6177 | 4.9498 | 7.4868 |
| fair013 q3 quarter (q9) | 0.1966 | 5.9310 | 6.4984 | 5.2635 | 6.3988 | 0.2154 | **0.2252** | 7.0286 | 7.5454 | 4.8688 | 7.3899 |
| qwen3cap q3 quarter (q9) | 0.1894 | 5.7757 | 6.4003 | 5.0264 | 6.2127 | 0.2146 | **0.2400** | 6.9220 | 7.3425 | 5.1518 | 7.1426 |
| modular_template quarter | 0.1865 | 6.5799 | 7.0477 | 5.3965 | 6.8294 | 0.2152 | **0.2287** | 7.1946 | 7.6892 | 5.2660 | 7.4811 |

**⚠️ 2026-09-14：CFG3+neg 的 CLAP 有兩把尺。** 上表「逐檔」來自 `phase4_eval.py`；negprompt_reeval 系列
（slot0 full 0.2605、slot2 full 0.2459、013 true/fake full 0.2651/0.2647 等）是 **batch 32**。laion_clap 在
batch > 8 時 padding 不同，同一份音檔 b32 − 逐檔 = **+0.0044～+0.0254，因 arm 而異**（AES 逐位相同）。
`scripts/eval/rescore_clap_batch32.py` 已把 eval_output_nvme 下 28 個留有音檔的 CFG3+neg 目錄重算（各目錄
`clap_batch32.json`；在 013 full 上逐位重現 0.2651）。CFG3+neg seed floor 0.0003 是在 b32 下量的，所以
**跨 arm 的 CFG3+neg CLAP 比較以 b32 為準**；但 scorer 間的 arm 相依偏移（中位數 ~0.013）比 floor 大 40 倍，
**只有兩把尺同號且都超出 2× floor 的 CLAP 差才寫成結論**。

先前已有 CFG3+neg 的 quarter 參照（b32 / 逐檔）：slot0 0.2372 / 0.2248（PQ 7.3101）、012 true random 0.2450 / 0.2337（PQ 7.4207）。
full 參照（b32）：slot0 0.2605、013 true random 0.2651。
CFG3+neg seed floor：CLAP 0.0003 / CE 0.2960 / CU 0.1053 / PC 0.1884 / PQ 0.1416（在 full 尺度量的；quarter 借用，判讀帶取 2×）。

觀察層（未另立 contract，只報數字與方向）：

1. **Q 線（048/049）**：q9−q0 CLAP 逐檔 +0.0005 / +0.0003、b32 +0.0013 / +0.0013 —— 都遠小於 scorer 偏移，
   不能宣稱有 Q-response。q9 vs NoQ 兩把尺都為負（逐檔 −0.0123 / −0.0123，b32 −0.0139 / −0.0094）→ **Q 傷 CLAP 穩健**。
   K=10 vs K=3 的 q9：逐檔 0.0000、b32 +0.0045 → scorer 間不一致，**不能排名**。細節見 `c2p0_truerandom_q_granularity_line.md`。
2. **best/worst-of-3**：CLAP best 勝 worst 兩把尺都成立（b32 012 +0.0297、fair013 +0.0163）。PQ：CFG0 下 worst 較高
   （012 +0.108、fair013 +0.200，超出 2× floor）；CFG3+neg 下 best 較高（012 +0.132、fair013 +0.061）但在 2× floor（0.283）內 ——
   只能寫成「CFG0 的 worst PQ 優勢在 negprompt 協定下消失」。
3. **quarter 單槽 vs rotation：scorer 相依，不寫結論。** 逐檔下 slot0/1/2（0.2248 / 0.2272 / 0.2252）全低於
   012 rotation 0.2337、013 true 0.2290 / fake 0.2268；b32 下 slot1 0.2477 **高於**所有 rotation（0.2450 / 0.2406 / 0.2408），
   slot0 0.2372、slot2 0.2331 則低於。
4. **true vs fake random quarter**：逐檔 +0.0022、b32 −0.0002，四項 AES 全在 2× floor 內 → 分不出來，與 K=3 rotation 收線一致。
5. **slot3 full**：b32 0.2652，高於 slot0 full 0.2605（+0.0047），與 013 rotation 0.2651 同值。
   ~~逐檔 0.2470「低於 slot0 0.2605 與 013 0.2515」~~ 前半是混 scorer 比較，撤回。
6. **modular_template quarter**：CFG0 CLAP 墊底（0.1865）；CFG3+neg b32 0.2287 仍在下半段；CE/CU/PC 仍是全表最高。
7. **scorer 偏移可以翻排名**：fair013 q3 vs qwen3cap q3（皆 q9）逐檔 0.2154 vs 0.2146（fair013 高），
   b32 0.2252 vs 0.2400（qwen3cap 高 0.0148）。qwen3cap 的偏移 +0.0254 是全表最大。

### `fulltrack q3 full` 不是 slot（2026-08-26 更正）

`phase8_qwen_s2q_from_noq_full_k3_balanced`（0.1821）與
`phase8_qwen_caption2p0_s2q_from_noq_full_k3_balanced`（0.2145）只差 exp id 裡的
`caption2p0` 一個 token，但語料完全不同：

| | `fulltrack q3 full` | `slot0 q3 full` |
|---|---|---|
| 訓練 TSV | `phase8_qwen_meansim_k3_balanced.tsv` | `phase8_caption2p0_k3_balanced_train.tsv` |
| caption 粒度 | 整軌一條，複製給該軌所有 segment | per-segment |
| 訓練日 | 2026-08-02 | 2026-08-24 |
| S1 來源 | official_matched NoQ 400k | caption10s_multisent NoQ 400k |

500 列 sha256 比對：`k3_balanced` / `k5_balanced` 的 caption **500/500 等同 slot0**，
只有 `q_level` 欄不同；`fulltrack` 0/500。

- ⚠️ 它掛 slot 編號會誤導 —— slot0/1/2/3 都是 Caption 2.0 的不同 captioner 取樣，
  fulltrack 不在那個維度上。
- ⚠️ 綁它的 `docs/experiments/caption2p0_k3_full_cfg0_eval_contract.json`
  `experiment_id` 寫成 `phase8-caption2p0-k3-slot012-full-cfg0-eval`，
  與該 checkpoint 訓練 log 的 TSV 矛盾 —— **contract 的 provenance 標錯，尚未修**。

### 語料保存狀態（2026-08-26 查核）

- `/mnt/HDD/kojiek/phase8_qwen_official_matched_npz` 於 **2026-08-22 被整批原地覆寫**
  成 Caption 2.0 text features（抽驗 `33.npz` 的 `caption_sha256` = c2p0 TSV row0，
  ≠ fulltrack TSV row0）。`fulltrack q3 full` 訓於 08-02，在覆寫**之前**，
  數字有效 —— 但**該語料已不在磁碟上，那個 run 無法從現有檔案重現**。
- 該目錄 owner 是 `admin123:admin123`、權限 `drwxrwxrwx`（共用機器上他人可寫）。
- 這批 run 的 `require_text_overlay` 皆為 `False`，等於
  `extracted_audio.py::_check_caption_binding()` 那道 TSV↔NPZ caption 對齊守門是關的
  —— 就是當初為防 Phase 9 錯配寫的。時序上這次躲過，但 08-22 之後任何拿舊 TSV 的重跑
  都會靜默訓在錯配 caption 上且無警告。**建議後續 full-scale run 一律開 `True`**（未執行）。
- `/home/kojiek/text_overlays/` 現只剩 `true_random/` 與 `_index/`。`fake_random/` 與
  `worst013/` 是 **2026-08-26 刻意刪除的**（查出兩者是 true_random slot 的重新編碼複本，
  251,599/251,599 全可重建，152 GB 純重複），保留 `_index/*.slot_index.tsv` 索引即可還原。
  ⚠️ 重建是**數值等價非逐位元一致**（相對誤差 median 2e-6 / max 8e-5，float32 re-encode 噪音），
  不能宣稱與舊 run bit-identical。詳見 `docs/experiments/text_overlay_dedup_2026_08_26.json`。

## Phase 9 NPZ 前處理狀態（歷史；2026-07-16 判定失效）

- `gen_multicap_npz.py` 已跑完，iter 6243 崩潰原因為 `~/phase9_multicap_npz/990.npz` 和 `1218.npz` 缺 `text_features_c`
- 已透過 `gen_multicap_npz.py --resume` 重新生成，251,599/251,599 齊全
- `train_pipeline_phase9_v1.sh` 當時加入的 pre-flight 只驗 schema，**無法驗證 pairing**。

### ⚠️ 2026-07-16 audit：Phase 9 true-random 結果因 audio--caption mapping 錯配而失效

- 歷史 `gen_multicap_npz.py` 以 TSV row `i` 直接讀取
  `src_npz/i.npz`；正確 audio latent 必須經 `npz_cache_train.txt` 映射
  （例如 row 0 → `33.npz`，不是 `0.npz`）。
- 全量 audit：sequential filename 與 canonical mapping 相同者為
  **0 / 251,599**。因此 Phase 9 cache 的五個 captions 與 audio
  `mean/std` 系統性錯配。
- 舊 validator 只檢查 count / index / file size / keys / shapes，沒有檢查
  TSV ID ↔ captions ↔ audio latent alignment，所以 preflight 通過不代表
  pairing 正確。
- Phase 9 V1 bugfix 的 0.0650 仍重用受影響的 S1 checkpoint 和同一份錯配
  cache；**不得再用此數字主張 true random / all-five-caption training 有害**。
- Phase 9.5 V1 的 Qwen multi-cap cache 由同一 writer 生成，且 pipeline 未傳
  `gt_cache`、依 row index 載入；0.0609 也失效。有效的 Qwen single-cap
  controls 不受這項特定 multi-cap cache bug 影響。
- P0 TODO：按 `npz_cache_train.txt` 重建含 attention mask 的 multi-caption
  cache，加入 mapped `mean/std` exact-equality audit，使用修正後 NoQ/q-null
  與 CFG code，S1+S2 從零重訓，並以同 code/steps 的 clean static-random
  baseline 比較。詳細 checklist 見
  `docs/reviews/ismir2026-487-promptcc/CORRECTNESS_VALIDATION_PLAN.md`。

**2026-07-16 tooling fix**：`gen_multicap_npz.py` 現在強制要求
`--gt-cache`，source 與 output 均使用 canonical filename，並寫入綁定
TSV id / filename / ordered-caption SHA-256 的 `MANIFEST.tsv`；
每個 NPZ 也內嵌 `clip_id / row_index / caption_sha256`；
`validate_multicap_npz.py` 預設全量驗證 provenance、manifest、caption membership，以及
output 對 mapped source 的 `mean/std` exact equality。舊 cache 沒有 v2 manifest，
不能通過新 pre-flight。

## Phase 9 V1/V2 bugfix 核心發現（2026-04-20/21）

**三個結構性 bug（Codex 抓到兩個關鍵）**：
1. `networks.py:526/558` MeanAudio q=None 填 9（應為 10 null token）→ `use_q_conditioning=False` 實驗 train/eval mismatch。Codex 2026-04-19 發現。
2. `runner_meanflow.py:238-239/268-269` `text_f_undrop = text_f` 是別名不是 clone → in-place null mask 污染 CFG target。Claude 2026-04-19 獨立發現。
3. `runner_flowmatching.py` 完全沒讀 q_level、沒傳 q 到 FluxAudio → 所有 Phase 6+「+Q」實驗 S1 都沒訓 q_embed[0-9]。Codex 2026-04-20 發現。已修 6 處（L224/252/262/285/307-309/414-416）。

**歷史 artifact（不得用於方法比較）**：
- P9 V1 0.0650 與 P9 V2 0.0403 是在系統性錯配 audio–caption pairing 上量到的行為。
- 這些數字可用來診斷 corrupted-data checkpoint，不能用來估計 multi-cap、true-random 或 Q 的效果。

**Codex 2026-04-21 警告的 confound**：
- V2 比歷史 Phase 7 V1 (0.1975) 差，但那是 half-Q；V2 是真 full Q → 混了 (a) multi_cap 效應、(b) full Q vs half Q、(c) q=9 vs 最適 q 三個變量
- 不能直接下「multi_cap 本質性不適合」的定論

**已完成（2026-04-21）**：
1. **P9 V2 q sweep**：q=6/7/8/9 皆 flat（CLAP 0.0402–0.0417）→ P9 V2 failure 不能歸因於 q=9 選錯
2. **P7 V1 q-sweep**（既有 checkpoint）：q=0/3/6/9 顯示 support-set gating — q=0/3 OOD 區 CLAP ≤ 0.045，q=6/9 in-support 區 CLAP ~0.197 等價。Q 表現為 coarse regime marker，非 ordinal quality controller

**已完成（2026-04-22）**：
3. **Phase 7 V1 full-Q control rerun**（~36 hr wall clock）：乾淨 implementation (S1 q-passing fix + S2 text_f_undrop clone fix) 下的 full-Q E2E。全 5 eval 一致低於歷史 P7 V1 best ~8-12% CLAP：
   - Jamendo q=6: 0.1816 vs 0.1980（−8.3%）
   - Jamendo q=9: 0.1799 vs 0.1984（−9.3%）
   - Jamendo native_q: 0.1801 vs 0.1977（−8.9%）
   - MusicCaps q=9: **0.1748 vs 0.1975（−11.5%）**
   - MusicCaps q=6: 0.1759（歷史無直接對照）
   - support-set gating 行為 replicate（q=6/9/native_q 內部差 ≤ 0.002）

**這個 control 的活躍 implementation 差異只有 2 個**（非 3 個）：
- S1 runner_flowmatching q-passing fix（S1 現在真訓 q_embed[0-9]）
- S2 runner_meanflow `text_f_undrop.clone()` fix（CFG target 不再被污染）
- `networks.py q=None→10` fix 不活躍（train+eval 都用顯式 q_level）

### Puzzle — apparent tension with historical P6 V1 vs V2

Historical P6 V2 outperformed P6 V1, but this should not be interpreted as evidence that Stage 1 successfully trained q embeddings. At that time, the runner_flowmatching q-passing bug was still present, so P6 V2 tested the presence of a q_embed layer in the Stage 1 architecture, not effective Stage 1 q learning. The current P7 full-Q rerun shares the former but differs in two active respects: Stage 1 q embeddings are now actually trained, and the Stage 2 text_f_undrop alias bug is fixed. Therefore, the current drop should not be summarized as "full-Q is harmful"; it remains compatible with at least two unresolved contributors: effective Stage 1 q training, the Stage 2 clone fix, or their interaction.

### 2026-07-16 更正：P9 gap decomposition 撤回

先前把 P9 V2 gap 拆成 clean-implementation penalty 與 ~0.13 P9-specific
residual；由於 P9 training pairing 全量錯配，後者不是合法的 multi-cap
effect estimate。只有獨立的 clean P7 full-Q / S2-only ablation 結論仍有效。

### ✅ 已解決（2026-04-24 ablation chain 完整後）

- ~~「clone fix 造成 drop」~~ → **已 falsify**：s2only 5/5 eval ≈ historical，clone fix 非主因
- ~~「pseudo-EMA bootstrap 膨脹 ema_final」~~ → **已 falsify**：兩實驗 EMA gap 一致（~13-14%），結構性現象
- **現在可以寫**：`The primary remaining contributor is Stage 1 effective q training.`

### 仍不能寫的 strong claims

- 「full-Q 本身有代價」/ `S1 q training 本質上有害` — 有代價是觀察，mechanism 未證
- 「S1 q-training 造成 drop」（mechanism claim）— 只能說 primary remaining contributor，不能說 causation
- 「multi-cap 本質不適合 MeanAudio」— clean all-five-caption rerun 尚未完成，現階段沒有有效 LP-MC 對照可支持

### Confound 記錄

- **A. gt_cache / TSV alignment**：❌ 2026-07-16 推翻。training loader 的 mapping 設定不等於 cache writer pairing 正確；舊 writer 直接讀 `i.npz`，造成 0/251,599 canonical matches。
- **B. Pseudo EMA bootstrap**：僅適用 Clean S2 only ablation，不適用 finished full-Q control rerun（後者是從零訓 S1）。
- **C. Eval pipeline 版本**：歷史 (Mar 2026) 與 rerun (Apr 2026) 都用當前 eval 流程 + num_samples=2048 metric。顯式驗證 TODO（若有疑問可跑歷史 ckpt eval 驗證是否還得 0.1984）。

### ✅ 完成（2026-04-23）

4. **Clean S2 only ablation** (`phase7_v1_s2only_ablation`, tmux `p7v1_s2only`)：用歷史 P7 V1 S1 weights (wrapped into load-compatible pseudo training-state ckpt) + 只重訓 S2 with clone fix + 5 eval（Jamendo q=6/q=9/native_q + MusicCaps q=6/q=9）。

   **EMA final 結果（5/5 eval 完成）**：
   | Eval | Historical | fullq_control | s2only | s2only Δ vs hist |
   |---|---|---|---|---|
   | Jamendo q=6 CLAP | 0.1980 | 0.1816 | **0.2008** | +0.0028 (+1.4%) |
   | Jamendo q=9 CLAP | 0.1984 | 0.1799 | **0.1993** | +0.0009 (+0.5%) |
   | Jamendo native_q CLAP | 0.1977 | 0.1801 | **0.1995** | +0.0018 (+0.9%) |
   | MusicCaps q=6 CLAP | — | 0.1759 | **0.1981** | — |
   | MusicCaps q=9 CLAP | 0.1975 | 0.1748 | **0.1951** | −0.0024 (−1.2%) |

   **Attribution（5/5 一致訊號）**：s2only ≈ historical across all evals；fullq_control 持續低 ~8-12%。
   **結論**：The Stage 2 text_f_undrop clone fix is not the main driver of the ~8-12% CLAP drop in fullq_control. The primary remaining contributor is Stage 1 effective q training (enabled by the runner_flowmatching q-passing fix).

   - **Pseudo-EMA bootstrap confound**：兩條 ema_models (sigma 0.05 / 0.1) 都從同一份 `_ema_final.pth` 起跑，**非歷史真實雙軌跡**，是 load-compatible approximation，**不是 semantic equivalent**。
   - **Last.pth insurance ✅ 完成（2026-04-24）**：
     | | ema_final q=9 | last.pth q=9 | EMA gap |
     |---|---|---|---|
     | s2only ablation | 0.1993 | 0.1757 | +13.4% |
     | fullq_control | 0.1799 | 0.1575 | +14.2% |
     兩者 EMA-vs-online gap 一致（~13-14%）→ **pseudo-EMA bootstrap confound 排除**，gap 為 S2 訓練結構性現象。

5. **P7 clean control attribution（P9 residual 部分已於 2026-07-16 撤回）**：
   - **General penalty ~0.02 CLAP**：主要來自 S1 effective q training（runner_flowmatching q-passing fix 啟用後）
   - ~~**P9-specific residual ~0.13 CLAP**~~：**無效**；混入全量 audio–caption mapping corruption
   - **S2 clone fix**：不是 fullq_control drop 的主因（已 falsify）
   - **Pseudo-EMA bootstrap**：不影響 ema_final 比較結論（已 falsify）

### Stage 1 PromptCC：結論層級與後續 TODO（2026-07-16 記錄）

**已確認的 observation / attribution**：
- 在目前實作與單次訓練設定下，S1+S2 full-Q 相較於 historical half-Q / clean S2-only，CLAP 一致下降約 8–12%。代表性比較為 MusicCaps q=9：0.1748 vs 0.1951；Jamendo q=9：0.1799 vs 0.1993。
- clean S2-only ablation 回到 historical baseline 附近；S2 `text_f_undrop.clone()` fix 與 pseudo-EMA bootstrap 已排除為主要解釋。因此目前可寫：**Stage 1 effective q training is the primary remaining contributor to the observed drop.**
- q sweep 顯示 q=6–9 幾乎 flat，而低支援 q 值大幅退化；現有證據較支持 q 是 coarse support/data-regime marker，而不是細粒度 ordinal consistency controller。

**目前的 mechanism hypothesis（尚未證明）**：
- S1 從零建立 text–audio alignment；離散、低維且經 global AdaLN 注入所有 blocks 的 q，可能成為比完整 caption 更容易使用的資料分區捷徑，使模型較少依賴文字內容。S2-only 加 q 時，既有 text grounding 已形成，因此 q 較可能只扮演 residual uncertainty cue。
- q 是由同一 audio 的五個 captions 聚合而得，未必描述當次餵入單一 caption 的正確性；這個 aggregate-q / selected-caption mismatch 可能增加 shortcut 或 label-noise 效應。
- 現行 `runner_flowmatching.py` 的 CFG dropout 會將文字換成 empty features，但不會同步將 q 換成 null token 10；因此 text-null 樣本仍保留 target-derived q。這可能鼓勵 q-only prediction，屬最優先驗證的 implementation-level hypothesis。

**TODO（未完成）**：
1. **P0 — tied CFG dropout ablation**：S1 文字被 drop 時同步設 `q=10`，與目前保留真實 q 的版本做 matched comparison。
2. **P1 — clean single-variable rerun**：在相同 code/data/eval 下，從零比較 `S1 NoQ` vs `S1 +Q`；資源允許時使用多個 training seeds，避免把單次 run 差異當作一般性結論。
3. **P2 — shortcut diagnostics**：測試 shuffled-q、delayed/zero-init gated q，並比較 S1 checkpoints 的 prompt steering、conditional–unconditional gap、text-conditioning activation magnitude，以及 q 與 genre/音色/captioner bias 的關聯。
4. **P2 — conditioning granularity**：比較 aggregate-q 與 per-caption confidence/consistency signal，確認問題是否來自 clip-level q 與 selected caption 不匹配。

**論文措辭邊界**：
- ✅ 可寫：「In our current setup, enabling effective prompt-consistency conditioning in Stage 1 is the primary remaining contributor associated with the observed 8–12% CLAP drop, while applying it only in Stage 2 restores the historical performance range.」
- ✅ 可將 shortcut learning / CFG q leakage 寫為與結果一致、待驗證的解釋。
- ❌ 不可寫：「Stage 1 PromptCC 本質上有害」或「shortcut learning 已被證明」。目前缺少 tied-dropout、完全 matched multi-seed 與直接 probe 證據。

## Phase 9 caption responsiveness — corrupted-cache artifact（2026-07-16 更正）

> 下列 probe 數字本身可重現，但 P9 V1/V2 checkpoint 是由全量錯配的
> audio–caption cache 訓練。它們只能顯示「錯配訓練會削弱 steering」，不能再
> 描述成 single-cap vs multi-cap association，也不能當成 multi-cap failure 證據。

**方法**：
- 固定 cfg=0.5, num_steps=1（benchmark-matching）
- 4 個 A/B prompt pair（樂器、人聲、鼓、編制密度），每 pair 同 seed 對打
- 3 seeds × 2 prompts × 4 pairs = 24 檔/model
- 量 `(A-B L2) / (noise L2)` ratio — **noise L2 是同 prompt 不同 seed 的 L2 baseline**
- Probe battery 375-state grid（6 ckpts S1+S2、5 seeds、5 timesteps、10 prompt pairs、4 metrics）determinism check d=0 通過
- P9 V2 q=9 sanity 與 q=8 差距 |Δ| ≤ 0.006，q sweep 結論穩定

**結果 — 4 模型 2x2 分組（A/B same-seed L2 / noise L2）**：

| Model | 01 instr | 02 vocals | 03 drums | 04 density |
|---|---:|---:|---:|---:|
| **P7 V1** (Q, single-cap) | 1.457 | 1.071 | 1.702 | 0.884 |
| **P8** (NoQ, single-cap) | 1.121 | 0.950 | 1.723 | 0.913 |
| **P9 V1** (NoQ, multi-cap) | 0.075 | 0.025 | 0.068 | 0.147 |
| **P9 V2** (Q=9, multi-cap) | 0.015 | 0.012 | 0.021 | 0.056 |

- ratio > 1 ⇒ prompt 效應 > noise 效應（single-cap 組）
- ratio < 0.2 ⇒ P9 corrupted-data checkpoints 中 noise 主導、prompt 微弱
- ~~single-cap vs multi-cap 是行為分界線~~ → **撤回**；資料 pairing corruption 是未控制的主導變量

**可說**：
- Same-seed prompt steering 在歷史 P9 corrupted-cache runs 中很弱
- 這些 P9 checkpoints 不是完全不看 caption；prompt effect 小於 noise effect
- P9 V1 殘留最弱反應維度：density（0.147）與 instrument/drums（~0.07），vocals 最弱（0.025）
- P9 V2 在所有維度比 V1 更弱（0.01-0.06）
- Probe battery 一致：P9 a/c ratio 0.001-0.015 vs P7 0.10-0.21（差 20-200x）；P9 S1→S2 ratio 再跌 4-6x，P7 沒跌

**不能說**：
- ❌ multi-cap 與 conditioning failure 有效相關或有因果關係（training pairs 已知全量錯配）
- ❌ text_cond_proj 梯度被毒、weight 崩壞等 mechanism
- ❌ P9 "unconditional generation"（殘留 ratio 非 0）
- ❌ P9 "完全不看 caption"

**Artifacts**（`eval_output/probe_subjective_v2/`）：
- `p7v1/`、`p8/`、`p9v1/`、`p9v2/`（q=8）、`p9v2_q9/`（sanity）各 24 wav
- `probe_battery_results.json` 3450 條 records

## Phase 9.5 Qwen captioning corpus 狀態（caption 完成；multi-cap training 失效）

**Caption corpus 狀態**：5 slots × 251,599 全部完成，自動 merge →
`phase9_omni_captions.jsonl`（251,599 行 / 182 MB）。JSONL 本身仍可用；
失效的是舊 multi-cap NPZ 中 captions 與 audio statistics 的 pairing。

| Slot | Task framing | 行數 | 狀態 |
|------|-------------|------|------|
| 0 | Writing（詳細自然描述句） | 251,599 | ✅ 4/26 完成 |
| 1 | Summary（壓縮為短句） | 251,599 | ✅ |
| 2 | Paraphrase（豐富詞彙改寫） | 251,599 | ✅ |
| 3 | Attribute（屬性為主） | 251,599 | ✅ |
| 4 | NaturalProse（中性敘述） | 251,599 | ✅ |

> **修正**：先前 docs 記錄的 slot 順序誤標（slot 0 寫成 NaturalProse、slot 4 寫成 Attribute）。
> 實際 PROMPTS 順序見 `gen_qwen25omni_captions.py:55-65`。

- 模型：`Qwen/Qwen2.5-Omni-3B`（Thinker-only，SDPA attention）
- 輸入：`phase7_v1_train.tsv` (251,599 clips) + audio root `/home/hsiehyian/dataset/segments_no_vocals`
- 輸出：
  - 個別：`/mnt/HDD/kojiek/phase4_jamendo_data/phase9_omni_captions_slot{0..4}.jsonl`
  - Merge：`/mnt/HDD/kojiek/phase4_jamendo_data/phase9_omni_captions.jsonl`（每行 `{"id":..., "captions":[c0..c4]}`）

### 階段二 resume run 實測（2026-04-28 20:13 → 2026-05-02 12:53，~88h wallclock）

完成的工作量：slot 1 殘餘 183,471 + slots 2/3/4 各 251,599 = **938,268 captions**（約佔總 1,257,995 的 75%）

| 階段 | 速度 (s/batch, batch=20) | 備註 |
|------|------------------------|------|
| GPU 共用 hsiehyian (7.7 GB) | ~10.5 s/it（約 2 caps/s） | slots 1, 2 早期 |
| GPU 獨佔 | ~5 s/it（約 4 caps/s） | hsiehyian 結束後 |

- BATCH_SIZE 從 32 降至 20（避免與 hsiehyian training 共用時 OOM；獨佔時可回 32）
- 一次 silent SIGKILL 崩潰（啟動後 ~20 min），`--resume` 完整恢復無資料遺失
- 全程自動 merge（`--slot all` 跑完 5 slots 後自動觸發 `merge_slots()`）

### n=11 早期 diversity sample（slot 0 vs slot 1，2026-04-25 21:34）

| 評估 | 數量 | 解讀 |
|------|------|------|
| ✅ Consistent (multi-task 真產生 valid 多角度) | 6/11 = 55% | 同 genre / 同 instruments / 同 mood，差別只是 verbosity 或 task focus |
| ⚠️ Mild contradiction / ambiguous | 3/11 = 27% | 同 genre 但 energy 描述偏移（e.g. soft vs vibrant reggae） |
| ❌ Clear contradiction (hallucination) | 2/11 = 18% | 互斥屬性（acoustic vs electric guitar、somber slow vs feel-good upbeat） |

**對 P9.5 訓練的意涵**（Day 4 全 100 筆完整檢查再定論）：
- 82% at-least-同義 → multi-cap 有真正的 diversity 信號（hypothesis 仍成立）
- 18% hallucination 給訓練信號加噪聲，但**不是垃圾資料**（語意仍在，只是樂器/情緒 misjudge）
- **觀察點**：mean_sim 信號可能被「captioner stability」而非「audio difficulty」污染 → 與 `project_mean_sim_interpretation_hypothesis.md` 反向假設可能對應，P9.5 訓完後值得分析 q 分布 vs audio 特徵

詳細設計見 `docs/experiments/history/phase9/phase9_design.md`，Lane A/B/C 排程見 `../meetings/2026-04-18_lane_abc_and_lpmc.md`。

## Phase 8 V4 結果與分析（2026-04-27 完成）

### 數字

| Benchmark | CLAP ↑ | CE ↑ | CU ↑ | PC ↑ | PQ ↑ |
|-----------|--------|------|------|------|------|
| MusicCaps n=5521 | **0.0571** | 5.7708 | 6.5038 | 5.2716 | 6.4163 |
| Jamendo seed42 n=2048 | **0.0591** | 5.7342 | 6.4665 | 5.2631 | 6.3741 |

### 與 P8 NoQ baseline 比較

| 指標 | P8 V4（PromptConsistency-NoQ） | P8（Random-NoQ） | Δ |
|------|-------------------------------|-----------------|---|
| MusicCaps CLAP | 0.0571 | 0.1851 | **−67%** |
| Jamendo CLAP | 0.0591 | 0.1986 | **−70%** |
| MusicCaps CE | 5.771 | 5.913 | −2.4% |
| MusicCaps PQ | 6.416 | 6.544 | −2.0% |
| MusicCaps PC | **5.272** | 4.983 | **+5.8%** ↑ |

### 診斷：低 CLAP / 高 AES 外觀（不再連結 P9 multi-cap）

**Pattern (behavior-level observation)**：CLAP（natural-ref）大跌（~70%）但 AES 僅小跌（CE/PQ −2-3%），PC 反而上升。先前與 P9 V1 連結的解讀已撤回，因 P9 V1 0.0650 來自錯配資料；數值外觀相似不再提供 training-mechanism 證據。

**⚠️ Codex P1 2026-04-27 caveat**：上述 CLAP 0.0571 / 0.0591 是 **natural-ref**（metric tsv = 原始未 prefix caption；generation tsv = 帶 `[consistency=0.90]` prefix）。**這只是 cross-format alignment，不是 prompt-following metric**。要真正測「模型有沒有跟著 prompt 走」必須補 prefixed-ref pass（generation 與 metric 同 TSV）。dual-ref backfill 排在 2026-04-27 priority queue #1.5。

**Working hypotheses（需 embedding/probe evidence 才能升級為 mechanism claim）**：
- H1: `[consistency=X.XX]` 前綴占據 T5 token sequence 前幾個位置，可能影響 text embedding 主方向（**未測 embedding norm/方向變化**）
- H2: 模型可能學到「consistency 數值 → 音質/風格」捷徑而 underweight 語義 caption（**未做 attention/probe 驗證**）
- ~~H3: 與 multi-cap collapse 模式相似~~：**撤回**；參照 checkpoint 的 audio–caption pairing 已知失效

**對 QA-MDT 類方法的觀察**（design suggestion，非 finding）：
- QA-MDT 原始設計用離散 quality token（`[high]`/`[medium]`/`[low]`），semantic caption 完整保留
- P8 V4 用 raw float prefix `[consistency=0.83]`，T5 encode 成連續向量
- 一個可能的設計改進：quality token 接 special-vocab embedding 或走 separate q_embed pathway（與 P7 V1 同層）

### 暫定結論（pending dual-ref result + ablation chain）

**已證（behavior-level）**：在 natural-ref CLAP 上，P8 V4 NoQ 的 prompt prefix 設計顯著低於 P8 NoQ baseline。AES 維持/PC 微升。

**尚不能證**：
- ❌ 「prefix 主導 T5」（mechanism claim — 需 embedding 變化證據）
- ❌ 「shortcut learning」（需 probe / attention evidence）
- ❌ 「複製 multi-cap text conditioning collapse」（行為相似 ≠ 同機制）

**待 dual-ref + 後續 ablation 補完**：
- ~~prefixed-ref CLAP（P8 V4 Q）~~ ✅ **完成 2026-04-27 14:25**：MC q=6 prefixed=0.0626 / natural=0.0562；q=9 prefixed=0.0598 / natural=0.0539。**Δ ~+11% on MC**, **~+1% on JM**。Prefixed_ref 高於 natural_ref → 模型有 follow prompt format，只是與 natural caption 對齊度低
- prefixed-ref backfill for P8 V4 NoQ p=0.90 baseline — 跑中（priority queue #1.5）
- prefixed-ref + natural-ref for P8 V4 NoQ p=1.00 — 跑中（priority queue #2）
- P7 V1 q=0..9 q-sweep on MusicCaps — 跑中（priority queue #3）

### Dual-ref 結果讀解（P8 V4 Q，2026-04-27）

|  | MC q=6 | MC q=9 | JM q=6 | JM q=9 |
|---|---|---|---|---|
| prefixed_ref CLAP | **0.0626** | 0.0598 | 0.0450 | 0.0417 |
| natural_ref CLAP  | 0.0562 | 0.0539 | 0.0447 | 0.0411 |
| Δ (P>N) | +0.0064 (+11%) | +0.0059 (+11%) | +0.0003 (+1%) | +0.0006 (+1%) |
| vs P7 V1 baseline | × 3.2 較低 | × 3.3 較低 | × 4.4 較低 | × 4.7 較低 |

**可說（observation）**：
- Prefixed_ref 一致高於 natural_ref，**MC 上幅度顯著（~11%）**、JM 上接近 noise（~1%）
- 即使用 prefixed_ref（對 P8 V4 Q 較有利的 metric），CLAP 仍遠低於 P7 V1（~0.20）→ **加 q_embed pathway 無法補回 prefix 設計造成的 CLAP 缺口**
- q=6 略高於 q=9（與 P7 V1 在 in-support 區的 flat 行為不同；可能 S2-only Q regime 的副作用）

**不能說**：
- ❌ 「prefix 沒影響語意」— prefixed_ref 仍遠低於 P7 V1 baseline，只是 prefixed 比 natural 多 ~11%
- ❌ 「q_embed pathway 無效」— 這次 S2-only Q + 跟 prefix 共用 text encoder 是混在一起的（confound：S2-only regime + prefix 同存）
- ❌ MC/JM 差異反映「prefix vs no-prefix」— JM 也用 prefix，差異更可能是 cross-domain vs in-domain

### 後續 ablation：prefix value sweep（2026-04-27 排隊中）

**P8 V4 NoQ + `[consistency=1.00]` eval**（用既有 ckpt，不重訓）：
- 動機：0.90 是 in-support p90，是否 push 到 1.00 邊界值會更好/更差？
- caveat：1.00 是 OOD-edge（PM 2026-04-26 警告原則），這是 paper-completeness ablation
- TSV：`~/eval_tsvs_p100/phase8_v4_{musiccaps_test,jamendo_seed42_2048}_p100.tsv`
- Pipeline：`~/MeanAudio/eval_p8v4_noq_p100.sh`
- 排隊：等 P8 V4 Q (S2 + 4-eval) 跑完才插隊（避免 GPU 衝突）
- ETA：P8 V4 Q ~14:15 完 → p100 eval ~14:35 完

### 平行進行：P8 V4 + Q 變體（2026-04-27）

`phase8_v4_q_stage2_200000`（tmux `p8v4q`）：複用 P8 V4 S1（NoQ ckpt），S2 開 `use_q_conditioning=true`。測試假說：text prefix + q_embed 雙 pathway 並存能否救回 semantic CLAP？S2 from scratch q_embed → S2-only Q regime，已知 half-Q 等級劣化。Eval q=6 + q=9 × MusicCaps + Jamendo seed42 (4 跑)。S2 速度 0.110 s/iter, ETA 13:15 訓練完、~14:15 全 eval 完。

## P7 V1 完整 q-sweep on MusicCaps（2026-04-27 完成）

對 P7 V1 既有 EMA（Mar 28 訓的 historical baseline）跑 q=0..9 完整 sweep，補齊歷史只測過 q=0/3/6/9 中間值（q=1/2/4/5/7/8）。

### 完整曲線

| q | CLAP | CE | CU | PC | PQ | 區段 |
|---|------|-----|-----|-----|-----|------|
| 0 | 0.0446 | 3.32 | 4.49 | 4.19 | 4.90 | OOD |
| 1 | 0.0481 | 3.66 | 4.85 | 4.31 | 5.25 | OOD |
| 2 | 0.0247 | 3.33 | 4.41 | 4.11 | 4.86 | OOD |
| 3 | **−0.0113** | 2.74 | 3.84 | 3.97 | 4.34 | OOD（負值！）|
| 4 | 0.0591 | 3.52 | 4.71 | 4.30 | 5.18 | **OOD-edge** |
| **5** | **0.1871** | 5.93 | 6.71 | 4.69 | 6.64 | **支援集邊界** |
| 6 | 0.1960 | 6.00 | 6.79 | 4.69 | 6.65 | in-support |
| 7 | 0.1973 | 5.99 | 6.79 | 4.71 | 6.62 | in-support |
| 8 | 0.1968 | 5.95 | 6.77 | 4.66 | 6.60 | in-support |
| **9** | **0.1975** | 6.02 | 6.81 | 4.67 | 6.68 | in-support |

### 重要驗證：q=9 = 0.1975 與歷史完全一致（Δ = 0.00%）

之前 docs 記錄的 P7 V1 MusicCaps q=9 baseline = **0.1975**。本次 rerun **逐位數匹配** → eval pipeline / model ckpt / code path 全部 reproducible，無 silent regression。

### Support-set gating 再確認 + 精確邊界

歷史 memory `reference_p7v1_q_support_gating_2026_04_21.md` 的觀察：「q=0/3 OOD ≤ 0.045，q=6/9 in-support ~0.197」全部還原。**新資訊：邊界在 q=4↔q=5**：
- q=4 = 0.0591（OOD edge）
- q=5 = 0.1871（已 in-support，但低於 q=6-9 平台 ~0.0089）
- q=6/7/8/9 = 0.1960/0.1973/0.1968/0.1975（極窄區間 0.0015）

**訓練分布解釋**（從 P8 V4 train.tsv 看，繼承自 P7 V1）：q=3 僅 1 筆、q=4 僅 312 筆、q=5+ 才開始有實質量。對應曲線：q=0..3 是 random（甚至 q=3 負相關）、q=4 過渡、q=5+ 支援集 plateau。

**論文意義**：Q 不是 ordinal quality controller（值高低不影響輸出細粒度）；它是 **coarse regime marker**，把模型推到「訓過的分布內」或「訓過的分布外」。

## P8 V4 NoQ s=1.00 — PE-AV eval（2026-04-27 完成）

用既有 P8 V4 NoQ s=1.00 audio（priority queue #2 跑出來的）跑 PE-AV，dual-ref 與 CLAP 同方法論。

### 結果（dual-ref）

| Benchmark | Ref | peav_score | t2a R@1/5/10 | a2t R@10 | median rank |
|-----------|-----|-----------|--------------|----------|-------------|
| MusicCaps n=5521 | natural | −0.0378 | 0.018/0.091/0.199% | 0.217% | 2741 |
| MusicCaps n=5521 | prefixed | −0.0416 | 0.018/0.072/0.217% | 0.254% | 2744 |
| Jamendo n=2048 | natural | +0.0073 | 0.098/0.342/0.488% | 0.537% | 1003 |
| Jamendo n=2048 | prefixed | −0.0037 | 0.098/0.293/0.488% | 0.439% | 1009 |

### 對照歷史 P7 V1（n=30 random）

| 指標 | P7 V1 (30 random) | P8 V4 NoQ s=1.00 (full) |
|------|-------------------|---------------------------|
| peav_score | **+0.052** | **−0.04 ~ +0.007** |
| t2a R@10 | 5.4%（30× random）| ~ random baseline |

### 關鍵讀數

1. **PE-AV retrieval 降至 random baseline**：MC 隨機 R@10 = 10/5521 = 0.181%、JM 隨機 = 0.488%，本次測得值與隨機**完全一致**
2. **peav_score MC 為負值（−0.038）**：與 prompt 反相關（vs P7 V1 的 +0.052）
3. **median rank ≈ n/2**：retrieval 完全沒有對齊 signal
4. **prefix 0.90 vs 1.00**：對 PE-AV 也幾乎無影響（與 CLAP 同結論）

### Prompt-following 三 metric 一致 verdict（P7 V1 baseline → P8 V4 NoQ s=1.0）

| Metric | P7 V1 | P8 V4 NoQ s=1.0 | 劣化倍率 |
|--------|-------|------------------|----------|
| CLAP (MC, prefixed_ref) | 0.1975 | 0.0676 | **2.9×** |
| PE-AV peav_score (MC) | +0.052 | −0.038 | **sign flip** |
| PE-AV t2a R@10 (MC) | 5.4% | 0.20% | **27×** |

PE-AV 上劣化幅度遠大於 CLAP（27× vs 2.9×）—— PE-AV 是 fine-grained retrieval，對語意對齊更敏感。**三 metric 一致指向：prefix 設計實質傷害 prompt-following**，且傷害程度比 CLAP 數字所暗示的更嚴重。

## P8 NoQ q-sweep control（2026-04-27/28 完成）

### 背景

Wei-Jaw 建議：Fig.2 加入 P8 NoQ baseline 橫線，並跑 q=5..9 control 確認 random init q_embed 的效應（對照 P7 V1 trained Q curve）。同時發現 P8 NoQ 本身存在 `networks.py q=None→9` bug（null token 訓在 q[9] 而非 q[10]）。

### P8 NoQ q=9 結果 — 揭露 bug

| q | CLAP | 解釋 |
|---|------|------|
| q=5 | 0.0920 | random init (untrained) |
| q=6 | 0.0681 | random init |
| q=7 | 0.0418 | random init |
| q=8 | 0.0709 | random init |
| **q=9** | **0.1907** | **bug 暴露 trained null（本應在 q[10]）** |

q=9 比其他 q 高 2-5×，與 P8 bug 確認（null 訓在 q[9]）完全吻合。q=9 可視為「最接近 bug-free P8 baseline 的 proxy」。

### Bug-free P8 baseline 估計 vs P7 V1

- P8 q=9（exposed trained null）= **0.1907**
- P7 V1 MusicCaps q=9（true trained）= **0.1975**
- 估計缺口：~0.007（3-4%），非歷史所說的 +6.7%
- 若 retrain P8 NoQ bug-free，預期結果 ~0.190 — 仍略低於 P7 V1

### P8 NoQ --no_q baseline rerun（2026-04-28，同 pipeline）

等同「訓練 null 在 q[9]，但 eval 強制走 q[10]（untrained random）」→ train/eval mismatch 的 pipeline-consistent baseline。

### P8 q=10 sanity check

目的：驗證 eval.py 內部 `--no_q ≡ --quality_level 10`（兩者均走 q[10]）。若完全相同，pipeline 一致性確認。

### P8 V4 NoQ q-sweep control（bug-free ckpt，q=5..10，dual-ref）✅ 2026-04-28 完成

針對 P8 V4（2026-04-26 訓練、bug 已修）:

**Preflight**（q_embed row diff, S1→S2）：
- q[0..9] delta_l2 = 0.000000（untouched）✅
- q[10] delta_l2 = 2.268874（TRAINED null）✅

**完整結果（MusicCaps n=5521）**：

| q | prefixed_ref CLAP | natural_ref CLAP | 解釋 |
|---|---|---|---|
| `--no_q` baseline | **+0.0665** | **+0.0571** | 訓練 null token（q[10]） |
| 5 | −0.0306 | −0.0480 | random init，主動干擾 |
| 6 | −0.0042 | −0.0173 | random init，近乎 random |
| 7 | −0.0318 | −0.0397 | random init，主動干擾 |
| 8 | −0.0009 | −0.0182 | random init，接近 zero |
| 9 | +0.0008 | −0.0154 | random init，prefixed 勉強正 |
| **10** | **+0.0665** | **+0.0571** | ✅ 訓練 null = baseline（sanity 通過） |

**關鍵讀數**：
1. **q=10 ≡ --no_q baseline**（兩 ref 完全一致）— `--quality_level 10` 與 `--no_q` pipeline 行為等效，P8 V4 code path 一致
2. **q=5..9 全部 ≤ +0.001**（natural_ref 全負）— random init embedding 主動干擾生成，不只是「沒有幫助」
3. **P8 NoQ qsweep 的 q=9 異常（0.1907）在 P8 V4 不存在**：P8 V4 用 bug-free code，null 正確在 q[10]，q=5..9 都是 random
4. **⚠️ 注意：絕對值不能與 P8 NoQ / P7 V1 直接比較**（P8 V4 有 prefix dominance，CLAP magnitude 不同量級）

**Fig.2 用途**：P8 V4 NoQ control 只作 supplementary inset（不同訓練機制，Y 軸量級不同），不放進 P8 NoQ vs P7 V1 主圖。

### Fig.2 設計（2026-04-28 data 齊全）

**Main figure**（同 Y 軸，同模型系列）：
- P7 V1 trained-Q curve：q=5: 0.1871、q=6: 0.1960、q=7: 0.1973、q=8: 0.1968、q=9: 0.1975
- P8 NoQ horizontal baseline：`--no_q` = 0.1851（pipeline-consistent，注意 train/eval mismatch caveat）
- P8 NoQ random-q curve：q=5: 0.0920、q=6: 0.0681、q=7: 0.0418、q=8: 0.0709、q=9: 0.1907（trained null via bug）

**Supplementary inset**（P8 V4 NoQ，不同 Y 軸，量級 ~0.06 vs ~0.18）：
- Baseline --no_q: prefixed=0.0665, natural=0.0571
- q=5..9 all negative (random init hurts)
- q=10 = baseline (trained null verified)

## TODO：Retrain P8 NoQ bug-free — **DONE 2026-07-16（結果偏離）**

**EXPERIMENT_COMPLETE** · exp：`phase8_bugfix_rerun_stage2_200000` · tmux `p8_clean_baseline`（已結束）

### Timeline
- 01:20 launch · clean NPZ 251,599 驗證通過 · S1 01:32–13:14 · S2 ~13:14–19:03 · MusicCaps gen+metrics ~19:03–19:15
- S1/S2 訓練健康：~0.10–0.105 s/it、loss≈0.986、grad≈1.9–2.1、GPU≈93%、VRAM≈14.8 GB
- ckpt：`exps/phase8_bugfix_rerun_stage1_400000/*_ema_final.pth`、`exps/phase8_bugfix_rerun_stage2_200000/*_ema_final.pth`
- log：`/home/kojiek/logs/phase8_bugfix_rerun_pipeline.log`
- metrics：`eval_output/metrics/phase8_bugfix_rerun_stage2_200000_musiccaps/metrics.txt`
- audio：`eval_output/phase8_bugfix_rerun_stage2_200000_musiccaps/audio/`（5521 flac，RMS 正常、非靜音）

### MusicCaps `--no_q` 結果 vs 預想

| metric | 本 run | 預想 | 歷史髒 baseline | 判定 |
|---|---:|---:|---:|---|
| **CLAP** | **0.0615** | 0.185–0.195（proxy ~0.190） | 0.1851 | 🔴 **嚴重偏離**（<0.17） |
| aes_CE | 5.977 | ~5.91 | 5.91 | ✅ |
| aes_CU | 6.575 | ~6.75 | 6.75 | ✅ 略低 |
| aes_PC | 5.328 | ~4.98 | 4.98 | ✅ 略高 |
| aes_PQ | 6.542 | ~6.54 | 6.54 | ✅ |

### Eval 核對（非路徑/指令錯）
- `eval.py`：`meanaudio_s` + S2 `ema_final` + MusicCaps TSV + `--use_meanflow --num_steps 1 --encoder_name t5_clap --text_c_dim 512 --cfg_strength 0.5 --no_q --full_precision`
- `phase4_eval.py`：5521 clips，CLAP 0 skip；AES 173 batches 完成
- 音訊抽樣：10s @16kHz、mean RMS≈0.12、frac near-zero = 0 → **非 silent / 非空檔**
- AES 正常 + CLAP 崩 → 美學/生成能量 OK，**語意對齊失敗**（類似 P8 V4 natural-ref ~0.057 / EXP-A ~0.061 量級）

### 解讀（暫定，勿當最終論文數字）
- 訓練迴圈表面健康，但 bug-free NoQ clean retrain **未** 重現歷史 0.185 或 q=9 proxy 0.190。
- **不要輕率重訓**；先查：(1) clean NPZ text 與 TSV caption 對齊、(2) `--no_q` / q-embed null 路徑是否仍與 train 一致、(3) 歷史髒 P8 EMA 用**同** eval 指令能否仍得 ~0.185（sanity）、(4) 抽聽 gen audio 是否 prompt-follow。
- 論文 Table 1：此 run **不可** 當 clean NoQ baseline 數字；標記為 failed/outlier 直至根因釐清。

### 設定（實際）
- `USE_Q_CONDITIONING=false` · S1 400k + S2 200k · single-cap · clean NPZ `npz_phase7_clean`
- `networks.py` q=None→10（bug-fix）· batch 8 · lr 1e-4

### 根因與後續（2026-07-17 forensics → 2026-07-18 排程）

見 `docs/experiments/history/phase8/phase8_baseline_forensics_2026_07_17.md`：七月 clean retrain 用了與 Phase-7 TSV ID 幾乎全量錯配的 audio latent；歷史 0.1851 實際吃的是 **extraction catalog 配對 + 訓練時 Q（runner 忽略 `use_q_conditioning=false`）**。

| 實驗 | 狀態 | 單變量 |
|---|---|---|
| `phase8_legacy_repro` | **✅ 完成（2026-07-19）** MusicCaps CLAP **0.1684**（CE 5.36 / PQ 6.49；q=9 + NoMask eval）。vs 歷史 q=9 條件 0.1907 delta −0.022（audit ±0.03 內；量級=S1-effective-q penalty ~0.02）。⚠️ 首次 eval 誤用 `--no_q` 得 0.0134（Q-trained 模型的 q=10=uncond 記號）— pipeline/audit 已修，見 forensics addendum | catalog-matched + **Q=true** + NoMask |
| `phase8_catalog_matched_noq` medium gate | **✅ PASSED（2026-07-19）** `p8_catalog_noq_gate`：100+100+64；S1=`fluxaudio_s` / S2=`meanaudio_s`；`use_q=false` + NoMask；eval `'no_q': True`；short-run CLAP −0.0352（**wiring only**，非收斂指標） | 同 n4096 smoke + **Q=false**；只驗 wiring |
| `phase8_catalog_matched_noq` full | **✅ 完成（2026-07-20）** S1 400k + S2 累計 600k；MusicCaps 5,521/5,521，CLAP **0.1888** / CE 5.7252 / CU 6.4241 / PC 4.8893 / PQ 6.4174；final audit PASSED。單次 AMP grad NaN 為已恢復 overflow，未造成 checkpoint corruption | 同 full cache + **Q=false** + NoMask |
| `phase8_catalog_matched_s2_realq` | **✅ 完成（2026-07-22）** 共用 clean-NoQ S1 400k + S2 200k real per-row Q；MusicCaps q9 **0.1426** / q6 0.1641；100k residual FT q9 0.1823（paired CI vs NoQ [−0.0076, −0.0053]）→ 不勝 NoQ 0.1888。見 `history/phase8/phase8_post_legacy_comparison_2026_07_22.md` | 相較 0.1888，只新增 S2 real-Q |
| `phase8_catalog_matched_s2_shuffledq` | **✅ 完成（2026-07-22）** seed 424242 只打亂 Q；MusicCaps q9 **0.1591** / q6 0.1692；100k FT q9 0.1848 → shuffled ≥ aligned，**Q information 貢獻不成立** | Real-Q 的 information control；區分真 Q signal 與額外 embedding/regime token |

**Gate 假陽性修復（2026-07-19）**：首跑 audit 誤查 hydra `training_stage`（此 key 不存在；stage 由 `set_training_stage.py` 切 runner，config 上的 durable signal 是 `model`）。已改為驗 `model ∈ {fluxaudio_s, meanaudio_s}` + `no_q=True` eval log；既有 gate 產物 re-audit → PASSED → scheduler 開 full。

- Gate：`scripts/training_pipelines/train_pipeline_phase8_catalog_matched_noq_medium_gate.sh`
- Full：`scripts/training_pipelines/train_pipeline_phase8_catalog_matched_noq.sh`
- Scheduler：`scripts/training_pipelines/schedule_catalog_matched_noq_after_legacy.sh`（audit → gate → full）
- 監控 loop：`meanaudio_chain_watch`（60s）+ `meanaudio_repair`（120s 安全自癒）
- 啟動紀錄：`~/logs/phase8_legacy_repro_guard/next_experiment_catalog_matched_noq.json`
- Gate sentinel：`~/logs/phase8_legacy_repro_guard/noq_medium_gate_PASSED.json`
- Audit / gate 失敗時 **不會** 開 full train
- multi-cap clean rebuild 仍 P0 但 HDD 空間不足（~413G need / ~314G free）

---

## Qwen collapse root-cause EXP 系列（2026-05-08 起）

> 完整設計 / 結果 / 機制分析見 `docs/experiments/history/phase8/qwen_collapse_root_cause_2026_05_08.md`

| 實驗 | 介入 | MC CLAP | 假說影響 |
|---|---|---|---|
| EXP-A (LP-MC-destructured) | LP-MC boilerplate prefix 全部移除 | **0.0608** | ✅ H10 confirmed：boilerplate template 是 inductive anchor |
| EXP-B (Qwen-Slot0-Fixed) | Qwen 全部固定 slot 0（移除 5-task variance） | **0.0615** | ❌ H11 falsified：variance 不是 collapse 原因 |
| EXP-C (Qwen+Boilerplate) | Qwen slot-0 + LP-MC prefix string prepend | **0.0580** | ❌ H12 falsified：prefix string alone 不夠 |
| EXP-D2/D3 (activation probe) | eval-only：text projection MLP activation 解剖 | — | ✅ Collapse 在 S1 已發生；MLP ÷7–14 attenuation；weight shrinkage 只 −25% |
| EXP-D4 (projection transplant) | 把 P8 healthy text projection weights 移植至 EXP-A/B/C | −5%~−27% vs original | ✅ Projection collapse = 症狀；joint_blocks 已 co-adapt，transplant 反而更差 |
| EXP-F (50% LP-MC + 50% Qwen) | 50-50 per-audio 混合訓練 | **0.0610** | ❌ G4：50% LP-MC anchor 不足以阻止 collapse |
| **EXP-G (LP-MC S1 → Qwen S2)** | reuse P8 LP-MC S1 ckpt + Qwen slot-0 S2 200K (NoQ) | **0.0679** | ❌ G5：S1 anchor 不能保護 S2 Qwen co-adaptation。PE-AV peav MC **−0.034**（負）、steering 0.068-0.098 全 collapse cluster。完成 2026-05-15 |

**在 EXP / Qwen collapse audit 測試的所有 variants（EXP-A~G + 所有 Qwen-trained runs）中，P8 healthy control 以外全部 collapsed**（MC CLAP 0.058–0.069；P7 V1 / LP-Rnd-Q 不在此 universe 內，仍為 healthy）。  
**已測的唯一健康共同因素**：完整 LP-MC writing-task style（含 ~45% boilerplate prefix density）+ S1+S2 全程 LP-MC supervision。注：此為 tested configuration 範圍內的觀察，非必要條件的完整證明。

**~~尚未測試的關鍵路徑：全 LP-MC S1+Qwen S2~~** ✅ 已測 EXP-G，NULL 結果。所有 currently designed stage/data intervention 都 collapse；剩下 untested 高層級 hypothesis = caption-audio granularity mismatch。更精確地說，LP-MC 是約 30s local-segment caption → first-10s NPZ；歷史 upstream track-level Qwen 則是一筆 track caption 廣播到該 track 的多個 local segments → first-10s NPZ。來源、共享規則與乾淨控制組見 [`caption_provenance_granularity_and_aes_controls.md`](caption_provenance_granularity_and_aes_controls.md)。

---

## Caption 2.0 queue：025/026 full-scale true-vs-fake random（2026-08-26 排入 p2/pending）

**問題**：K=3 stack 的 per-epoch caption rotation 有沒有用？

**quarter 的 null 不算數**。`true_random` 0.2013 vs `fake_random` 0.2005（delta 0.0008）是在 S1 100k 測的，而
251,599 rows ÷ batch 8 = 31,450 it/epoch，100k iter 只有 **3.18 epoch**：

- quarter：每個 clip 期望看到 3·(1−(2/3)^3.18) = **2.19 / 3** 條 caption — 廣度只實現 73%
- full（S1 400k = 12.72 epoch）：3·(1−(2/3)^12.72) = **2.98 / 3** — 實質完整覆蓋

而且 augmentation 是 regularizer，3.18 epoch 仍在 undertrained 區（matched pair 顯示多跑 4 倍步數還能再拿
+0.012 CLAP），在這種 regime 測 regularizer 預期就是 null。**原結論必須降級為「quarter / 3.18-epoch 條件下沒有可測訊號」**。

**設計**：兩 arm 都 **cold-start 0→400k S1 + 200k S2**，NoQ，MusicCaps MF25 cfg0 `--no_q`。

| Queue | Arm | Caption 供給 | multi_cap | cap spec |
|---|---|---|---|---|
| `025_true_random_full` | `phase8_qwen_caption2p0_k3_true_random_noq_full` | 每 epoch 重抽（`extracted_audio.py:_true_random_cap_index`，epoch 進 hash） | true | — |
| `026_fake_random_full` | `phase8_qwen_caption2p0_k3_fake_random_noq_full` | 固定一條/clip，uniform SHA-256 分派（slot0/1/3 = 83,716/83,494/84,389） | false | `column:cap_index` |

**為什麼不沿用 022/023/024 的 `same_arm_100k_restart_boundary`**：`fake_random` 的 quarter S1 `ckpt_last.pth`
已不存在（只剩 480MB weights-only `_last.pth` / `_ema_final.pth`），無法重現該 boundary。若讓 `true_random`
從 100k resume 而 `fake_random` 連續跑，兩 arm 就同時差在 (a) rotation 與 (b) restart boundary — 而 restart
會重跑 `linear_warmup_steps=1000` 並重置 optimizer/RNG，其擾動量級與我們要測的效果（~0.01）同級。
兩邊都 cold-start 才讓差異只剩 rotation。preflight 新增 `from_scratch_with_autoresume` resume kind
（不綁前置 ckpt，靠 arm 自己的 `ckpt_last` 在 crash/pause 後自動接續，符合 GPU idle backlog guardrail #2）。

**Overlay 零成本**：兩 arm 共用既有 `~/text_overlays/true_random`（3-cap stack，225 GB，`DONE.json` status=passed）；
`fake_random` 專屬 overlay 已於 2026-08-26 刪除回收 152 GB，改用 per-row `cap_index` 欄位取同一條 caption。

**判讀規則（先寫死）**：`true_random` 必須贏 `fake_random` 超過 quarter 的 0.0008 才支持 caption breadth；
**若 full coverage 下再度 null，K-stack rotation 這條線就收掉**。

**同 budget 下已知**：`best-of-3` 0.2122 > `true_random` 0.2013（差 0.011，兩者同為 quarter）— 挑最好的那條
贏過輪替全部。廣度輸給選擇。

**⚠️ 資料狀態**：`021_true_random_quarter` 目前在 `p2/held/`（terminal reason `cfg0 report not passed`），
它的 0.2013 只有 `eval_output/metrics/.../metrics.txt`，**沒有 contract 要求的 `cfg0_eval_runtime/reports/*_REPORT.json`**。
數字本身（n=5521、正確 TSV、cfg0 noq）可用，但不是 contract-verified。

### ✅ 結果（2026-09-02，兩 arm 皆 contract-verified）

| arm | CLAP | CE | CU | PC | PQ |
|---|---|---|---|---|---|
| `true_random` full | **0.2221** | **6.3893** | **6.8719** | **5.1883** | **6.6513** |
| `fake_random` full | 0.2186 | 6.2217 | 6.7331 | 5.1341 | 6.5543 |
| **Δ (true − fake)** | **+0.0035** | +0.1676 | +0.1388 | +0.0542 | +0.0970 |

`true_random` 五項數字都比 `fake_random` 高（quarter 時 PC 還輸）。

> ⚠️ **2026-09-03 更正：這張表曾被判為「支持 caption breadth」，該判定已被推翻。**
> 當時的依據是「CLAP +0.0035 > 預先寫死的 0.0008 門檻」，但 **0.0008 是從 quarter 觀測差
> 推出來的，不是量測過的 noise floor**。實測 seed 位移出來後（031，見下），CFG 0 的
> CLAP 雜訊是 **0.0042 > +0.0035**、PC 雜訊 **0.0554 > +0.0542** —— 兩項當場出局；
> 其餘三項在同協定檢驗下也沒過關。**完整結論見下方「seed noise floor」節。**

兩 arm 走同一個 wrapper、同 batch，所以 CLAP 的 batch-size 敏感度（~0.0045）**不適用**於這個
within-protocol 對比。這點仍然成立。

**scale 效應**：true 0.2013 → 0.2221（+0.0208）、fake 0.2005 → 0.2186（+0.0181）。
**兩 arm 一起漲，漲幅差只有 0.0027**（< CLAP seed 雜訊 0.0042）—— 從 quarter 到 full 的
增益是**訓練量帶來的，不是 rotation 帶來的**。原本寫的「full coverage 下訊號才出現」
已隨 2026-09-03 更正作廢。

### ⚠️ CFG 3 + negative prompt 下 CLAP 優勢消失（2026-09-02，secondary protocol）

協定：MusicCaps 5521 / MF25 / **CFG 3.0** / NoMask / seed 42 / full /
`negative_prompt="low quality recording, noisy, amateur, distorted, muffled, poor fidelity, hiss, lo-fi"`。
**同時變了 cfg 與 negative 兩個變數，不可與 CFG 0 表逐格對比**；非 contract-verified（canonical
wrapper 只收 `_mf25_cfg0_`）。產出：`nvme_experiment_artifacts/meanaudio/negprompt_random_full_cfg3/`。

| metric | true | fake | Δ | paired t | true 勝率 |
|---|---|---|---|---|---|
| CLAP | 0.2651 | 0.2647 | **+0.0004** | **+0.60** | **50.1%** |
| CE | 7.1205 | 7.0657 | +0.0548 | +6.15 | 60.0% |
| CU | 7.6737 | 7.5459 | +0.1279 | +17.92 | 65.4% |
| PC | 4.8476 | 5.1398 | **−0.2923** | **−38.37** | 20.5% |
| PQ | 7.6111 | 7.4610 | +0.1502 | +20.81 | 65.2% |

**飽和檢查通過**（true crest_min 2.204 / fake 3.340、clipping 皆 0.0）→ 數字不是 cfg≥2 波形飽和假象。

**跨協定一致性**：

| metric | Δ @ CFG 0 | Δ @ CFG 3+neg | 讀法 |
|---|---|---|---|
| CU | +0.1388 | +0.1279 | 同向、同量級 |
| PQ | +0.0970 | +0.1502 | 同向、同量級 |
| CE | +0.1676 | +0.0548 | 縮小但同向 |
| **CLAP** | **+0.0035** | **+0.0004** | **崩到 0，勝率 50.1% 等同擲硬幣** |
| **PC** | **+0.0542** | **−0.2923** | **翻轉** |

> ⚠️ **2026-09-03 更正**：這裡原本寫「CU/PQ 跨協定穩定 → 是真效果」。**該推論無效** ——
> 它拿 CFG 3 量到的效果去對照 CFG 0 量到的 seed 雜訊。同協定 seed 對照跑出來後
> （見下節），CFG 3+neg 的 seed 雜訊比 CFG 0 大 2–3 倍，CU/PQ 兩項都掉進雜訊裡。

**paired t 的界線（重要，別再誤讀）**：paired t 移除的是 prompt/eval 噪音（同 5,521 個 clip
配對），**不含 training-seed 變異**。下節的 seed 對照示範了這件事的嚴重性：**同配置只換訓練
seed，一樣能產生 t=26.7 的「穩定」差異**。所以 t 大只能說「這兩個 checkpoint 之間差得很
穩定」，**不能**說「這個差來自 rotation」。

### 🔴 Seed noise floor：同協定對照推翻上面兩節的結論（2026-09-03）

arm = `phase8_qwen_caption10s_multisent_noq_full`（= `c2p0_slot0` full），兩顆訓練 seed，
**其餘完全相同**，所以每一格 Δ 依定義都是雜訊。true/fake 兩 arm 的訓練 seed 都是 **14159265**
（contract `training.seed`），跟這裡的 baseline 同一顆，是直接可比的 proxy。

**CFG 0**（031，contract-verified，`cfg0_eval_runtime/reports/…_seed27182818_…_REPORT.json`）：

| 訓練 seed | CLAP | CE | CU | PC | PQ |
|---|---|---|---|---|---|
| 14159265 | 0.2149 | 6.2870 | 6.7220 | 5.1393 | 6.5793 |
| 27182818 | 0.2191 | 6.1527 | 6.6700 | 5.0839 | 6.5270 |
| **\|Δ\|** | **0.0042** | 0.1343 | 0.0520 | 0.0554 | 0.0523 |

**CFG 3.0 + neg**（`negprompt_reeval_cfg3.0/`，13-arm sweep，非 contract-verified）：

| 訓練 seed | CLAP | CE | CU | PC | PQ |
|---|---|---|---|---|---|
| 14159265 | 0.2605 | 7.2114 | 7.6251 | 5.1059 | 7.5992 |
| 27182818 | 0.2608 | 6.9153 | 7.5198 | 4.9175 | 7.4576 |
| **\|Δ\|** | **0.0003** | **0.2960** | **0.1053** | **0.1884** | **0.1416** |

**CFG 3+neg 的 seed 雜訊比 CFG 0 大 2–3 倍**（CE 0.134→0.296、PC 0.055→0.188、
PQ 0.052→0.142、CU 0.052→0.105），而效果沒有跟著放大。

**同協定對照（效果 vs 雜訊，皆 CFG 3+neg、n=5521 paired）**：

| metric | 效果 Δ (true−fake) | 效果 t | seed \|Δ\| | seed t | 效果/雜訊 | 判定 |
|---|---|---|---|---|---|---|
| CLAP | +0.0004 | 0.60 | 0.0003 | −0.35 | 1.62 | ❌ 兩者都不顯著 |
| CE | +0.0548 | 6.15 | 0.2960 | 26.72 | **0.19** | ❌ 雜訊是效果的 5 倍 |
| CU | +0.1279 | 17.91 | 0.1053 | 13.42 | 1.21 | ❌ |
| PC | −0.2923 | −38.36 | 0.1884 | 22.77 | 1.55 | ❌ |
| PQ | +0.1502 | 20.81 | 0.1416 | 18.29 | 1.06 | ❌ |

**🔴 定論：五個指標沒有一個達到 2× 雜訊門檻**（最高 PC 1.55，且方向與 CFG 0 相反；
PQ 只有 1.06）。加上 CFG 0 那邊 CLAP 與 PC 本來就已被雜訊吃掉，**沒有任何一個指標、
在任何一個協定下，撐得住「per-epoch caption rotation 有幫助」**。

依 contract `caption2p0_true_random_full_cfg0_contract.json` 事前寫死的判讀規則 ——
*"a second null at full coverage retires the K-stack rotation line"* —— **K-stack rotation
這條線收掉**。

**caveat**：(1) seed replicate 做在 `slot0` arm，不是 true/fake 本身；(2) 兩顆 seed 只給
一個差值，不是分布；(3) `seed27182818` 在 CFG 3 下 **crest_min 1.768 < 2.0**（另一顆 3.43），
落在波形飽和警戒線內（clipped_fraction 仍為 0.0），這顆 checkpoint 的 CFG 3 數字帶飽和疑慮。
要完全關掉 caveat (1)(2) 需要對 true 或 fake 其中一 arm 再訓 seed replicate。

**子集**：novocal / vocal / lofi-prompt / clean-prompt 四切下 true−fake 的 Δ 幾乎不變
（CLAP −0.0013~+0.0025、PQ +0.14~+0.17）→ 兩 arm 的差異**不是** lofi-specific，
negative prompt 的缺陷語意沒有和 rotation 產生交互作用。

---

## Caption 2.0 queue：034 true012 rotation quarter（2026-09-02 排入 p2/pending 尾端）

**問題**：等 budget 下，per-epoch caption rotation 能不能贏過它輪替的**每一條** caption？

013 那組（021/025/026）答不了這題 —— **slot3 從來沒單獨訓練過**，所以 `true random` 只能跟
`fake random`、`best/worst-of-3` 比，沒有「rotation vs 它自己的組成槽」的對照。**012 是唯一
三個組成槽都有 budget-matched quarter 數字的 pool**：

| 對照組（皆 quarter） | CLAP | CE | CU | PC | PQ |
|---|---|---|---|---|---|
| slot0 | 0.2029 | 6.1185 | 6.7031 | 5.0350 | 6.5364 |
| slot1 | **0.2047** | 6.3008 | 6.7593 | 5.1632 | 6.5668 |
| slot2 | 0.2017 | 6.2071 | 6.7487 | 5.0814 | 6.5623 |
| 012 best-of-3 | 0.2129 | | | | |
| 012 worst-of-3 | 0.1957 | | | | |

**判讀規則（先寫死）**：`true012` 要**超過最好的單槽 slot1 0.2047** 才支持 rotation。落在
0.2017–0.2047 的單槽帶內就是 null —— 那代表 rotation 只是重現了組成槽的平均值。贏過
best-of-3 0.2129 不是門檻，也不預期。

**零磁碟做法（重點）**：012 stack **沒有**被編碼過，而重編一份要 225 GB、NVMe 只剩 142 GB。
但 slot0/slot1 就是既有 013 stack 的 index 0/1，slot2 有自己的單槽 overlay，**兩者
text encoder fingerprint 相同**（`27e88fac…`）→ 改成 loader 於載入時組裝 caption pool
（`text_npz_sources`），新增磁碟 0 bytes、不動 GPU 編碼。之後任何 slot 組合都免費。

**pairing audit**（Phase 9 錯配事故後的必要守門，全部 passed）：
- 1,500 列 × 3 source：clip_id 全數對上 TSV id
- pool position 1/2 分別對照 `phase8_caption2p0_slot1_train.tsv` / `slot2_train.tsv` 驗 caption sha
- rotation 分布 0.3397 / 0.3327 / 0.3277（4 epoch）
- loader smoke test：15 組 (idx, epoch) 回傳的 embedding 與宣稱來源**逐位元相同**；跨 epoch
  換槽 1364/2000（期望 2/3）；負控制（餵錯 pool）被正確拒絕
- 訓練期 `require_text_overlay=true` 逐列再驗一次

**繼承的 caveat**：S1 100k = 3.18 epoch，rotation 覆蓋率只有 2.19/3，仍在 undertrained 區測
regularizer。但所有對照組同樣是 quarter，**內部比較成立**。

Queue：030(running) → 031 → 032 → 033 → **034**。contract
`caption2p0_true012_random_quarter_cfg0_contract.json`、pool spec
`caption2p0_true012_caption_pool.json`。

### ✅ 034 結果（2026-09-02 完成，contract-verified）

`p2/done/034_true012_random_quarter.terminal.json` status=completed。當初 rc=1 是
`validate_caption2p0_cfg0_report.py` 的 checkpoint-binding sidecar 檔名以
`reports/` + `cell_id` 命名，導致所有用 `cell_id=canonical_noq` 的 CFG 0 contract
撞同一個檔；binding_path 改成 per-cell 命名後於 2026-09-02 12:22 revalidate
為 `STRICT_REPORT_OK`。**不是實驗失敗。**

| arm | CLAP | CE | CU | PC | PQ |
|---|---|---|---|---|---|
| slot0 | 0.2029 | 6.1185 | 6.7031 | 5.0350 | 6.5364 |
| slot1（最好單槽） | 0.2047 | 6.3008 | 6.7593 | **5.1632** | 6.5668 |
| slot2 | 0.2017 | 6.2071 | 6.7487 | 5.0814 | 6.5623 |
| **034 true012 rotation** | **0.2053** | **6.3422** | **6.8654** | 5.0760 | **6.6997** |
| Δ vs 最好單槽 | +0.0006 | +0.0414 | +0.1061 | −0.0872 | +0.1329 |
| CFG 0 seed 底線 | 0.0042 | 0.1343 | 0.0520 | 0.0554 | 0.0523 |
| 效果/底線 | **0.14×** | 0.31× | **2.04×** | 輸 | **2.54×** |

**依事前寫死的規則 → null。** 034 的 0.2053 技術上超過 slot1 0.2047，但只贏 +0.0006 =
CLAP seed 雜訊的 **0.14 倍**。判讀帶（0.2017–0.2047，寬 0.0030）**比雜訊底線 0.0042 還窄**，
所以「過線」不帶資訊 —— rotation 只是重現了組成槽的平均值，與原文寫的 null 判準一致。
**這條 CLAP 規則本身是不可用的**（設計時沒有實測底線可參照）。

**AES 側未定**：PQ +0.1329（2.54× 底線）、CU +0.1061（2.04×）跨過 2× 門檻，且是贏過
**最好的**單槽、同 budget —— 這是 013 那組給不出的對照（slot3 從未單獨訓練）。
**但還不能當結論**：(1) PQ/CU 不在事前規則裡，事後換指標宣告勝利是 moving the goalposts；
(2) 013 的 CU/PQ 在 CFG 0 也曾看似過關（2.67×/1.85×），換到 CFG 3+neg 量同協定底線後
掉到 1.21×/1.06× —— **CFG 0 底線會低估**，而 034 目前只有 CFG 0 數字；
(3) 底線量在 full-scale arm，034 是 quarter。

**要定案需補**：034 + 三個單槽跑 `negprompt_reeval_full_arms.py --cfg=3.0`
（目前該 sweep 只收 full arms），在同協定下驗證 PQ/CU。4 arm × ~42 min ≈ 3 hr GPU。

---

## paired59k captioner-only control（2026-09-05，✅ 兩臂完成）

036/037 的 MF-vs-Qwen 對比同時動了 captioner、語料筆數（100,000 vs 251,599）與 clip 集合
（重疊 59.6%）三個變因。本實驗只跑交集：**相同 audio latent、相同 59,614 筆、相同順序、
相同 recipe 與 quarter 預算，只有 caption 文字不同**。

| Arm | Caption | 狀態 |
|---|---|---|
| `paired59k_mf_noq_quarter` | Music Flamingo `short_direct_v2` 重新 caption | ✅ 完成 13:42 — **CLAP 0.2221 / CE 6.8845 / CU 7.3303 / PC 5.1565 / PQ 7.1394** |
| `paired59k_qwen_noq_quarter` | c2p0 slot0（讀 `true_random` slot 0，位元相同）| ✅ 完成 18:37 — **CLAP 0.2294 / CE 6.6814 / CU 7.3440 / PC 4.8685 / PQ 7.2381** |

**主結果（同協定 seed 底線判定，門檻 2×）**：兩 captioner 的差異**只出現在 CLAP**（Qwen +0.0073 = **24.3×** 底線 0.0003，顯著）；**四項 AES 全部落在雜訊內**（CE 0.69×、CU 0.13×、PC 1.53×、PQ 0.70×）。⚠️ 不可單一歸因 captioner —— Qwen 是在 **44.92% 截斷劣勢**下仍拿到較高 CLAP。

**MF 臂 vs 同 recipe 同預算的舊 caption 版**（`mfshort100k_direct_noq_c2p0recipe_quarter`，100k rows、79% 截斷）：CLAP +0.0142、CE +0.812、CU +0.401、PC +0.546、PQ +0.384 —— **五指標全升，且是在少 40% 資料的情況下**。但 caption 品質與 rows 兩個變因同時動且方向相反，只能讀成效果下界；且同協定的**訓練 seed 底線尚未量過**，定案前需補 seed 對照臂。

上游 MF recaption 驗收 2026-09-05 08:39 **PASS**：59,614 筆、**超窗 0**、唯一率 **92.22%**
（原語料 73% 唯一 / 79% 截斷）、0 error / 0 restart。

⚠️ `require_text_overlay` 因 audio NPZ 缺 `clip_id` 開不起來，改用離線 audit（`bindings.json`
＋ 每次啟動前 300 筆），**只能寫成限制，不能當成 loader 已驗證的 pairing**。

⚠️ **兩臂 caption 性質沒對齊**（08:50 實測）：MF recaption 唯一率 92.22% / 超窗 **0%**；
Qwen c2p0 slot0 唯一率 **100%** / 超窗 **44.92%**。殘餘差異方向相反，**結果不可單一歸因給
captioner**；要拆掉需再跑「Qwen 也 enforce 到 77 token」的一臂。

詳見 `docs/experiments/results/paired59k/paired59k_captioner_control_2026_09_05.md`。

### 公平性稽核（2026-09-05）：交集沒有 selection bias

MF 的 100k 是 `music_flamingo_jamendo_slice_caption.py:101-103` 用 `rng.shuffle(rows)[:n]`
從 `clips.tsv` 的 421,401 個 segment 均勻抽樣；c2p0 覆蓋其中 251,599 個。均勻抽樣下的
期望交集 = 100,000 × 251,599 / 421,401 = **59,706**，實測 **59,614**，差 −92。
超幾何 σ = 135.5 → 偏離 **−0.68σ**，與均勻隨機子樣本無法區分。

**兩臂都沒被挑到對自己有利的子集。** 殘餘不對稱有三項，其中兩項對 Qwen 不利
（44.92% 截斷；用既有通用 pass，MF 是 probe 調校過的 `short_direct_v2` + `--enforce`
`--max-attempts 5`），一項對 MF 不利（唯一率 92.22% vs 100%）。Qwen 是在兩項劣勢下
仍拿到較高 CLAP，所以 +0.0073 比表面更穩。

⚠️ 真正的不公平在**覆蓋率**：控制實驗回答「同一批 clip 下哪種 caption 文字較好」，
回答不了「哪個 captioner 該拿來訓練真模型」—— 現實中 Qwen 有 251,599 個 clip、MF 只有
59,614。這一層要靠擴大 MF recaption 覆蓋率來解（backlog **191,985**，見下）。

### full 預算對照（2026-09-05 23:29 啟動，⛔ 09-06 00:10 主動中止）

`scripts/training_pipelines/paired59k_captioner_control_full_action.sh`，與 quarter 版
**只差 4 行**（S1 400k / S2 200k / exp prefix / 磁碟閘 60G），recipe、seed 14159265、
LR 1e-4、batch 8、overlay、eval 協定全部逐字元相同 —— 所以 quarter-vs-full 是乾淨的
預算對照。tmux `paired59k_full`、log `~/logs/paired59k_full.log`。

**從頭跑 400k 不是從 quarter 續訓**：多花 3 GPU-hr/臂，換完整 EMA 快照歷史、正確的
exp_id 語義，以及不覆蓋已發表 quarter 產物的 S1 `ema_final.pth`（0.2221 / 0.2294 由它衍生）。
每臂 S1 11h09m（實測 avg_time 0.100）+ S2 ~5.8h，兩臂 ~35h。
每臂結束後用 `scripts/prune_ema_snapshots.py` 砍到四分位錨點，替後續 MF overlay 讓出空間。

回答的問題：quarter 的主結論（差異只出現在 CLAP、四項 AES 全落在雜訊內）
是不是 budget-limited。

**⛔ 跑到 S1 it 21,900（5.5%）主動中止，partial exp dir 已刪除**（留著會被 action
script 的 resume 邏輯靜默續訓）。理由：這個 full 仍然只跑 59,614 列 —— 它是預算對照，
**必須**是這 59,614 列才算 control，但它因此無法回答覆蓋率那一層，而覆蓋率是三層裡
唯一真的不公平的。而且預算根本不在結果文件自己列的三個「下一步」裡。改為先把 MF
caption 補到完整覆蓋，再決定要在多大的語料上跑 full。沉沒成本 38 分鐘。
Script 與 prune 工具保留（commit `9eaafd9`），語料擴充後可直接重用。

### MF full-coverage recaption（2026-09-06 起，✅ 已完成；下游 038/039 結果見 `mf_full_coverage_line.md`）

把 MF caption 從 59,614 補到 **c2p0 全量 251,599**，消掉覆蓋率不對稱 —— MF 59,614
vs Qwen 251,599 是覆蓋率差距不是 caption 品質差距，加再多訓練預算都補不回來。

| | |
|---|---|
| 目標 | 251,599（= c2p0 clip 全集） |
| 已有 | 59,614（paired59k_v2，已驗收） |
| **backlog** | **191,985** |
| 預估 | 28–43h（v2 實測 6,750 clips/h，但唯一性集合放大 4× 會拖慢） |
| tmux | `mf_recap_full` + `mf_recap_watchdog` |
| log | `~/logs/mf_full_coverage_recaption.log` |

Recipe 與已驗收的 v2 逐字元相同（`short_direct_v2` / `--enforce` / window 77 /
max-attempts 5 / max-new-tokens 80 / batch 16 / seed 4242），所以新舊兩批合成
**同質語料**。out_dir 用 v2 的 `caption.jsonl` 播種後 `--resume`：既跳過那 59,614 筆，
也把它們的 caption 灌進 enforcement 的唯一性集合（啟動時 `seen=54976`），新 caption
對**全語料**唯一而不只是對彼此唯一。

輸入由 `scripts/preprocess/build_mf_full_coverage_recaption_tsv.py` 產生並記 sha
（`~/exps_nvme/mf_full_coverage/bindings.json`）：251,599 targets、0 缺 wav、
已完成的 59,614 全部落在 c2p0 內。

⚠️ **id 正規化陷阱**：c2p0 TSV 的 id 帶 slot 後綴（`..._segment_2_0`），MF/paired 的不帶
（`..._segment_0`）。直接 set 交集得 **0** 且不拋例外。只能剝一層 `_\d+$`。
見 memory `reference_c2p0_id_slot_suffix.md`。

**後續**（等 caption 完成）：
1. `build_single_cap_text_overlay.py` 編 251,599 列 overlay（~76G，NVMe 現有 164G）
2. audio latent 不必重抽 —— `/mnt/HDD/kojiek/phase8_qwen_official_matched_npz`
   已有 251,600 檔；但它是 index 命名（`<n>.npz`），必須走 gt_cache mapping，
   **禁止** row-index → `i.npz`
3. 覆蓋率對等的 MF vs Qwen（此時才是非殘的比較），再決定 full 預算
