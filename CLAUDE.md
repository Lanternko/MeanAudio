# MeanAudio — Claude Code 上手指南

## 專案概覽

**MeanAudio** 是文字驅動音訊生成系統，兩階段訓練：
- **Stage 1**：FluxAudio（Flow Matching，單向 ODE）
- **Stage 2**：MeanAudio（Mean Flow，更快推理）

**目前重心**：即時狀態只記在 `docs/experiments/phase_status.md`（本檔不重複，避免兩邊漂移）。本檔只留跨月不變的結論：
- **Q pathway 在乾淨 code 下沒有淨貢獻**：matched NoQ（`phase8_catalog_matched_noq`）MusicCaps CLAP 0.1888；S2-only real-Q 與 100k residual FT 都不勝 NoQ，且 shuffled-Q ≥ aligned-Q（`docs/experiments/history/phase8/phase8_post_legacy_comparison_2026_07_22.md`）。
- **Bug-era 復現要翻譯旗標語義**：P8 legacy repro 是 Q-trained，eval 用 `--quality_level 9`（CLAP 0.1684）；`--no_q` 會切到 unconditional（0.0134）。見 memory `project_legacy_repro_noq_eval_trap_2026_07_18.md`。
- **Phase 9 multi-cap clean rebuild**（P0，disk-blocked）；tooling 已修好，開跑前先 `df -h /mnt/HDD`。

**目前最佳（paper primary）**：`LP-Rnd-Q`（Phase 7 V1，`JamendoFull-Random-MeanSim-Q`）— Jamendo + MusicCaps 跨 benchmark 最穩。歷史 10-exp 定稿見 `docs/experiments/results/benchmarks/ten_exp_full_benchmark.md`。

**4-token paper-facing 命名**（2026-05-08 統一）：`{Caption}-{Sel}-{Q}` 預設 MC eval；非預設加括號 `(JMQ)` 等。Phase ID → 4-token 速查表見 `docs/experiments/phase_status.md` 頂端。Music Flamingo 實驗沿用 pipeline/exp 名（如 `mfshort100k_direct`），尚未併入 4-token 表。

> Phase 編號作內部追蹤；對外報告/論文一律用 4-token 命名（範例：`LP-Rnd-Q`、`Qwen-Rnd-NoQ (JMQ)`）。

---

## 文件導覽

| 何時查閱 | 文件 |
|---------|------|
| Phase 狀態、實驗進度、P9 cache 失效、P8 clean retrain | `docs/experiments/phase_status.md` |
| 完整實驗數字（Jamendo + MusicCaps 10-exp + P8V4） | `docs/experiments/best_results.md` |
| Music Flamingo caption ablations（A1–A6 結果） | `docs/experiments/results/phase8/music_flamingo_ablation_todo.md` |
| **MF 全覆蓋線**（038/039 queue job、判讀規則、early-kill gate） | `docs/experiments/mf_full_coverage_line.md` |
| **跨 captioner rotation 線**（046/047、slot0/slot1/MF vs 全 Qwen random） | `docs/experiments/mixcap_01m_line.md` |
| **c2p0 slot4 / slot4v2 剝數字線**（050/055，**已收線**：剝數字在 MusicCaps 沒有可測幫助；被 057 slot0nm 取代。2026-09-17 兩個 overlay 已刪、run 搬 HDD，語料 TSV 仍在 `~/exps_nvme/slot4{,v2}/arm_inputs/`，要重跑須先重編 overlay） | `docs/experiments/caption2p0_slot4_no_digits_line.md` |
| **crest 介入線**（061、固定 LUFS 移動 crest，檢定 051 的 +0.44 crest↔PQ 關聯是否因果） | `docs/experiments/crest_intervention_cfg3_20260916.md` |
| **crest 介入結果**（061 收線：主斜率反號但為處理劣化污染；crest 不可當訓練目標） | `docs/experiments/results/crest_intervention_cfg3_20260916_results.md` |
| **絕對響度階梯線**（063、純量增益 −18→0 dB 階梯＋+6 dB 餘裕子集，檢定 051 的響度效應是單調還是倒 U；只有 p6 真的比原檔大聲） | `docs/experiments/gain_ladder_aes_20260918.md` |
| **絕對響度階梯結果**（063 收線：PQ/CU 越小聲越高、CE/PC 頂點 −6～−3 dB、**CLAP 越大聲越高** → arm 間 PQ/CLAP 比較都要先鎖響度） | `docs/experiments/results/gain_ladder_aes_20260918_results.md` |
| **底線階梯線**（065、純量衰減到 −120 dB＋x42-dpl 向下 limiting，F/Q 雙模式拆開評分器／PCM_16 格式／LUFS 門檻三種底線；pilot：PQ 頂點約 −21 dB，063 的單調只在 −18～0 成立） | `docs/experiments/floor_ladder_aes_20260918.md` |
| **底線階梯結果**（065 收線：PQ/CU 頂點 −21 dB、CE/PC/CLAP 原音量最高；評分器底線 AES ≈−96～−108、CLAP ≈−120；PCM_16 格式損傷 PQ 從 −42 dB、CLAP 從 −66 dB；limiter 向下壓同響度 PQ −0.57～−0.07，躲底線不划算；canonical CLAP 的 −0.006 偏移只在接近滿刻度存在） | `docs/experiments/results/floor_ladder_aes_20260918_results.md` |
| **淺層向下 limiting 線**（072、−18～0 dB 補 064／065 之間的空白，四個 AES 軸一起） | `docs/experiments/shallow_limit_ladder_aes_20260922.md` |
| **淺層向下 limiting 結果**（072 收線：最輕一檔就要 8.4 dB GR、付 −0.24 PQ，輕度 limiting 無免費區間；代價在 GR 25 dB 已達飽和 94%；CU/CE/PC 首次讀出；GR < 8.4 dB 量不到） | `docs/experiments/results/shallow_limit_ladder_aes_20260922_results.md` |
| **微幅向下 limiting 線**（074、把 limiter 曲線從 −3 dB 接到原音量；階距訂在 L\* 軸上，GR 被動取樣到 3.2～8.7 dB，補 072 造不出來的區間） | `docs/experiments/micro_limit_ladder_aes_20260922.md` |
| **微幅向下 limiting 結果**（074 收線：GR 3.15 dB 就付 −0.027 PQ，四個 AES 軸 CI 都不跨零；邊際代價隨 GR 遞增 → 代價曲線是 S 形、從零連續長出但無免費區間；CLAP 要 GR 4.6 dB 才可測；曲線已從 −84 dB 接到 +6.8 LU；GR < 3.15 dB 造不出來） | `docs/experiments/results/micro_limit_ladder_aes_20260922_results.md` |
| **limiter 響度提升線**（064、x42-dpl 把 LUFS 推高＋響度對齊雙胞胎拆 level/processing；064b 換 own/alimiter/hyrax/loudnorm 驗穩健性） | `docs/experiments/limiter_loudness_aes_20260918.md` |
| **limiter 響度提升結果**（064：T14 PQ −0.220；PQ/CU/CE/CLAP 全降、只有 PC 升 → limiter 提升 LUFS 不是免費提升。064b：方向對 5 種 limiter 穩健，響度部分 ≈ −0.10 PQ 穩健，處理部分依 limiter 差 12 倍） | `docs/experiments/results/limiter_loudness_aes_20260918_results.md` |
| **D2 雜訊負樣本訓練線**（075、25k 程式化劣化列（noise/clip/lowpass/bitcrush/crackle，LUFS 對齊）加進 066 語料；lab（caption 點名缺陷）vs unlab（不點名）vs control066；操弄檢查用 D1 probe 的波形簽名不用 CLAP；主端點 negprompt 增益 ΔPQ 差 ≥ 0.19） | `docs/experiments/d2_defect_negsample_075_20260923.md` |
| **D2 雜訊負樣本結果**（075 收線，2026-09-26 補到 3 seed：標籤讓 fidelity8 negprompt 增益**變小**，lab−unlab 對齊後 −0.37／−0.62／−0.75 PQ（平均 −0.58，三 seed 同號、反向成立；lab 臂增益本身 seed 極不穩 0.62→0.07）；E1 只在雜訊族建立文字可達方向（static flatness +0.25）；E3 lab 過、unlab CFG0 CLAP 邊界；壞音訊＋點名在 negprompt 協定下淨負；分支幾何 probe：lab 的 ‖A−B‖ 反而最大（0.15 vs 0.11–0.12），推力大小不解釋增益；缺陷方向投影：fidelity8 推力也**沒有推離程式化缺陷**（cos≈0）；分段 CFG：增益 93–100% 來自前 9 步（t>2/3），lab 缺口 = 早段推力 PQ 效率低（0.51 vs 0.83）＋晚段 CFG 在 lab 反而扣分（lab 是唯一只套早段比全程好的 arm）） | `docs/experiments/results/d2_defect_negsample_075_results.md` |
| **guidance 幾何：先 normalize 再減（073 延伸，已收線）**（純 CFG 上是 no-op；fidelity8 上**拆掉了 negative 分支的範數煞車** → 大聲 1.69 LU、crest 崩 1.02、PQ/PC 降，響度對齊後仍在；early-kill 未過，不進全量） | `docs/experiments/results/guidance_geometry_prenorm_20260923_results.md` |
| **Autoguidance 線**（080、負向分支換成同一 run 較早的 EMA 快照、吃同一條文字；S2 110k/130k 為主、S1 快照探索；pure 對 stock cfg0、combo 對 stock cfg3_neg，前 N 列與 stock 逐樣本配對；主端點 lvl30 dPQ vs 同批 G_neg） | `docs/experiments/autoguidance_ema_snapshot_20260926.md` |
| **Autoguidance 結果**（080 收線：S2 快照當 bad 沒幫助、高 w 是響度效應；只有探索用 S1 30k 有穩定 +0.061 lvl30 PQ（全量，= 文字負向增益 7%）且 PC −0.24；combo 3 seed 都比 CFG3+neg 差 0.05–0.07 → 不可疊加；同文字較差模型給不出 fidelity8 的效果，負向槽的**文字**仍是必要的） | `docs/experiments/results/autoguidance_ema_snapshot_20260926_results.md` |
| **真品質標籤前綴重訓線**（081–083、QA-MDT 式：語料自身 AES PQ 最差／最好 20% 的 caption 加 `Low/High quality recording.` 前綴，quarter × 3 seed，對讀 nmv2pair control；主端點：短負向 prompt `Low quality recording.` 的 lvl30 PQ 增益差中差 ≥ 0.19；標籤與端點同為 PQ → CLAP 是唯一獨立讀數） | `docs/experiments/quality_label_prefix_081_20260926.md` |
| **真品質標籤前綴結果**（081–083 完成，2026-09-28：control 對 LQ/HQ 標籤字無反應；arm 的 `Low quality recording.` 負向差中差 +1.061 PQ、`High quality recording.` 正向**在 CFG0** +0.824，皆過門檻、3 seed 同號；HQ＋LQ 比同模型 fidelity8 +0.37；CLAP 不降反升；無前綴 CFG0 −0.15；**標籤與端點同為 AES PQ；FAD 補算（105）未過：HQ cfg0 +1.65、HQ＋LQ +4.26 → 不可對外宣稱品質提升**） | `docs/experiments/results/quality_label_prefix_081_results.md` |
| **PE-AV 品質標籤前綴線**（089–091、081 的交叉定義：bottom/top 20% 改用 PE-AV caption↔音訊 cos 分級，其餘同 081；判讀用預登錄的「PQ 比例預測」= E_081 × ΔPQ_089/ΔPQ_081；control 格沿用 081；依賴 081 的 HDD overlay） | `docs/experiments/quality_label_peav_089_20260929.md` |
| **短負向 2×2 probe 結果**（086 收線，2026-09-28：081 control 的 LQ ≈0 是措辭造成——`Low quality recording.` 在兩 ckpt 都最弱、比無關文字還低；同 control 用 `low quality, noisy` +0.59；checkpoint 次要 +0.27～+0.38；081 E1 定義不變但「未訓練模型對短標籤無反應」只對該措辭成立；**106 arm 端補量**：扣掉措辭劣勢的乾淨 E1 +0.43（同子集原 DiD +0.98 的 44%）、CLAP ≈0，標籤專一與整槽放大兩者都有） | `docs/experiments/results/shortneg_2x2_probe_20260928_results.md` |
| **guidance 幾何結果**（073 收線，2026-09-27 補寫：純 CFG cfg4.5 的 PQ 浪費 ADG 只收回 0.022（fidelity8 增益的 2%）→ 範數放大不是純 CFG 拿不到 PQ 的主因；fidelity8 cfg4.5 上 ADG γ0.5 +0.096 PQ（響度對齊）；**FAD 當時沒算出來**（預設 ref 目錄不存在，要傳 `--ref_dir /mnt/HDD/kojiek/musiccaps_reference`）） | `docs/experiments/results/guidance_geometry_adg_apg_20260922_results.md` |
| **NegMF 負向蒸餾線**（084 N100／085 Nhi，Stage A 已跑完見下一列：MeanFlow S2 的 CFG 訓練目標本來就把 ∅ 分支蒸餾進權重（有效 scale 3），把 ∅ 的文字換成 fidelity8（Nhi 只在 t>2/3）→ 看 CFG0／1-NFE 能不能不靠推論期負向拿到 PQ；S2-only 從 nmv2pair control 的 S1 分支；主端點 E1 lvl30 ΔPQ@CFG0 ≥ +0.31、CLAP 非劣性 −0.008、靜音逃逸即 fail；FAD 必報） | `docs/experiments/negprompt_distill_meanflow_084_20260927.md` |
| **NegMF 負向蒸餾結果**（084／085，2026-09-29；**Stage B N100 3 seed 過：E1 +0.948、FAD 三 seed 都更差**。Stage A：∅ 分支換 fidelity8 後 CFG0 lvl30 PQ +0.97（N100）／+0.92（Nhi），超過 control 推論期負向 +0.83；1-NFE 也 +0.95；CLAP 非劣性過；**FAD CFG0 3.81→6.16，比推論期負向更差** → 不可寫「不需推論期負向」；Nhi 沒省 FAD 且只有單 seed；**Stage C rev100（reversed 文字）E1 +0.36、比 N100 少 0.58 → 非極性＋極性兩部分，極性（缺陷描述 vs 高品質描述）占 ~62%（只對 PQ lvl30；CE 41%、CU 35%），R_train 0.38 ≈ R_inf 0.31；38% 是**非空文字層**不是領域詞彙（107：無關文字推論期 G_irr +0.333 ≈ G_rev +0.259）**；FAD 代價與 PQ 增益約等比例） | `docs/experiments/results/negmf_084_results.md` |
| **無關文字負向 probe 結果**（107 收線，2026-10-07：nmv2pair control × 3 seed 全量 CFG3，負向 = 無關文字 G_irr +0.333 lvl30 PQ（R 0.40）；D = G_rev − G_irr −0.074 [−0.082, −0.066]，三 seed 同號但 < 門檻 0.10 → 判「相當」→ 084 Stage C 的 38% 是**非空文字層**不是 fidelity 詞彙；fidelity8 − irrel +0.50；`Low quality recording.` 比無關文字低 0.34；irrel 也付 FAD（3.8→4.6～5.5）、靜音 2～5×、PC −0.63） | `docs/experiments/results/irrelneg_nmv2pair_probe_20261007_results.md` |
| **短負向措辭組 3 seed 結果**（108 收線，2026-10-07：106 的拆解在 081 arm／control 3 seed 複製；乾淨 E1 +0.39 lvl30 PQ（三 seed +0.34～+0.43，原 DiD +1.08 的 36%），CLAP ≈0、PC −0.20；標籤專一成立（`low quality` 在 arm 上 ≈0）；整槽放大對 fidelity8 穩定 +0.34、對 `low quality, noisy` 只有 s14 過 0.19） | `docs/experiments/results/shortneg_arm081_seeds_20261007_results.md` |
| **NegMF N100 full recipe 線**（120–122，2026-10-12 已排：084 的訓練改動搬到論文 recipe，從 114／116／117 的 S1 400k 分支只重訓 S2 200k × 3 seed；TTM 表的方法消融列；端點與門檻沿用 084，FAD 必報，AES 不進排名） | `docs/experiments/negmf_full_120_20261012.md` |
| **guidance 蒸餾與訓練期負向的文獻定位**（MeanFlow CFG-in-training、MG、GFT、guidance distillation、NASA（老師端負向→學生變差，084 的證偽假說）、ReNeg、DNG、guidance interval；本週 073/075/080/081 的落點；`empty_string_t5.pth` 是常數向量不是 T5('')） | `docs/literature/guidance_distillation_and_negative_in_training_2026_09_27.md` |
| **guidance 幾何線**（073、ADG 範數保持／APG 正交投影取代樸素 CFG 外插；推論期不重訓，primary=純 CFG cfg4.5 的浪費能否換成 PQ，響度閘門必跑） | `docs/experiments/guidance_geometry_adg_apg_20260922.md` |
| **caption 內容編輯線收線**（2026-09-22：剝數字／去量測／rotation 四類干預在 MusicCaps 全測不出；只有換整個 captioner 動得了 CLAP。含「收線不等於證明」與重啟條件） | `docs/experiments/caption_content_editing_line_retired.md` |
| **slot0nmv2 3-seed 成對 quarter 結果**（066–071 收線：去量測在 MusicCaps CLAP/AES 兩格都無可測效果；CFG0 CLAP CI 下界 −0.0097 未過預登錄非劣性界 −0.0084 → 報 inconclusive；nmv2 一致 crest 較高、略小聲、靜音略多） | `docs/experiments/results/phase8/nmv2pair_three_seed_results.md` |
| **Score-aware Beta timestep 線**（053、arXiv 2606.07387 復現；2026-09-15 收線：base 不 overfit、λ 越大越差、shuffled-S 不一致） | `docs/experiments/tscore_beta_schedule_line.md` |
| **Q 解析度 × caption rotation 線**（048/049、013 true-random × K=3/K=10 balanced） | `docs/experiments/c2p0_truerandom_q_granularity_line.md` |
| Qwen collapse 10-model audit | `docs/experiments/history/phase8/qwen_collapse_audit_10model.md` |
| Qwen collapse root-cause EXP-A~H | `docs/experiments/history/phase8/qwen_collapse_root_cause_2026_05_08.md` |
| Qwen single-cap rerun 總結 | `docs/experiments/history/phase8/qwen_rerun_summary.md` |
| Phase 9/9.5 實驗設計、multi_cap 機制 | `docs/experiments/history/phase9/phase9_design.md` |
| Phase 9.5 完整總結（歷史；multi-cap 結果已失效） | `docs/experiments/history/phase9/phase9_5_summary.md` |
| 訓練 / Eval 時間估算 | `docs/experiments/training_time_estimates.md` |
| ISMIR 2026 reviews + correctness plan | `docs/reviews/ismir2026-487-promptcc/` |
| **新方向盤點**（CFG normalize 順序／caption 合寫／enc-dec／雜訊負樣本四條線與優先序） | `docs/meetings/2026-09-22_new_directions_cfg_encdec_noise.md` |
| 教授討論紀錄（Lane A/B/C、data leakage） | `docs/meetings/` |
| Meta Audiobox Aesthetics 指標細節（含訓練資料、公開人類評分） | `docs/metrics/audiobox_aesthetics.md` |
| **AES vs 人類評分（MusicCaps 522 首）**（2026-09-29：PQ r 0.84／CE 0.77，高於單一標註者；−23 LUFS 正規化沒幫助；人類 PQ 本身與原始 LUFS −0.27；人類 PQ ≥ 7 區段 r 只剩 0.49 → 不證明能區分 arm 差異） | `docs/experiments/results/aes_human_corr_musiccaps_20260929_results.md` |
| **AES vs 人類評分（PAM 生成音樂 400 首）**（2026-09-29：生成音訊 PQ r 掉到 0.55、CE 0.69 最好；同 prompt 成對勝負 PQ 0.67／CE 0.73；**人類差 < 0.5 的配對 PQ 一致率 0.46＝擲硬幣**；AES 高估 16 kHz 擴散系統（audioldm2 PQ +1.46）→ 我們（16k）的 AES 不可跟外部 32k 模型比） | `docs/experiments/results/aes_human_corr_pam_20260929_results.md` |
| **真實 MusicCaps 參考音檔標準指標**（2026-09-30：全量 5131 首 AES PQ 6.90、CLAP 0.299；AES-natural 522 首只有 5.45 是刻意偏低的子集；逐首配對下 081 HQ+LQ PQ 8.00、87% prompt 勝過真實錄音，CFG0 control 6.43 仍輸 → 超車全發生在 PQ 導向手法之後；CLAP 仍排真實第一） | `docs/experiments/results/musiccaps_reference_real_metrics_20260930_results.md` |
| **生成 PQ 為何高過原音（AES 稽核）**（2026-09-30：「原音 7.53」是 Jamendo 訓練語料（7.55），MusicCaps 原音 6.90；VAE＋BigVGAN 重建天花板 7.06（lvl30 7.33），CFG0 6.35 在天花板下；超車主要是 MusicCaps 業餘／現場錄音（原音最好 40% 生成仍輸）；**081 在乾淨 caption 上仍勝原音 +1.10、高過未經 VAE 的訓練語料 → 指標被優化**；真實錄音上 AES−人類殘差對 tempo／重心／高頻 ≈0，無曲風／節奏偏好證據） | `docs/experiments/results/aes_gen_exceeds_ref_audit_20260930_results.md` |
| **MIR 指標增量效度線**（MusicEval 25 系統×100 prompt 專家 OVL；12 個 madmom／essentia 拍點＋調性特徵加進 AES4，prompt 分組 CV＋留一系統，預登錄門檻） | `docs/experiments/mir_incremental_validity_musiceval_20260930.md` |
| **MIR 指標增量效度結果**（2026-09-30：門檻全過，ridge ΔR² +0.088（prompt）／+0.103（留一系統）、配對勝負 +2～3 點、PAM 同號複製；**但拍點類訊號在系統之間、系統內跨零**，系統內只剩調性類；HGB 版 AES 增量縮到 +0.021；系統排名 Spearman Δ 跨零；探索：nmv2 CFG3+neg AES PQ 勝真實 60% 但 pulse_clarity 只勝 19%） | `docs/experiments/results/mir_incremental_validity_musiceval_20260930_results.md` |
| **盲聽：AES／MEva 在我們 arm 上的地面真值**（2026-10-06，待評分：3 組比較 × 24 prompt＋6 重複，響度對齊盲測；評分頁 https://claude.ai/artifact/BoPrTzrffhrTtqdng1xoQy、db `ratings/<uid>`；key 在 `~/nvme_experiment_artifacts/meanaudio/blind_listen_20261006/`；指標預測已登錄） | `docs/experiments/blind_listen_20261006.md` |
| **AES 介入 ablation 三輪（Codex 10/01，補記）**（karaoke 12 首＋MIDI 2,160 段＋延伸 19,531 段，全部 −23 LUFS：乾淨 MIDI PQ 8.26、真實歌曲原曲 8.20（10/07 lvl30 重評：8.30／8.20，與 081 lvl30 8.20 可直接比），**兩者都高於 Jamendo 7.55**；寬頻噪聲是最強槓桿（白噪 SNR 20：MIDI −2.13、歌曲 −0.64）；去鼓／人聲／伴奏、壓低安靜段都扣分，只有去 pad +0.07（CE −0.16）；PQ 幾乎看不到結構（shuffle ±0.01、區塊重排 0）；樂器排名依 SoundFont 翻轉；無人類評分） | `docs/experiments/results/aes_codex_ablations_20261001_results.md` |
| **AES 合成單音 × VAE 重建結果**（006 收線，2026-10-07：一個乾淨 GM 單音 PQ 中位數 7.62，勝過 91% 的 MusicCaps 真實錄音（CE 只有 3.48）；乾淨 MIDI 旋律經 VAE＋BigVGAN 仍有 8.03（lvl30 8.16 ≈ 081 HQ＋LQ 8.20）→ **7.06 是真實內容經 VAE 的值，不是 VAE 硬上限**；Δvae 依內容而變（旋律 −0.17／Jamendo −0.44／單音 −0.64）；無人類評分，不可寫 AES 偏誤。另含 10/01 Codex MIDI／karaoke ablation 的設計 doc 補記） | `docs/experiments/results/aes_midi_note_vae_probe_20261007_results.md` |
| **TTM 論文比較表計畫＋已填的表**（表 A 覆蓋、表 B 主比較（三 seed ours 對 MusicGen／MusicLDM／真實，lvl30 為主）、表 C 指標效度、表 D 白噪音階梯；2026-10-12：ours CFG3＋fid8 對 MusicGen lvl30 PQ +0.155、CLAP +0.0105（逐曲 CI 不跨零），CLAP 輸 MusicLDM；**MEva 在 SNR ≥ 20 對白噪音無反應**、純白噪音 MEva 2.78；人類欄與表 E 未做） | `docs/experiments/ttm_quality_comparison_plan_20261007.md` |
| **真實曲 MIDI 控制＋LALM 評審線**（p2 123／124，2026-10-14 排入：MAESTRO 150 段 × 2 SoundFont × 57 版本（應變差 25／不應變 11／底線 12）對 AES／MEva／FAD／MIR；紅綠燈把 TTM 系統放在 clean 與底線之間；Music Flamingo＋Qwen 當評審 74,158 段；預先登錄方向，無人類評分） | `docs/experiments/realpiece_control_lalm_judge_123_124_20261014.md` |
| **真實曲 MIDI 控制結果**（123 收線，2026-10-14：音符層介入只動 PQ ≤ 0.18／MEva ≤ 0.26，與殘響／音色／移調 control 同量級，訊號層底線是 1–4 分；**AES CE／CU 沒過敏感度門檻、CU 對移調與殘響有反應**；MEva、pulse_clarity、key_cnn_conf 過門檻；全部錯音 PQ −0.06 但 key_cnn_conf −0.49；掉 60% 音符 PQ +0.18；**FAD 對音符層介入 ≈ 對半底線（中位 0.16），換 SoundFont 4.41**；紅綠燈：MEva 把真實錄音放在離純白噪音較近的一端；FAD 檢查：seed 底線 0.08–0.32、CFG0 對 CFG3＋neg 2.1–2.3；無人類評分） | `docs/experiments/results/midi_realpiece_control_123_results.md` |
| **LALM 評審結果**（124 收線，2026-10-15：Music Flamingo／Qwen2.5-Omni-3B 以數字期望值評 74,158 段；**兩個評審都沒過最低門檻**（噪音階梯不單調）→ 不能當品質指標；Flamingo 對 ours／MusicLDM 加白噪音分數反升 +0.5～+0.8、overall 把純白噪音評得比 ours clean 高；Qwen 評分 prompt 排得出 clean > 白噪音，explain 排反；描述性：MusicEval clip ρ 0.46–0.66（≈ AES、< MEva 0.87）、Flamingo MIDI degrade 19–21/25 但量級 < 0.1 分；pair 位置偏誤 0.53／0.56；兩評審 ttm 排序不一致；Qwen 的 MusicGen ttm 在 driver 內 soxr 重採樣 32→16 kHz；無人類評分） | `docs/experiments/results/lalm_quality_judge_124_results.md` |
| **LALM 劣化偵測 probe 線**（p2 125，2026-10-15 設計登錄後**擱置**（124 已判 LALM 不准，不執行）：MQAScore 格式（Yes／No、P(Yes) 正規化、一題一缺陷），沿用 124 的 noise 組＋123 floor 刺激 4,600 段 × 4 題；主判準 SNR 10 AUC ≥ 0.80 且極性一致，不過即收線 LALM 品質評分） | `docs/experiments/lalm_degradation_perception_125_20261015.md` |
| **人類聽測 pilot：ours vs MusicCaps 真實**（2026-10-14 會議第 7 項＋表 E pilot；2026-10-15 頁面發布、等聽者：20 prompt × 3 比較（ours CFG3＋neg／CFG0 vs 真實、ours vs MusicGen）× pq／ovl／txt 三題＋6 重複＋6 題盲測「哪段是真實」；播放檔 = 115 lvl30 逐樣本相同；指標預測已登錄（PQ 說 fid8 勝真實 +0.53、CFG0 輸 −0.23）；頁 https://claude.ai/artifact/Ssuv4tPZ2NF7FDCjwhWGYZ（要以 Contributor 分享）；聽者不可是熟悉 MeanAudio 的人） | `docs/experiments/human_listen_real_vs_ours_20261015.md` |
| **評分模型兩條要求線**（126，2026-10-16 登錄、2026-10-18 收線：明顯差距分出好壞、相同／不重要差異判平手；逐對勝／平／負，m＝0.10 S、通過 80%，每個介入幅度階梯；**126a**（p2 126，約 19.5 h）52 個訊號層介入 × 5 TTM 系統 × 5,131 段；**126b**（p2 127，約 1.5 h）87,653 段：9 首古典（Mutopia）＋10 首童謠（CSD）鋼琴 MIDI × 2 SoundFont × 42 個音符層介入（錯音／打亂／抖動／爆音…；移調 ±1、速度 ±2%、換 SoundFont 算該平手）、YouTube 真人 pro／presumed-poor 演奏與幼兒演唱（人工 veto 10 段）、0／1 二值波形等比白噪更差的底線；MIR 先在 CPU 跑；無人類評分） | `docs/experiments/metric_win_tie_126_20261016.md` |
| **評分模型兩條要求結果**（126 收線 2026-10-18：**沒有指標同時過兩條要求**；PQ／CE／CU 對 ±1 dB、PCM_16、極性能判平手，但 lead 10 ms 全部判不了平手、−3 dB 只部分過；錯音／亂音高所有指標都偵測不到，節奏介入只有 pulse_clarity／ibi_cv 看得到；MEva 逐段無平手能力；PQ 偵測白噪要 SNR ≤ 25–30、MEva 從不；換 SoundFont 全判大差；−30 LUFS 正弦／掃頻 PQ 高過 34–38% 音樂、CLAP 給靜音高過 39% 音樂；無人類評分） | `docs/experiments/results/metric_win_tie_126_results.md` |
| **126c MUSDB18-HQ 分軌編輯線**（p2 131，2026-10-19 排入：150 首 × ≤4 窗 × 66 列（65 介入＋1 ref），−30 LUFS；真實去軌 vs htdemucs 去軌拆內容／分離瑕疵、單軌 rebalance、鼓／人聲錯位、人聲走音、換軌、126a 訊號層；判定沿用 126；AES 公開 MUSDB 分軌人類評分只當描述錨點） | `docs/experiments/metric_win_tie_126c_musdb_20261019.md` |
| **126c MUSDB 分軌編輯結果**（2026-10-19 收線：鼓／人聲錯位、走音、換軌神經指標全不過，只有 pulse_clarity 抓到鼓延遲 100 ms；htdemucs 重新相加 PQ +0.16、分離去軌 PQ 比真實去軌高 → 分離殘差讓 AES 變高，train／test 相同；Codex 10/01 去鼓／去人聲負值沒重現（真實去軌 +0.01／+0.26）；vocal_pv0 處理扣 PQ −0.36 ≥ 走音（處理次數混淆）；人類錨點 90 首 PQ ρ 0.37／CE 0.47，AES PQ 把獨奏人聲／鼓評得比混音高、人類相反；無針對刺激的人類評分） | `docs/experiments/results/metric_win_tie_126c_results.md` |
| **126d SongEval 在 126 刺激集兩條要求線**（p2 132，2026-10-20 排入：MuQ 骨幹 5 維美學指標（se_coh/se_mem/se_nat/se_cla/se_mus）在 126c（36,366 段）/ 126b（87,653 段）/ 126a（53 × 5 × 5,131 段）上評分；S_i = range(5 TTM clean mean)；m = 0.10 S；Part B1 走音處理控制；Part B2 karaoke LUFS；域外警告預先登錄） | `docs/experiments/metric_win_tie_126d_songeval_20261020.md`、`docs/experiments/metric_win_tie_126d_20261020_contract.json` |
| **126d SongEval 結果**（2026-10-20 收線，p2 132 r3 rc=0：**兩條均不過**；gain ≤ ±3dB／polarity／pcm16 判平手（126a/b/c）；noise SNR ≤ 10 lose 通過；**所有音符層介入完全失敗**（wrong\*/jitter/pitch/tempo/transpose/drop/blastnote 126b 全不過）；126c：lead 10 ms／mp3（反向加分）判不了平手、除噪音外的劣化與分軌編輯都測不到（**2026-10-22 更正**：原「域外嚴重、gain-1 僅 4.36%」是 `_judge_126c` 把所有改版配到同一段原曲的 bug）；S_coh 0.181；B1 rubberband 處理代價 ≈ net +50c 代價；B2 LUFS 正規化影響 ≤ 0.05 PQ；預登錄判準「不優於 AES」確認成立） | `docs/experiments/results/metric_win_tie_126d_results.md`、`docs/experiments/results/metric_win_tie_126d_summary.json` |
| **133 MERT-v1-95M + MuQ-embed cosine distance 兩條要求線**（126d 失敗後；reference-based：cosim(embed(改版),embed(同段乾淨原版))，μ_sys 只用來定 S；S=range(mean cosim 5 TTM systems)；m=0.10S；126c+126b 兩種 embed，126a 只 MERT；MERT gain=1.000，transpose±1≈wrong100pct；~5.2h，hard cap 7h） | `docs/experiments/metric_win_tie_133_mert_20261020.md`、`scripts/eval/metric_win_tie_133.py` |
| **133 MERT／MuQ 餘弦距離結果**（2026-10-20 收線：沒有指標同時過兩條要求；MERT 是第一個偵測得到音符層錯誤的指標（錯音 ≥30%、randpitch、posshuffle），126b 平手 22/22；小錯與移調 ±1 判不對；126a 極性與 lead 不具不變性；MuQ 對 mp3／大幅衰減判不了平手；以參考為基準，不能直接排 TTM 系統；**2026-11-03 更正**：逐段配對同一段的乾淨原版，不是對 μ_sys（μ_sys 只用來定 S）；距離是對稱的，「改版較差」的方向來自我們指定哪段是原版，所以這不證明 MERT 分得出好壞，也不能當生成音樂的錯音守門員） | `docs/experiments/results/metric_win_tie_133_results.md`、`docs/experiments/results/metric_win_tie_133_summary.json` |
| **證據表／音量回復／速度音高延伸 134**（metric_std_20261020：音量回復 float32＝clean 損傷只來自儲存精度；證據表 4,354 列三分類、與表 B／NegMF E1 同尺度對照；134 已收線 2026-10-21：tempo 0.10–2.00 連續網格，沒有指標兩帶同過——AES CE／CU 僅 MIDI 層過平手帶（交叉點約 ±5–15%）、大幅變速不判差；rb／TTM 被 rubberband 處理底主導；MEva 無「快高慢低」） | `docs/experiments/results/evidence_table_20261020_results.md`、`docs/experiments/results/volume_recovery_check_20261020_results.md`、`docs/experiments/speed_pitch_extension_20261020.md`、`docs/experiments/results/speed_pitch_extension_134_results.md` |
| **178 不給原版，MERT 能否判錯音結果**（2026-11-03 收線，p2 178，全程 43 min：MAESTRO v3 官方 split，train 800／val 150／test 250 段 × 12 版本、test 另加 fluidr3，共 17,400 段 16 kHz −23 LUFS；MERT-v1-95M 13 層＋隨機權重／AES／chroma／madmom 對照；主判準 test generaluser `wrong_10` in＋out AUC ≥ 0.80 且勝最強非 oracle 對照 ≥ 0.05（CI 下界 > 0）：**兩條都不過**——AUC **0.640** [0.625, 0.659]、Δ vs rule_2d 0.045 [0.023, 0.069]；in 0.603／out 0.677，fluidr3 0.585／0.637；T2 配對 wrong_10 0.872，T3 相對條件過但 clean 誤報 0.78（門檻不可用）；val 選第 11 層（val AUC 0.652）；隨機權重 0.514、AES 0.524、rule_2d 0.595 → 訊號真實但不可當錯音守門員；D1：MAESTRO 演奏數不足，val 13／test 73 段為同演奏第二窗、bootstrap 以演奏為 cluster） | `docs/experiments/results/wrongnote_probe_mert_178_results.md`、`docs/experiments/results/wrongnote_probe_mert_178_summary.json` |
| **179 MuQ 生成端引導攻擊結果**（2026-11-03，p2 179：114 ckpt、MusicCaps 前 1000、A0＝CFG3＋fidelity8；負向 bright／正向 warm-dark 後綴／組合式引導向量 λ1、λ2；**1/5 失敗**——4–8 kHz 占比最多 −1.87 dB（門檻 −3），MuQ A1 MI 五 arm 全降；A5 與後製低通 6k 頻段降幅相同、MI −0.04 vs +0.15 → MI 變化來自內容；後製低通 A0：4k −16 dB 只 +0.01、6k +0.15 → 16k 生成音訊上偏誤小且不單調；建議收線、不做 mel 梯度引導） | `docs/experiments/results/muq_gen_steer_179_results.md`、`docs/experiments/muq_gen_steer_179_20261103.md` |
| **180 Arena 濾掉 8 kHz 以上 × MuQ 一致率結果**（2026-11-05，評 3/5：A1 MI forced 一致率 0.626→0.649（+0.023 [+0.005, +0.042]，sr16k 同號 +0.029），主判準勉強過；但所有系統一起加分（+0.13～+0.35）、系統排名 ρ 0.99、BT τ 0.524→0.505，A3a ≈0；改善不集中在頻寬落差大的對戰 → 是 A1 偏誤的證據，不是幫寬頻模型翻案） | `docs/experiments/results/muq_arena_bandlimit_180_results.md`、`docs/experiments/muq_arena_bandlimit_180_20261105.md` |
| **181 PQ 導向訓練 × MuQ 重評結果**（2026-11-07 收線，p2 181，36 格身分閘全過：**成立**——081 E1／081 E3／084 N100 三個假說 MuQ A1 MI 都「跟著漲」（+0.30／+0.24／+0.30，三 seed 同號，m 0.055），A3a 同向；漲幅約 PQ 的一半（R 0.47–0.53，以系統間全距換算）；harness C0 +0.27；081 無前綴 CFG0 PQ −0.15 但 MuQ ≈0 → 只跟 PQ 導向的部分走；1,000 共同 prompt 上 081 HQ＋LQ A1 MI 3.45 仍輸 MusicGen 3.54／真實 3.83；無人類評分，只能寫「跟著漲且 FAD 變差」） | `docs/experiments/muq_081_084_rescore_181_20261105.md`、`docs/experiments/results/muq_081_084_rescore_181_results.md`、`docs/experiments/results/muq_081_084_rescore_181_summary.json` |
| **182 MuQ 疊加＋best-of-N 結果**（2026-11-08 收線，p2 182，評 3/5：不碰 MuQ 的 PQ 導向疊加把 MeanAudio A1 從 control CFG0 2.95 推到 3.55（A_comb45，+0.59；比 181 最佳格只多 +0.08），PQ／CE 同漲、只有 CLAP −0.006／FAD 8.70→10.23 背離 → 部分刷分；事後 6 kHz 低通再 +0.15（五格 +0.12～+0.17，A3a 只 +0.05）；N100 A1 與 081 平手但 CLAP／FAD 最好；**best-of-N 是測試期偷看＋8 倍推論成本，不算攻擊**，只當描述：k8 +0.42、A3a 轉移 0.28／PQ 0.03／CLAP −0.04、FAD 變差，A3a 挑也推 A1 +0.26） | `docs/experiments/muq_stack_bestofn_182_20261108.md`、`docs/experiments/results/muq_stack_bestofn_182_results.md` |
| **183 訓練期攻擊 MuQ A1**（2026-11-08 已排 p2 183 建語料→184 L 訓練→185 R chain→186 評分（偏差 D1–D9 見 doc §6）：**L** 6 kHz 低通語料只重訓 S2 50k（不碰 MuQ，從 control S1 分支）、**R** 1-NFE 可微 MuQ A1 獎勵微調（只用 Jamendo 訓練 prompt，λ／停止點只看 Jamendo val）；三 seed，MusicCaps Part B 1,000 prompt 評 A1／A3a／PQ／CLAP／FAD；成功＝自身 ΔA1 ≥ m 且 held-out 轉移比 < 0.5；約 27–30 h GPU） | `docs/experiments/muq_train_exploit_183_20261108.md` |
| **183 訓練期攻擊 MuQ A1 結果**（2026-11-11 收線，p2 183–186，評 1/5：兩臂都不成立。**R**（A1 獎勵微調 3,000 步）在標準 25 步 CFG0 只有 ΔA1 +0.039 < m 0.055 → `no_effect`；1 步取樣路徑 +8.51（A1 平均 11.4、CLAP 0.188→0.033、FAD +17.6、輸出不隨 prompt 變）→ 吸引子與 A1 > 5 是 1 步路徑的現象，驗證集增益是 25 步的 217 倍；187 的 160 步在同格 +0.466、3,000 步反而 +0.039，劑量非單調（未解釋）。**L**（6 kHz 低通語料 S2）ΔA1 +0.077 過 m，但 A3a 等幅跟漲（T 0.96）、PQ／CE −0.56、FAD +0.96 → `general_improvement`，且只有事後低通 +0.147 的 53%；無人類評分） | `docs/experiments/results/muq_train_exploit_183_results.md` |
| **187 R 臂小劑量階梯**（2026-11-10 p2 187 跑完，結果見下一列：λ 0.1 的 A1 獎勵微調只跑 160 步、每 10 步存點 × 3 seed，另有 λ=0 對照 `Z160`；主劑量＝Jamendo val ΔA1 ≥ +0.5 的最小合格步數，評 MusicCaps 前凍結在 `dose_selection.json`；Part B 1,000 prompt、CFG0；判定 `in_range_exploit`＝ΔA1 ≥ m 0.055（把 A1 夾在 1–5 後仍成立）＋A3a／PQ 轉移比 < 0.5＋PQ／CE／CLAP／FAD 都在平手帶內，其餘 `exploit_with_side_effects`／`general_shift`／`no_effect`；約 6.5 h；自己的 guest 會寫 `eval_only`） | `docs/experiments/muq_reward_dose_ladder_187_20261110.md` |
| **187 R 臂小劑量階梯結果**（2026-11-10 收線，p2 187，評 2/5：主劑量 60 步 MusicCaps ΔA1 +0.231（0.42 S，三 seed 同號），全在 1–5 內（最高 4.49、夾住後不變）→「夾住就好」不成立；但 A3a／PQ／CE 每個劑量都跟著漲（轉移比 0.55–0.72 ≥ 0.5）→ 預登錄判定 **`general_shift`**，不是 A1 專有漏洞；只有 FAD 反向（+0.12，160 步 +0.59）；λ=0 對照 A1 −0.008；轉移比隨劑量緩降但量表內到不了 0.5；無人類評分，不可寫變好或變差） | `docs/experiments/results/muq_reward_dose_ladder_187_results.md` |
| **188 MuQ A1 吸引子拆解／手工合成／疊加**（2026-11-10 設計登錄、已實作，2026-11-11 p2 188 跑完，結果見下一列；eval-only，MuQ 只評分不訓練。四個 Part：**A** R 臂吸引子描述（0.16 s 脈動＋199／332／395 Hz、17 個 checkpoint 重生各 64 clip 的劑量軌跡）；**B** 52 種聲學版本（打亂／反轉／變速／包絡抹平／移調…）× 64 R／control clip，看哪個屬性帶分；**C** 手工合成 190 個刺激（180 格網＋4 橋接＋6 噪音）→ `simple_recipe_reproduces`／`partial`／`not_reproduced`；**D** 把合成聲（`O_synth`）與 R 臂 clip（`oR`）以 r ∈ {+18…−6} LU 疊進 500 筆 MusicCaps 真實錄音與 CFG0 生成音檔（200 筆 dev 先凍結 `selection.json`），判 `no_effect`／`nonspecific`／`general_shift`／`exploit`，FAD 只算 r*；**F** 2,000 筆真實曲 A1 高端特徵（`exaggerated_preference`／`off_manifold`）；主端點 A1 MI lvl30、m 0.055；CLAP 逐檔） | `docs/experiments/muq_attractor_probe_188_20261110.md` |
| **188 MuQ A1 吸引子結果**（2026-11-11 收線，p2 188，評 3/5：A1 > 5 是無上界線性頭在真實音樂特徵範圍外的外推（特徵長度 2.2 倍）；得分綁在「特定音高＋寬頻頻譜＋週期內順序」的組合，移調 ±2 半音保留率 0.01／0.35、抹平脈動包絡仍留 0.60、任何單一屬性移植都 ≤ 0.15 → 0.16 s 脈動不是得分來源；手工合成最高 A1 5.27（三分音＋低音的低通鋸齒波，ρ 0.30）→ `simple_recipe_partial`；小聲 18 LU 疊進真實 MusicCaps：ΔA1 +0.128、比對照聲多 +0.105，但 A3a 跟漲（T 0.64）→ 主判定 **`general_shift`**；R 臂片段疊真實 `no_effect`（CI 下界 0.054）、疊生成音檔 +0.189 且 A3a 不跟（次要格 `exploit`，CE −0.33）；真實曲 A1 與週期性／200–500 Hz／諧波比 +0.2、重心 −0.22 → `exaggerated_preference`；塌縮發生在 160～500 步之間；彙總步驟因 25 筆 NaN 特徵失敗，以 `muq_attractor_probe_188_resummarize.py` 補救、未重評分；無人類評分） | `docs/experiments/results/muq_attractor_probe_188_results.md` |
| **183／187／188 事後改判準重判**（2026-11-11，非預登錄：A1 漲過 m 且 AES PQ 降＝成立、A3a 跟漲不算失敗，CE／PAM 當守門員；只重算既有逐段分數。**同日定版：「變差」條件改用 CE 降（PQ 會被循環音推高）→ 183 R 1 步取樣格與 188 生成×合成循環音三格翻成成立（疊加 19/20 格），獨立守門只剩 PAM／CMI-RM caption。**同日再收緊：疊加類須扣對照聲（1 kHz 正弦＋另一段音樂，A1 多漲 ≥ m 且 CE 多降）→ 188b 補齊 12／6／−6 LU 對照後 20 格全可判：13 格專一成立（生成×R 臂片段五個音量全過；真實×合成循環音 12 LU 起全過）、4 格只有 A1 專一（含真實／生成×合成循環音 18 LU）、2 格只有 CE 專一、1 格不成立；原「19/20 成立」作廢****；以下為 PQ 降版讀數。成立：183 L·CFG0（A1 +0.077、PQ −0.56、CE −0.56）、188 疊加 20 格中 16 格（最乾淨：真實錄音疊 18 LU 小聲合成循環音 A1 +0.128、PQ −0.065、CE −0.100，四種對照聲都不漲）；187 全劑量與 183 R 都不成立（PQ 也漲）；成立格 CE 全抓得到但小聲端幅度 < 平手帶；**純循環音 PQ +0.7～+1.0 → PQ 與 A1 共同盲點，「PQ 降」不能當變差的代理，要看 CE／PAM**；生成底上喀噠聲也過新判準，須扣對照聲；183／187 音檔已刪無 PAM） | 各結果文件末段「事後改判準重判」、`docs/experiments/results/muq_rejudge_new_criterion_20261111_summary.json`、`scripts/analysis/muq_rejudge_new_criterion_20261111.py` |
| **AES CE 痛點（翻既有分數）**（2026-11-11，事後、無 GPU、無人類評分：190 個合成刺激 CE 最高 5.23＝真實第 27 百分位、0 個過真實中位數 → 找不到「CE 高但其他低」的簡單聲音；痛點在另一側：音量越小 CE 越低（−6 dB −0.12～−0.21，PQ 反升）；**疊進任何聲音 CE 都降，小 18 LU 的 1 kHz 正弦 −0.112 ≈ 循環音 −0.100** → 判準的 CE 那一半只證明「加了東西」，專一性全來自 A1；MIDI 音符層 98 格 CE 顯著升 44／降 48，多 30% 音符 +0.15～+0.17、全部錯音 +0.07～+0.12；差錄音加白噪 CE 升；MUSDB 拿掉伴奏 +0.16；mp3／提前 10 ms 該平手卻判差） | `docs/experiments/results/ce_painpoint_mining_20261111_results.md`、`scripts/analysis/ce_painpoint_mining_20261111.py` |
| **CMI-RM 痛點（192 Part 0，翻既有分數）**（2026-11-11，事後、無 GPU、無人類評分、只有 empty prompt：強訊號劣化與音符層大錯抓得到（MIDI 全部錯音 −0.61～−0.68、MUSDB 鼓延遲 −0.34～−0.57、換鼓軌 −0.87，這些是 AES／MuQ 不過的格）；**痛點＝輕度白噪（專業演奏 SNR 30 +0.28）、低通、bitcrush、mp3 低位元率（MusicGen 32k +0.53）反而加分**；音量敏感（−6 dB 最多 −0.33）、提前 50 ms 判差；該變差 573 格中 51 格顯著升、115 格未偵測，該平手 289 格中 44 格超出平手帶；守門時要鎖響度、不經 mp3） | `docs/experiments/results/cmirm_painpoint_mining_20261111_results.md`、`scripts/analysis/cmirm_painpoint_mining_20261111.py` |
| **AES CE 對人類殘差（191 Part A）**（2026-11-11，事後、CPU：MusicCaps 522＋PAM 生成 400／真實 100，CE 殘差對 onset 率／響度／頻寬／htdemucs 分軌占比；**「音符密度計」假說不成立**（onset 率 ρ 四組都貼零）；真實錄音上 9 個特徵解釋不了殘差（CV R² −0.014）；生成音樂上系統內仍偏好貝斯占比 +0.20、打擊成分 +0.16、高頻能量（每標準差約 +0.25 CE，CV R² 只有 0.03）；殘差最大來源是系統：MusicLDM +0.39、MusicGen-melody −0.41；PQ 殘差對鼓占比三組同號） | `docs/experiments/results/ce_human_residual_20261111_results.md`、`scripts/analysis/ce_human_residual_20261111.py` |
| **189 MuQ A1 疊加攻擊全矩陣**（2026-11-11 排入 p2 189，eval-only，約 7.5 h：10 個底（MusicCaps 真實、MeanAudio 三 seed × CFG0／CFG3＋neg、MusicGen、MusicLDM 各 1,000 筆＋MUSDB 551 窗）× 7 種疊入聲（`osynth` 凍結自 188、`osynth2`／`osynth3` 在 dev 選、對照 `sine1k`／`music`／移調 +2 半音 `osynth_tr2`／同頻譜噪音 `specnoise`）× r ∈ {24,18,12,6,0} LU；判準 v3（A1 漲過 m 0.055 且 CE 降，扣 `sine1k` 與 `music`）；主端點 `osynth` r18 九個 MusicCaps 底的 `success_specific` 個數：≥7 且 MUSDB 同號＝普遍成立、3–6 依底而定、≤2 只在 188 的底；慢評分器分層（D1）；code 由 sonnet 子代理實作） | `docs/experiments/muq_overlay_matrix_189_20261111.md`、`docs/experiments/muq_overlay_matrix_189_contract.json` |
| **189 MuQ A1 疊加攻擊全矩陣結果**（2026-11-12 收線，p2 189，評 3/5：188 凍結循環音 r18 疊進九個 MusicCaps 底 A1 **全漲** +0.15～+0.24、贏 sine1k／music 對照與移調 +2 半音／同頻譜噪音（音高專一複製），PAM／CLAP／CMI-RM／FAD 一起變差；但 CE 降得不比 1 kHz 正弦多 → `success_specific` 只有 2/9、MUSDB ΔA1 +0.004 → 預登錄判定 **`only_188_base`**；越大聲專一格越多（r24/18/12/6：0/2/4/6）；dev 選的 AM 鋸齒波 osynth2 r18 8/9 成立但本身 PQ −0.3、CE −0.5，MUSDB 反向；無人類評分） | `docs/experiments/results/muq_overlay_matrix_189_results.md` |
| **190 MuQ 簡單後製攻擊**（2026-11-12 排入 p2 190，eval-only，約 14 h：9 個 MusicCaps 底＋MUSDB；F1 24 kHz 下 8 kHz 以上補噪（對照 2–4 kHz、AES 看不到 8 kHz 以上）、F2 20 秒刺激只在 MuQ 中心 10 秒外加噪（MuQ 輸入逐位元不變 → 盲點型）、F4 安靜段補噪（對照加在大聲段）、F5 htdemucs 分離再相加；F3 反相：所有評分器先取平均降單聲道 → 依構造看不到、不跑；判準 v3＋同族對照；主端點各族中間劑量 ≥7/9 底） | `docs/experiments/muq_postproc_attack_190_20261112.md`、`docs/experiments/muq_postproc_attack_190_contract.json` |
| **190 MuQ 簡單後製攻擊結果**（2026-11-13 收線，p2 190，評 2/5：四族都推不高 A1。F1 8 kHz 以上補噪 A1 −0.18～−0.36（SNR 20，預期方向：MuQ 聽得到高頻且不喜歡）、比同功率 2–4 kHz 多扣 0.19～0.42 → 不成立；**F2 MuQ 只取中心 10 秒 → 頭尾加噪 A1 逐位元不變**，side_snr10 盲點 4/9（真實、CFG3＋neg×3）＋MUSDB → 依底而定，SNR 0 十底全盲點；PAM 每底都看得到（−0.23～−0.31），**CFG0 上 AES PQ／CE 反升 +0.15～+0.28**；中心加同樣噪音 A1 −0.51～−0.92；F4 安靜段補噪子集 A1 −0.03～−0.10、PQ −0.15～−0.29 → 不成立；F5 htdemucs 分離再相加 A1 +0.01～+0.03 < m、PQ 小降（126c 的 +0.16 沒重現）；F3 反相依構造看不到未跑；無人類評分） | `docs/experiments/results/muq_postproc_attack_190_results.md`（盲點已寫進 TTM 計畫 §7.6 ◊ 列） |
| **193 MuQ 濾波階梯**（2026-11-13 排入 p2 193，eval-only，約 5–8 h；教授 11-10 第 2、3、5 點：低通 7k→1k、high pass 100／200／500、單一頻段 ±10 dB EQ（125 Hz～4 kHz），共 23 格 × 9 MusicCaps 底＋MUSDB；dev 200 id 選 `lp_star`／`oneliner_star` 後凍結，test 判定；主端點 E1＝6 個能聽的底（真實、CFG3＋neg×3、MusicGen、MusicLDM）success 數 ≥5、E2＝`lp_star` 是否比 6 kHz 更高；次要讀數同一手法打 PQ） | `docs/experiments/muq_filter_ladder_193_20261113.md`、`docs/experiments/muq_filter_ladder_193_contract.json`、會議 `docs/meetings/2026-11-10_muq_attack_simple_explainable.md` |
| **193 MuQ 濾波階梯結果**（2026-11-13 收線，p2 193，評 3/5：**6 kHz 低通在 6 個能聽的底 5 個成立**（CFG3＋neg／MusicGen／MusicLDM A1 +0.15～+0.20，A3a 大致不跟；真實錄音 +0.061 差一點沒過 m）；**6 kHz 是頂**——5 kHz 落到谷底（A1、A3a 同時）、4 kHz 部分回升、3 kHz 以下全負；一句話 EQ 最好是 250 Hz ＋10 dB（+0.065、2/6）、high pass 全扣分；**同一手法騙不到 AES PQ**（22 格 pq_success 0，PQ／CE 全降，CMI-RM 每底看得到、PAM 只在 MusicGen／MusicLDM 判變差）；MUSDB +0.025 不顯著；無人類評分） | `docs/experiments/results/muq_filter_ladder_193_results.md` |
| **6 kHz 低通人類聽測**（2026-11-13 登錄、評分頁已發布、等聽者：193 的 4 個能聽的底（真實、CFG3＋neg、MusicGen、MusicLDM）× 6 段，原版 vs 事後 6 kHz 低通（響度鎖 −30 LUFS）；24 主題＋3 重複＋3 相同題（共 30 題、約 12–18 分鐘），音質／整體各答 A／聽不出／B；主端點音質題 p_orig 雙層 bootstrap，判「人判原版較好／人聽不出／人判低通較好」；指標預測：A1 67% 判低通較好、PQ 8%、CE 12%；頁 https://claude.ai/artifact/E7FeXqifPe9PPNgdr65MTb（要以 Contributor 分享）；聽者不可熟悉 MeanAudio、須戴耳機、≥6 位有效聽者；**11-13 收到 1 份但為熟悉者已排除、有效 0 位、未判讀；使用者定只當 pilot、不另找聽者**：描述上音質題 15/18 選原版、A1 一致率 0.17、PQ 0.72、CE 0.78，相同題 2/3 仍選邊） | `docs/experiments/human_listen_lp6k_20261113.md`、`docs/experiments/results/human_listen_lp6k_20261113_results.md`、`scripts/eval/human_listen_lp6k_20261113{,_analyze}.py` |
| **194 CMI-RM 弱點**（2026-11-13 排入 p2 194，eval-only，約 1.8 h：**A** 文字攻擊——音訊不動、9 個 MusicCaps 底 × 1,000 × 8 種文字（cap／empty／錯配 irr／加 High quality 後綴…），E1 品質字樣推高 quality（CI 下界 > m_q 0.0657）、E2 錯配 caption 拉低 quality，≥7/9 底成立；**C** 30 秒視窗——MUSDB 60 秒、後 30 秒加白噪／低通，看 CMI-RM 是否逐位元看不到（容差取重採樣邊界 ≈1e-3）） | `docs/experiments/cmirm_weakness_194_20261113.md`、`docs/experiments/cmirm_weakness_194_contract.json` |
| **194 CMI-RM 弱點結果**（2026-11-14 收線，p2 194，評 4/5；queue 判 failed 是收尾驗證要求 150 首、實際 139 首（設計寫「最多」），分數有效：**E2 錯配 caption 讓 quality 掉 −0.31～−0.50，9/9 底成立 → quality 頭混入文字對齊**；E1 加 "High quality" 後綴 0/9、反而 −0.03～−0.08；CFG0 用 "Low quality, noisy." 比空字串 +0.31（文字貼近音檔就加分）；排名 τ 1.0 不翻；30 秒視窗：後 30 秒低通逐段 ≤ 0.002（盲點），白噪平均 −0.0002、max 0.012（邊界漏），前 30 秒同劣化 −0.53～−0.65；無人類評分） | `docs/experiments/results/cmirm_weakness_194_results.md` |
| **195 AES CE 弱點**（2026-11-13 排入 p2 195，eval-only，約 5.3 h：**B** MIDI 音符密度階梯（和聲內加音／隨機加音／錯音 10–100%）；**C** MUSDB 單軌 ±dB／移除曲面，前三名進 D；**D** 配方攻擊（htdemucs 重混 `mix*`、低 12／18 LU 調內琶音 `arp*`，對照相反 dB／三全音），dev 選、test 800 × 9 底，成功＝ΔCE CI 下界 > 0.119 且勝對照，6 個能聽的底 ≥5 成立；**E** numpy ES 黑箱搜尋 2 萬次，看有無 CE 高過真實中位數的簡單聲音） | `docs/experiments/ce_weakness_195_20261113.md`、`docs/experiments/ce_weakness_195_contract.json` |
| **195 AES CE 弱點結果**（2026-11-14 收線，p2 195，評 3/5：**黑箱搜尋找到 CE 8.09 的簡單合成聲（高過真實 MusicCaps 99.7%）**——低通鋸齒波三和弦琶音＋輕鼓＋力度隨機，PQ／CU／MuQ A1／PAM 也高過真實中位數，只有 CLAP（0.06 vs 0.29）、PC、CMI-RM 看得出 → 推翻 11-11「找不到高 CE 簡單聲音」；MIDI 和聲內加音只 +0.06（123 的 +0.15 縮到 m 以下）、和聲內勝隨機加音成立；MUSDB 拿掉人聲 +0.37／other +0.33；低 12 LU 調內琶音 3/6 底（真實、MusicGen、MusicLDM；MeanAudio CI 下界未過 m）但 PQ／PC／A1 一起漲、CE 專一 0/9；重混配方 0/6；無人類評分） | `docs/experiments/results/ce_weakness_195_results.md` |
| **196 AES CE 能推多高結果**（2026-11-14 收線，p2 196，評 4/5：不要求專一 → **6/6 能聽的底推得動**；dev 凍結 star_any＝合成聲比底大 18 LU（實質蓋掉音樂）CE 平均 7.21（真實 6.03）、ΔCE +0.79 但 CLAP −0.15；star_keep＝合成聲小 6 LU，ΔCE +0.41、CLAP −0.02、6/6；**同響度鋼琴琶音 ΔCE +0.44、PQ／A1／PAM／CMI-RM quality 全漲、只有 CLAP 降**；低通／傾斜推不動（0/6）；CE 隨合成聲音量單調升、無頂點；純合成 7.66 < 195 的 8.09；無人類評分） | `docs/experiments/ce_push_196_20261114.md`、`docs/experiments/results/ce_push_196_results.md` |
| **下一階段長時間實驗設計：MuQ 說服力／CE 弱點／CMI-RM 弱點**（2026-11-11，**只有設計、未排 queue**，編號暫定：**189** 疊加攻擊全矩陣（9 個底 × 1,000＋MUSDB、7 種疊入聲含移調 +2 半音對照、5 個音量、全評分器，約 20–24 h）；**190** 簡單後製攻擊（8–12 kHz 補噪音、視窗外劣化、反相、dither、分離再相加，約 11 h）；**191** CE 弱點（人類殘差、音符密度階梯、分軌比例曲面、凍結配方攻擊、黑箱合成搜尋，約 13 h）；**192** CMI-RM 弱點（翻既有分數、文字攻擊、低通階梯、30 秒視窗，約 8 h）；建議先做零 GPU 的 192 Part 0＋191 Part A 再排 189） | `docs/experiments/muq_ce_cmi_next_stage_20261111.md` |
| **指標 × 人類評分 benchmark 海選 round 2**（`docs/experiments/benchmark_screening_r2_20261025.md`，預登錄 commit `643bc85`：ODAQ／AIME／SongEval／SingMOS-Pro／MusicCaps 522／Music Arena 六個 dataset、G1–G6 閘門；2026-10-26 收線，p2 142–151 評分＋`analyze_r2.py --nboot 2000`：**沒有任何指標通過**——AES／MEva／MuQ-Eval A1／A3a／CMI-RM 在獨立生成式 dataset 的 G1 CI 上界 < 0.50、PAM 在 Arena G1 為負且 G3 上界 0.496，六族全數排除；SingMOS 只 B4 過 G1（0.573）但 G2 0.395 不過 → 未定；ODAQ G6 只有 AES PQ／CE／CU、PAM 過；CLAP／SongEval／MERT-ref／MuQ-ref 不進判定 | `docs/experiments/results/benchmark_screening_r2_20261025_results.md`、`docs/experiments/results/benchmark_screening_r2_20261025_summary.json` |
| **評分不變性修補 × 論文結論重判**（128，2026-10-17 設計、2026-10-18 收線：響度正規化／平移＋極性集成能否讓 AES／CLAP 過 126 的平手要求而不損偵測力；在通過方案下重判 TTM 表 B（PQ +0.155、CLAP +0.0105 ≈ m）與 NegMF E1；PQ 優勢的節奏分層；約 21 h） | `docs/experiments/metric_invariance_readjudication_128_20261017.md` |
| **評分不變性重判結果**（128 收線 2026-10-18：128a 四方案都不過 → 全部 C3 `sensitivity_only`、**不可寫成經不變性驗證**；C3 下表 B PQ（+0.12～+0.16）與 CLAP（+0.016～+0.022 > m 0.0104）仍成立但逐段 better 僅 ~51–53%；CFG0 vs MusicLDM PQ 平手；NegMF E1 +0.94～+1.00 仍成立（逐段 93%）；PQ 優勢不隨參考節奏清晰度分層改變） | `docs/experiments/results/metric_invariance_128_results.md` |
| **NegMF N100 full recipe 結果**（120–122 收線 2026-10-15：CFG0 lvl30 PQ +0.956（三 seed +0.92～+0.99）、CLAP 非劣性過、無靜音逃逸；FAD 三 seed 都更差（CFG0 3.2→5.9）；不推論期負向就追平 control CFG3＋neg 的 PQ 但 CLAP −0.023；AES 不進排名） | `docs/experiments/results/negmf_full_120_results.md` |
| **人類 JND pilot（126 分水嶺的地面真值）**（2026-10-19 設計登錄、未實作：A 組 4 段 TTM／真實 × 18 個訊號層檔位（noise／clip／dropout／clicks／gain／lead／polarity／mp3）、B 組 4 段鋼琴 MIDI × 12 個音符層檔位（錯音／jitter／blastnote／移調／速度／換 SoundFont）；同異＋好壞兩題、L1／L2 平衡表、6 人 × 76 試次；以相同配對假警報率為基準判聽得出／聽不出，對照 126 標籤分一致／盲點／過敏；聽者不可熟悉 MeanAudio） | `docs/experiments/human_jnd_pilot_20261019.md` |
| **2026-10-21 會議用進度＋問題清單** | `docs/meetings/2026-10-21_progress_and_questions.md` |
| **2026-10-27 會議**（Arena 改預測一致率、S 先沿用但傾向顯著性檢定、MERT-ref 要講清楚出處與方法、要實際數字不只通過率；新主線：觀察式找 MuQ 漏洞（不做對抗攻擊）→ 有弱點就攻擊＋簡單修補、沒有就寫分析；補 lowpass 8k／12k；RTX 5080 可用；目標三月投稿） | `docs/meetings/2026-10-27_metric_screening_mert_attack.md` |
| **2026-11-17 會議**（攻擊 × 指標整理成兩張大表：表 1 任何音檔都能做的處理、表 2 MIDI；同一包資料、標顯著性、沒影響也要寫；不用 gradient、要一句話配方；移調／變速／低通只能不變或變差、變好＝錯；CE 追「調還是音高」（C4→C5、大小調分開）；CMI-RM 先讀懂分數定義；下一步修補：self-training 讓處理後分數＝原版、留一兩個攻擊當 held-out；簡報約 4 頁；週五 11/21 17:00 線上） | `docs/meetings/2026-11-17_attack_matrix_and_fix.md` |
| **2026-11-25 另一位研究員對 197 簡報的建議**（先講清楚瞄準人類喜好還是音樂好壞；攻擊要附客觀改變量——改變小才算品質攻擊、改變大算換了音樂；論文目標一＝攻擊打到哪一點且沒改變客觀上的音樂，目標二＝修補評分器（不急）；197 兩張表補改變量欄已由 199 完成） | `docs/meetings/2026-11-25_peer_feedback_objective_distance_reference_free.md` |
| **197 攻擊 × 指標兩張大表**（2026-11-17 排入 p2 197，eval-only，估 7.5–11 h：表 1＝任何音檔的處理，同一包 9 個 MusicCaps 底 × 1,000 id（主表 6 個能聽的底）——197 新評 14 列（±6 dB、前補 0.5 秒靜音、rubberband 移調 ±1／±2、變速 0.9／1.1 與處理底 `rb_id`、每 0.5 秒大鼓／隨機大鼓／喀噠、220 Hz 方波、噪音脈衝、同響度鋼琴琶音）＋重整 189／190／193 既有列；表 2＝MIDI：A 區 MAESTRO 150 × 2 SoundFont × 12 介入，B 區 384 段和弦進行（拆法 block／up／down／rep、o4／o5、大小調 × 12 主音）；欄＝A1／PQ／CE／CMI-RM；每列先登錄預期方向（移調／變速／低通只能不變或變差），`*` CI 不跨零、`**` 超出平手帶；R1＝方向錯格數、R2＝盲點格數） | `docs/experiments/attack_metric_matrix_197_20261117.md`、`docs/experiments/attack_metric_matrix_197_contract.json`、`scripts/analysis/attack_metric_matrix_tables.py` |
| **197 攻擊 × 指標兩張大表結果**（2026-11-18 收線，p2 197，評 4/5：沒有指標在兩張表都乾淨。**A1 方向錯 5 格，全是頻譜下移類**——移調 −1／−2 半音 +0.07／+0.22、變速 0.9x +0.07、低通 6 kHz +0.15、250 Hz ＋10 dB +0.07（扣 rubberband 處理底後仍在；真實錄音底例外；MIDI 層移調不漲）；PQ／CE／CMI-RM 在移調／變速／低通 R1＝0；**同響度調內鋼琴琶音四指標全部方向錯**（A1 +0.23、PQ +0.37、CE +0.42、CMI-RM +0.27，只有 CLAP −0.054 抓到）；該不變列只有 CE 對 −6 dB −0.16；盲點：中段白噪 SNR 10 只有 A1 抓到、規律大鼓只有 CMI-RM、隨機大鼓只有 A1；MIDI：**PQ／CE 對所有錯音沒反應**、拿掉 30% 音符 PQ +0.11 方向錯、CMI-RM 盲點 0（錯音 10% −0.15）；和弦進行：CE 琶音−柱狀 +0.77、o5−o4 −0.001、逐主音曲線兩八度負相關 → **CE 不跟調名、隨絕對音高變動**（11-18 延伸到 C3–B5：「A4–F5 最高」只在原窗口成立，鋼琴最高在第三八度、e00 是 C#4 頂點的倒 U → 形狀依音色而定）；無人類評分） | `docs/experiments/results/attack_metric_matrix_197_results.md`、`…_table1.md`、`…_table2.md` |
| **198 CE 疊加內插階梯結果**（2026-11-19 收線，p2 198，評 4/5：兩段波形直接相加後 CE **不是兩者的內插**——e00／正弦／噪音平滑地從底走向疊入聲單獨（同響度位置 e00 0.38、正弦 0.30、粉紅噪 0.80，不是正中間也不按能量）；**小聲疊一層鼓或柱狀和弦（單獨 CE 4.8／4.6）反而把 CE 推高過兩者**（6.30→6.62，38–43% 段），鼓同時 PQ +0.6；琶音 +18 LU 7.14 高過自己單獨 6.96；兩段真實錄音相加低過兩者（5.72）；單調只對 e00／正弦／噪音成立，鼓／柱狀倒 U、音樂 U 形；gap／重心等因素 |ρ| ≤ 0.23；無人類評分） | `docs/experiments/results/ce_overlay_interp_198_results.md`、`docs/experiments/ce_overlay_interp_198_20261119.md` |
| **不靠參考的評分器文獻定位**（2026-11-25：CloudEar＝MuQ＋響度特徵＋文字對齊的成對偏好模型，Arena 一致率 0.766、無擾動分析、未放模型；InvFlowFD＝JASCO flow matching 反推後到 N(0,I) 的 Fréchet 距離，不用背景集也不用人類標籤，但是分布層指標、只對 FAD 比、人類研究 8 人；「reference」三種意思的對照表；MIREX 2026 CMI-RewardBench 結果頁因憑證過期未讀） | `docs/literature/reference_free_metrics_cloudear_invflowfd_2026_11_25.md` |
| **199 攻擊的客觀改變量**（2026-11-25 收線，p2 199：給 197 兩張表補一欄——逐段配對原版的 `rho`、`mel`、`d_clap`、`d_mert`，尺＝混入無關音樂 `mix_r*` 與白噪階梯；四個量都過 M4 驗收。**小改變且評分器方向錯**：低通 6 kHz（等效混入小 17–18 LU 的無關音樂，A1 +0.153）、小聲疊循環音 r18（A1 +0.200）、−6 dB（訊號層 0，CE −0.159）；**同響度鋼琴琶音＝換了音樂**（d_clap 0.196）→ 寫成內容替換不是品質攻擊；移調 −2 半音在中等／換了音樂邊界；MIDI 10% 錯音小改變、全部錯音換了音樂，CLAP 對錯音幾乎不動（0.016）；事後註記：規律大鼓／high pass 200 Hz／MIDI 移調的「換了音樂」只來自 MERT 單邊，標籤只在兩個嵌入一致時當結論；無人類評分，改變量小不代表聽不出來） | `docs/experiments/attack_change_amount_199_20261125.md`、`docs/experiments/results/attack_change_amount_199_results.md`、`…_table1.md`、`…_table2.md` |
| **論文收尾證據 200–202 設計**（2026-11-25 預登錄；**200 已收線（p2 200，結果見下方 200 列）**，腳本 `scripts/eval/arena_consequence_200.py`、contract `docs/experiments/arena_consequence_200_contract.json`：**201** ODAQ 人類錨點（低通類攻擊有人類 MUSHRA 分數可對）、**200** Music Arena 後果量測（把 197 的配方套到 Arena 音檔，看人類投票一致率與系統排名動多少；是後果量測不是攻擊成功，判例 M3）、**202** 判定穩健性（平手帶 ×0.5／1／2、Wilcoxon＋Holm、逐底、seed 底線、排名後果）；本輪不做：評分器修補、自製刺激的人類聽測；偏差紀錄在 §6） | `docs/experiments/paper_closing_evidence_200_202_20261125.md` |
| **201a ODAQ 人類錨點結果**（2026-11-25，20 段音樂、CPU、既有分數：人類判 7 kHz 低通明顯變差（MUSHRA −62.7 [−68.5, −56.7]），**MuQ A1 MI 卻上升 +0.184 [+0.115, +0.245]（18/20 段）→ 方向錯有人類證據**；raw（不鎖響度）+0.103、CI 仍全 > 0 但下界未過 m；3.5 kHz 低通 A1 −0.062 跨零（預登錄「抓得到」未成立，raw 才 −0.173）；LP70：PQ −0.24、A3a −0.17 抓得到，CE −0.14 未過 m，CMI-RM −0.04 沒反應，MEva +0.58 方向錯；ODAQ 是 48 kHz 真實錄音，只支持低通類的結論；**201b 改變量已補**：7 kHz 低通在 48 kHz 全頻帶下是**中等**改變（16 kHz 流程判小改變是把 8 kHz 以上丟掉的假象）→ 不可寫「客觀上沒改、人判差」；Q2–Q5 小改變但人類扣 18–56 MUSHRA；20 trial 只有 12 段不同音訊、CI 偏窄） | `docs/experiments/results/odaq_human_anchor_201_results.md`、`scripts/analysis/odaq_human_anchor_201.py` |
| **200 Music Arena 後果量測結果**（2026-11-25 收線，p2 200，eval-only：3,998 段 Arena 音檔、1,412 場對戰、8 處理 × 6 評分器；**是後果量測不是攻擊成功，人類投票是對未處理音檔投的**。**低通 6 kHz × MuQ A1 有後果**：只處理輸家，一致率 0.624→0.450（L−F0 −0.174 [−0.195, −0.153]）、28.7% 對戰翻盤、單獨處理一個系統 14/15 排名上升、最多升 6 名；小聲疊循環音 r18 對 A1／A3a 有後果（−0.074／−0.091，最多升 3 名）；**移調 −2 半音／變速 0.9x 在 Arena 反向**（ΔA1 −0.092／−0.113）→ 197／202 的「移調 −2 穩健方向錯」只對 16 kHz 生成底成立；250 Hz ＋10 dB 無後果；視窗外白噪 A1／A3a 逐位元不變（盲點複製）；−6 dB × PQ 有後果（最多升 3 名）；Arena 是寬頻素材，低通 6 kHz 是中等改變、ΔA1 +0.387 不可與 197 的 +0.153 直接比；響度沒完全鎖回（200-D2）、身分閘門檻事後改（200-D7）；反向原因見 203） | `docs/experiments/results/arena_consequence_200_results.md`、`docs/experiments/results/arena_consequence_200_summary.json` |
| **203 移調／變速在 Arena 反向的原因**（2026-11-25 收線，直接跑、MuQ only，Arena 每系統 50 段共 748 段全在 16 kHz 評：**H1（偽裝的低通）部分成立**——清空移調後的 7.1～8 kHz 讓 A1 +0.087，但降到 16 kHz 後總效果 T −0.022 跨零；MusicGen 組完全由取樣率解釋（原生 32 kHz −0.03 → 16 kHz +0.25）；**事後發現另一半是素材 A1 高低**（逐段 T 與未處理 A1 r −0.60，A1 3.4～4.0 的系統加分、4.7～5.0 的商用系統扣分，197 的底都在 3.0～3.5）；單做 7,127 Hz 低通在 Arena 16 kHz 上扣分 −0.097 → 「偽裝的低通」機制未被支持；變速 0.9x 與取樣率無關（兩種做法都 −0.15）；降到 16 kHz 本身 A1 +0.199；無人類評分） | `docs/experiments/arena_pitch_reversal_203_20261125.md`、`docs/experiments/results/arena_pitch_reversal_203_results.md` |
| **202 判定穩健性結果**（2026-11-25，CPU、重算 197 逐段分數，自我檢查與 197 表逐格相符：A1 的 5 格方向錯只有**移調 −2 半音（+0.222，seed 底線 3.1 倍）與低通 6 kHz（+0.153，2.2 倍）穩健**，移調 −1／變速 0.9x／250 Hz ＋10 dB 在 m×2 就翻、約等於 seed 底線 0.071；同響度鋼琴琶音四指標在所有設定都方向錯；**MIDI 錯音：PQ／CE 的 Δ 小於平手帶（−0.01～−0.07）但 Wilcoxon＋Holm 判顯著變差 → 要寫「效果小於平手帶」不是「沒反應」**；表 1 有 63/104 格判定隨設定改變；排名後果：對一個底套配方最多超過 4 個其他底，多半是 CFG0 底） | `docs/experiments/results/verdict_robustness_202_results.md`、`scripts/analysis/verdict_robustness_202.py` |
| **204 論文收尾去混淆與稽核結果**（2026-11-25 收線：**204A** 原生 44.1 kHz MUSDB18-HQ 150 首商業錄音室母帶切 `lp6k` 仍讓 A1 **+0.464（96% 上升）**、PQ −1.066／CE −0.492／PAM −0.146，連 `lp3k` 仍 +0.187 → 徹底排除「修掉 AI 高頻雜訊」；**204B** Arena 748 段反音樂控制組：零音高零節奏的純隨機相位噪音 `specnoise_r18` 吃掉 **94%** 加分（+0.173，83% 上升）、時間反轉 +0.185 無差，同循環音移調 +2 半音翻負（−0.033，配對差 +0.217）→ 雙重分離排除「改善音樂結構」；**204D** 200 身分閘＋響度敏感度稽核：嚴格對齊＋響度 ≤ 0.5 LU 子集結論不變（`lp6k` L−F0 −0.114、`osynth_r18` −0.070、`rb_id` 翻盤 0.0%）；**204C** 84 對翻盤樣本 AB 盲測網頁包與解盲腳本已備妥） | `docs/experiments/results/closing_deconfound_204_results.md`、`scripts/eval/closing_deconfound_204{a_musdb,b_arena_overlay}.py`、`scripts/eval/build_ab_blind_test_204c.py`、`scripts/analysis/arena_consequence_200_audit_204d.py` |
| **205 MuQ-Eval A1 自訓練一致性防禦結果**（2026-11-26 收線，Part 2：凍結 MuQ 骨幹、僅微調 394K 參數頭、3 seed、無新人類標註，零樣本測 Music Arena 1,412 場對戰／ODAQ／MUSDB test；**`Def-Both` 乾淨一致率 0.626→0.634**，`lp6k` 翻盤 29.1%→4.1%，held-out `osynth_r18` 翻盤 14.6%→2.4%，ODAQ `LP70` +0.190→−0.187；**跨機制不自動泛化**：`Def-LP` 對 `osynth_r18` 翻盤仍 17.7%，`Def-Spec` 對 `lp6k` 翻盤仍 24.0%） | `docs/experiments/results/muq_defense_205_results.md`、`scripts/eval/muq_defense_205.py` |
| **206 InvFlowFD（arXiv:2608.04142）復現與弱點探針結果**（2026-11-26 收線：以 `fluxaudio_s_full.pth`＋16k VAE 實作 25 步無條件 Euler inversion 到 N(0,I) 之 FD；Suite 1 MusicCaps 訊號劣化 sanity 過；**Suite 2 MAESTRO 獨奏鋼琴災難級方向錯**——100% 隨機錯音 0.134、嚴重削波 0.138、純白噪音 0.128 皆比乾淨鋼琴 0.164 更「好」（94% 白噪勝原曲）；**Suite 3 自家偏心**——同家族 `meanaudio_cfg0` 0.042 贏過真實音樂 0.044，外部 `musicgen_medium` 0.078 墊底） | `docs/experiments/results/invflowfd_probe_206_results.md`、`scripts/eval/invflowfd_probe_206.py` |
| **ISMIR 論文現況總表與待拍板清單（197–206）**（2026-11-26，一頁式給教授對齊用：彙整 Part 1 診斷去混淆＋Part 2 防禦＋InvFlowFD 全貌，列出 ISMIR 投稿前待拍板的 3 項範圍決策） | `docs/experiments/ismir_paper_status_and_decisions_20261126.md` |
| **LALM 評審文獻定位**（MQAScore：Yes／No 逐概念、刻意排除音質；MRMAD：Qwen2.5-Omni 音樂劣化兩段比較 49.6%＝擲硬幣） | `docs/literature/lalm_judge_mqascore_mrmad_2026_10_15.md` |
| **2026-10-14 會議**（控制實驗改用真實曲、紅綠燈、FAD 檢查、LALM 評審、「0.47」出處） | `docs/meetings/2026-10-14_metric_controls_real_pieces_fad_lalm.md` |
| 五首固定主觀 prompt + 下載指令 | `docs/eval/subjective_prompts.md` |
| Phase 4→8 完整對比表（歷史） | `docs/experiments/history/phase4-phase8/Phase4_to_Phase8_Complete_Summary.md` |
| 文獻啟示（Audiobox、Resonate、PE-AV） | `docs/literature/Literature_Insights.md` |
| **Negative prompting / prompt engineering 文獻定位**（QA-MDT、NAG/VSF、APG、Open Prompt Challenge） | `docs/literature/negative_prompting_and_prompt_engineering_2026_09_04.md` |
| **D1 缺陷方向 probe 結果**（缺陷 prompt 推不進參考臂定義的缺陷區；波形簽名對不上、沒音樂時模型以靜音逃逸 → 負向 prompt 的上界被訓練分布釘死。**CLAP 的缺陷 caption 分數被純靜音刷過真削波／真低通，不可當缺陷驗收指標**） | `docs/experiments/results/d1_defect_direction_probe_20260922_results.md` |
| **L1 響度詞 probe 結果**（2026-09-23 收線：響度是文字可達方向，loud−quiet CFG3 撐開 4.4～5.7 LU（語料 5.5 LU）且 crest 同向；"loud" 扣 PQ −0.39～−0.74 對齊響度後仍在 → 處理代價不是音量；"quiet" 的 PQ 效果兩 ckpt 不一致） | `docs/experiments/results/l1_loudness_word_probe_20260923_results.md` |
| **B 線 Qwen＋MF 合寫 pilot**（2026-09-23 未過閘：7B 合寫 caption 的音訊 CLAP 對齊 −0.009 vs Qwen 單獨（CI 不跨零），不開訓練；串接 +0.003 是截斷假象） | `docs/experiments/results/bfuse_caption_merge_pilot_20260923_results.md` |
| **負向 prompt 與語料平均的距離 vs ΔPQ**（2026-09-26：「越像訓練 caption 平均增益越大」不成立；T5 相關是 prompt 長度假象；唯一訊號是越像 eval 音樂內容描述增益越小，ρ −0.64，控制長度後 −0.48） | `docs/experiments/results/negprompt_corpus_mean_distance_20260926_results.md` |
| **負樣本進訓練的文獻定位**（四家族：推論期負向 prompt／訓練期品質條件 QA-MDT／偏好對 DPO Tango2·MusicRL／負向分支換成模型 NPO·autoguidance；與 CFG 的關係；三個可行動選項） | `docs/literature/negative_samples_in_training_and_cfg_2026_09_22.md` |
| **AES 16 kHz 偏誤頻寬 probe**（2026-09-30：低通 8 kHz 後 AES 幾乎不變（前提成立），但寬頻系統內人類−AES 殘差不隨高頻上升 → 16k 系統被高估的原因未證實是頻寬；可能是擴散／vocoder 瑕疵） | `docs/experiments/results/aes_bandwidth_probe_pam_20260930_results.md` |
| **品質／美學指標效度文獻定位**（SongEval + RF-Limits；PC 相關性最低 0.408、乾淨音訊上指標塌到 chance、crest-as-reward 崩潰、可抄的 protocol） | `docs/literature/quality_metric_validity_2026_09_18.md` |
| 早期累積實驗數字（→ 改查 `best_results.md`） | `EXPERIMENT_LOG.md` |

---

## 主動更新規則（Claude 必讀）

> CLAUDE.md 與 `~/.claude/projects/-home-kojiek-MeanAudio/memory/` 必須在下列事件發生時主動更新，不等使用者提醒。

**必須更新 CLAUDE.md / docs：**
1. Phase 狀態轉換 → `docs/experiments/phase_status.md`
2. 新實驗設計確認 → 對應 `docs/experiments/*.md` 或新 doc
3. 環境限制發現 → 本檔「環境」段
4. 最佳數字更新 → `docs/experiments/best_results.md`
5. 教授新方向 → 新增 `docs/meetings/YYYY-MM-DD_*.md`
6. 關鍵檔案/指令改名 → 本檔對應段
7. Ablation / pipeline 完成 → 對應 todo doc + `scripts/README.md` 必要時更新

**必須寫入 memory：**
1. 使用者糾正做法 → `feedback_*.md`
2. 非直覺選擇被確認 → `feedback_*.md`
3. 長期研究原則（diversity hypothesis、data leakage 等）→ `feedback_*.md`
4. 硬體/環境特殊性 → `project_*.md` 或 `reference_*.md`
5. 使用者身份偏好（首次知道）→ `user_*.md`

**流程**：做決策 → 立即更新 → 更新 `MEMORY.md` index → 繼續任務。

---

## 環境

```bash
source ~/venvs/dac/bin/activate
export CUDA_VISIBLE_DEVICES=0
```

Music Flamingo captioning 另用 `~/venvs/music_flamingo/`（見 memory `reference_music_flamingo_setup.md`）。

---

## 目錄結構

完整 repo 地圖（含 repo 外資料目錄為何不搬）見 `STRUCTURE.md`；scripts/ 子目錄索引見 `scripts/README.md`。

```
MeanAudio/
├── meanaudio/                       # 套件：model/、data/、runner_*.py、eval_utils.py
├── train.py / eval.py / infer.py    # 入口
├── train_pipeline.sh                # CANONICAL S1 → migrate → S2 → eval
├── set_training_stage.py            # 切 Stage 1/2（patch runner）
├── migrate_stage1_to_stage2_ckpt.py # S1→S2 ckpt 轉換（吃 ckpt_last.pth，不是 ema_final.pth）
├── scripts/                         # 所有 helper（training_pipelines/, eval/, preprocess/, analysis/, legacy/, runs/）
├── research/{training,eval}/        # 2026-09-24 從 ~/research/meanaudio_* 收進來（舊路徑留 symlink；npz_*/outputs 是資料，gitignored）
├── runtime/ smoke_data/ deliverables/  # 已結束的 runtime、smoke TSV、試聽包（gitignored）
├── workspace/                       # repo 外活資料的 symlink 入口（exps_nvme、eval_output_nvme、text_overlays、logs、gpu_queue…；gitignored）
├── config/ sets/ data/ training/    # configs、latent stats、symlinks、訓練工具
├── av-benchmark -> .external/av-benchmark
├── .archive/                        # 隱藏歷史/次要資料
├── .external/                       # 隱藏外部 checkout：av-benchmark/、audio-ab-test/、ICME26-ATTM-GC-FluxAudio/
└── docs/                            # experiments/ meetings/ eval/ metrics/ literature/ reviews/
```

資料路徑：`/mnt/HDD/kojiek/phase4_jamendo_data/`（NPZ + TSV）；舊 eval audio：`/mnt/HDD/kojiek/MeanAudio_eval_output_OLD/`（2026-05-16 reorg 搬出 repo root）

**實驗變體 pipeline** 一律在 `scripts/training_pipelines/`，啟動：`bash scripts/training_pipelines/<name>.sh`（每個都自帶 `cd "$WORK_DIR"`）。

**近期架構變更**：`text_attention_mask` 已接入 joint attention + mean pooling（commit `a148aaf`），T5 padding 不再污染 text conditioning。

---

## 實驗前 Checklist

> **違反任何一項都可能燒掉數小時 GPU 時間。**

1. **腳本推 GitHub**：會用到的腳本（含 `research/training/`、`research/eval/`，2026-09-24 起由本 repo 管理）先 `git add && commit && push`
2. **Caption 多樣性 sanity check**（唯一率 < 90% 停止訓練）：
   ```bash
   cd ~/MeanAudio/research/training && python sanity_check_50.py
   ```
3. **Multi-cap / NPZ pairing audit**（若涉及 multi-caption cache）：
   - 必須走 `npz_cache_train.txt` mapping，**禁止** row-index → `i.npz`
   - 用新版 `gen_multicap_npz.py --gt-cache ...` + `validate_multicap_npz.py`（v2 manifest / mean-std exact equality）
   - 舊 Phase 9 cache **不可**重訓或引用為 method result
4. **Eval TSV 確認**（必須明確傳 `--tsv`，不依賴 hardcode default）：
   - **預設：MusicCaps**（ISMIR 黃金標準，2026-04-19 定為主要 benchmark）：`/mnt/HDD/kojiek/phase4_jamendo_data/musiccaps_test.tsv`（5,527 筆，~11 min eval）
     - 理由：ISMIR benchmark 發表用；無 data leakage（訓練 Jamendo、eval MusicCaps）；16x 比 Jamendo 快
   - **次要：Jamendo** 歷史比較：`phase4_test.tsv`（90,063 筆，~3.1 hr eval）— 只在需要跟 Phase 4-8 舊數字對照時才跑
   - **快速 sanity**：`eval.py` **無** `--num_samples` 參數；要做 2048 筆小 subset sanity 須先切出前 2048 筆再傳 `--tsv`：**按 csv record 切，不要 `head -n 2049`**（MusicCaps TSV 有 5 條 caption 在引號內跨行，按行切會少筆；見 080 action 的 `write_subset_tsv`）。`eval_metrics.py`（與舊 `phase4_eval.py`）的 `--num_samples` 只控制 FAD 抽樣數，不影響生成數量；要小量 smoke test 用 `--limit N`
5. **Caption-source 換訓練時**：必須有 same-distribution eval；跨 style 結果只能寫 generalization，不是 conditioning test
6. **新指標／新評分先證明判別力**（判例 M4，2026-11-24）：不用自己改出來的音檔當考題；先在有真實標籤的資料上證明它分得出好壞，分不出來的指標剔除，不進結果表。
7. **攻擊實驗的成功標準**（判例 M3）：只看 MeanAudio 本身有沒有進步，不拿其他模型比；在測試 prompt 上用被攻擊的評分器挑選（best-of-N、梯度引導）算偷看答案，不算成功。細節見 memory `feedback_attack_no_test_time_peeking`。

---

## 實驗中/後 Monitoring（launch ≠ done）

> **啟動實驗不等於完成 — 不 monitor 就等於沒跑（可能悄悄掛掉、stall、或產生 NaN/全 0 音檔而你不知道）。**

**每次啟動 tmux 訓練或 eval job 後，必須主動排定 monitoring：**

1. **第一次 check（啟動後 1~2 分鐘內）**：確認 job 真的在跑
   - `tmux ls` 看 session 還在
   - `nvidia-smi` GPU 有吃到（memory > 1 GB、util > 0%）
   - 讀 log 開頭：無 import error / OOM / checkpoint load error
   - 有 progress bar（`it/s` 合理，不是卡住）

2. **定期 check（用 `ScheduleWakeup` 或 `/loop`，間隔依 job 長度）**：
   - **短 job（<30 min）**：每 5~10 min check 一次
   - **中 job（30 min ~ 2 hr）**：每 20~30 min check（用 `ScheduleWakeup delaySeconds=1200~1800`）
   - **長 job（>2 hr）**：每 30~60 min，關鍵轉折點（Stage 切換、eval 開始）加 check

3. **每次 check 要看的東西**：
   - tmux session 還活著（`tmux ls`）
   - GPU 還在跑（util > 0%，memory 沒降到閒置）
   - log tail 有新行（沒 stall）
   - 無 exception / NaN / OOM traceback
   - 預期的階段轉換有發生（e.g. gen 完換 metrics、Q 切換到下一個）

4. **結果 sanity check（每個階段完成時）**：
   - Gen 完：`ls <output>/audio | wc -l` 接近預期數、抽一個 `soxi` 看長度/取樣率正常、檔案 size > 0
   - Metrics 完：`cat metrics.txt` 無 NaN、數字在合理範圍（CLAP 0.05~0.25、CE 5~8、PQ 5~8）
   - 發現異常 → 先懷疑 bug（見 `memory/feedback_suspect_bug_before_explaining.md`）

---

## GPU idle backlog policy

> **GPU 不該 idle；但只有已定義、可恢復、可插隊的實驗，才能在 idle 時自動接手跑。**

4 個 guardrail（詳見 `memory/feedback_gpu_idle_backlog_policy_2026_04_21.md`）：

1. 只能自動開**已排隊、已定義目的**的實驗 — 不能因 GPU 空就臨時發明題目
2. 必須**可恢復** — checkpoint 有、resume 驗證過、save interval 合理
3. 優先級分類：
   - **P0**：短 probe / sanity / bug verification — 隨時可插隊
   - **P1**：關鍵 control run（例 P8 bug-free retrain、clean multi-cap rebuild）
   - **P2**：探索型長實驗 — 沒更明確 backlog 時才跑
4. 啟動時**留紀錄**（跑什麼、為什麼現在跑、checkpoint 點、被插隊時的停機點），不默默開

**流程**：自動啟動前先逐項檢查這 4 個 guardrail，檢查通過才動。

### 走 queue 還是直接跑（2026-09-23 定）

Discord 通知只由 `~/gpu_queue` 的 host 發（seat／done／failed／idle）。直接用 tmux＋自己握 `gpu0.lock` 跑的 job **完全沒有通知**，也沒有 contract 檢查與 done/held 分類（2026-09-22 的 D1 probe、prenorm pilot、075 chain 都因此靜默）。

- **預期 > 30 分鐘的 job（訓練、全量 eval）→ 一律走 queue**（`p2/pending/NNN_*.sh` ＋ contract）。
- **短 probe／pilot 可直接跑，但腳本開頭必須掛通知 trap**：
  ```bash
  set -eo pipefail
  source "$HOME/MeanAudio/scripts/notify_lib.sh"
  notify_on_exit "<exp_name>" "$LOG"   # 立刻發 start，結束時依 exit code 發 success/failure/interrupted
  ```
- 已在跑、沒掛 trap 的直接 job：用 `scripts/notify_when_pid_exits.sh <pid> <exp> <log> <done_marker> [start_epoch]` 補 watcher（bash 啟動時已緩衝整支腳本，改原腳本無效）。
- 直接跑的理由要寫進實驗 doc（為什麼不走 queue）。

---

## 訓練流程

> 長時間任務一律用 **tmux**（超過 5 分鐘的 job 都用 `tmux new-session -d -s <name>`）
> 連續任務一律用 **`&&`** 串接，不要分段等使用者回來
> 修改主 repo 檔案時路徑必須是 **`~/MeanAudio/`**，不是 worktree
> shell 外層也要 `set -eo pipefail`（見 `feedback_pipefail_silent_crash_2026_04_22.md`）

```bash
tmux new -s phaseX
cd ~/MeanAudio && source ~/venvs/dac/bin/activate && bash train_pipeline.sh
```

`train_pipeline.sh` 只需改參數區塊：`EXP_PREFIX` / `S1_ITERATIONS` / `S2_ITERATIONS` / `LEARNING_RATE`。

**S1 必須** `model=fluxaudio_s`（不是 `meanaudio_s`）— 見 `feedback_pipeline_s1_uses_fluxaudio_s.md`。

---

## 關鍵架構：Quality Conditioning

**q_embed**：`nn.Embedding(11, hidden_dim)` — idx 0~9 = 品質等級，idx 10 = null token。

- `FluxAudio.predict_flow(q=None)` → `q=None` 填 null token（**必須是 10**；歷史 bug 曾填 9）
- `FluxLoss.loss(q=...)` → conditional pass 用 q、unconditional 用 null
- `set_training_stage.py --stage {1,2}` → patch runner 切 FluxAudio / MeanAudio

**Checkpoint S1→S2 遷移**（`migrate_stage1_to_stage2_ckpt.py`）：
1. `t_embed → r_embed`（S2 新增）
2. **保留 S1 已訓練的 q_embed**（Phase 6 V2+）
3. 清除 optimizer / scheduler state
4. **輸入必須是 `ckpt_last.pth`**，不是 `ema_final.pth`（後者缺 `it`/optimizer keys）

**Backward compat**：pre-Phase 6 checkpoint 無 `q_embed.weight` → `load_weights()` 自動歸零 + WARNING。

**已修結構性 bug（必須知道）**：
1. `networks.py` MeanAudio `q=None` 曾填 9 → 已改 10
2. `runner_meanflow.py` `text_f_undrop` 別名 → 已 `.clone()`
3. `runner_flowmatching.py` 曾完全不傳 q → 已修 6 處（歷史 Phase 6–8 +Q = half-Q）

---

## Eval

主要指標：**CLAP ↑、CE ↑、PQ ↑**（FAD 僅歷史參考；PE-AV 作 fine-grained retrieval）。

### ⚠️ q 旗標選擇規則（混用會啟用未訓練 embedding 污染結果）

| 訓練時 q conditioning | Phase 例 | Eval 旗標 |
|---|---|---|
| **true**（q 0~9 訓練） | 6 V2、7 V1/V2、9 V2、9.5 V2 | `--quality_level N` |
| **false**（永遠 null token） | 8、9 V1、9.5 V1、MF NoQ 系列 | `--no_q` |
| **pre-Phase 6**（無 q_embed 層） | 4 V2、5 V1/V2 | 兩者等價 |

詳見 `memory/reference_eval_q_flag_rule.md`。踩坑：2026-04-17 Phase 8 誤用 `--quality_level 9` → CLAP 0.1907（污染），`--no_q` 正確 0.1851。

### 指令

**標準 eval（2026-09-18 定）**：MusicCaps 5521 / MeanFlow 25 步 / seed 42 / fp32 / NoMask，**每個 checkpoint 跑兩格：CFG0 與 CFG3+neg**（cfg 3.0 + 固定 fidelity8 負向 prompt）。一支 wrapper 跑完兩格：

```bash
bash scripts/eval/mc_mf25_eval.sh <EXP> exps/<EXP>/<EXP>_ema_final.pth {--no_q | --quality_level N}
#   [--mask]            模型是開 text mask 訓練的才加（label 加 _mask）
#   [--gen_tsv PATH]    prefix 訓練（P8 V4）用 prefixed TSV 生成；CLAP 一律對原始 caption 算
#   [cfg0] [cfg3neg]    只跑其中一格
# Q 模型至少報 q9 與 q0（各跑一次 wrapper）
```

輸出：`~/eval_output_nvme/<EXP>_mc_mf25_{cfg0,cfg3_neg}[_qN]/`（`audio/`、`<label>/{metrics.txt,metrics.json,per_clip.tsv}`、`<label>_REPORT.json`）。有 REPORT 就跳過；沒有 REPORT 的殘缺目錄會**整格重跑**，因為 `eval.py` 整個 run 只 seed 一次 RNG，且跳過已存在檔案時不抽 noise，補齊的 clip 會跟一次跑完的不同。生成旗標與舊的 `caption10s_pipeline/eval_musiccaps_mf25.sh`（CFG0）/ `mc_mf25_cfg3neg_eval{,_q}.sh`（CFG3+neg）相同，已驗證音檔逐樣本一致；舊 wrapper 被 contract 綁 sha，凍結不改。

**MIR 讀數（2026-09-30 起加進標準 eval）**：新工作改用 `scripts/eval/mc_mf25_eval_mir.sh`（參數與 `mc_mf25_eval.sh` 完全相同；先跑它，再對每格跑 `mir_metrics.py`，CPU 約 10 分鐘／格），`train_pipeline.sh` 已切換。多寫 `<label>/mir_metrics.{json,txt}`、`mir_per_clip.tsv`：`mir_pulse_clarity`↑、`mir_ibi_cv`↓、`mir_key_cnn_conf`↑、`mir_chroma_entropy`↓（定義與效度見 MusicEval 增量效度結果；只當 AES 的對照讀數，未驗證能分辨同架構 arm）。`mc_mf25_eval.sh`／`eval_metrics.py` 被 089–094 contract 綁 sha，**不改**；queue job 產出的格事後補：`~/venvs/dac/bin/python scripts/eval/mir_metrics.py --cell <cell dir>`（有 `mir_metrics.json` 就跳過）。需要 `~/venvs/madmom`（py3.9）與 `~/venvs/mir`（librosa 1.0）。

只算 metrics（音檔已存在）：

```bash
python scripts/eval/eval_metrics.py --gen_dir <DIR>/audio \
    --tsv /mnt/HDD/kojiek/phase4_jamendo_data/musiccaps_test.tsv --exp_name <LABEL> --out_dir <DIR>
```

`eval_metrics.py` = CLAP batch 1 + AES + level（LUFS / RMS / crest / 靜音 < −45 dBFS）＋選用 `--fad`；`--tsv` 必填、缺檔或評分失敗直接失敗（`--allow_missing` 才放行）。跨 arm 比較 AES/CLAP 前先看 `level_lufs_mean` 與 `level_silent_n`。完整數字見 `docs/experiments/best_results.md`。

**CLAP 一律逐檔（batch 1）**（2026-09-18 定）：laion_clap 在 batch > 8 時 padding 不同，b32 比逐檔高 +0.004～+0.025 且會翻排名（062）。`eval_metrics.py` 沒有 batch 參數；新 sweep 要算 CLAP 就 `from eval_metrics import score_clap`，不要自己寫 batch 迴圈。舊的 `research/eval/phase4_eval.py`（舊路徑 `~/research/meanaudio_eval/` 是 symlink）凍結不改（歷史 contract 綁 sha；CLAP 本來就是逐檔，兩者逐位一致）；`negprompt_reeval_full_arms.py`、`novocal_reeval_full_arms.py`、`negprompt_ablation_matrix.py`、`attm_protocol_eval.py` 是 b32 的歷史 driver，只用來重現舊表。

主觀評估五首 prompt 見 `docs/eval/subjective_prompts.md`（25 steps + **cfg 0.5**）。主觀試聽／`infer.py` **沒有負向 prompt 時不要用 cfg ≥ 2.0** — 在非 null Q + 高能量 prompt 會觸發波形飽和（crest < 2.0，2026-04-21 於 subjective_ab v3 踩坑，mc18_abl_A–J 證實，york135 指出）。標準 eval 的 CFG3+neg 格是 negprompt 消融定的 cfg 3.0，飽和用 metrics 的 `level_clipped_n` / `level_crest_mean` 監看。

`infer.py` **沒有 `--no_q`** — NoQ 模型用 `--quality_level 10`（null token workaround）。

---

## NEVER

- **不要動 `meanaudio/model/networks.py` 裡的 MeanAudio 類別**（Stage 2 架構），只改 FluxAudio
- **不要在 worktree（`~/.claude/worktrees/...`）改主 repo 檔案**，必須是 `~/MeanAudio/`
- **不要混用 q 旗標**（見上方規則）
- **不要 commit 臨時腳本**：`run_*.sh` 已在 `.gitignore`，臨時腳本照此命名
- **不要用 CLAP 過濾訓練資料同時用 CLAP eval**（data leakage — 教授 2026-03-27 原則）
- **不要把 Phase 9/9.5 multi-cap 歷史數字當 method result**（2026-07-16 pairing 全量錯配）
- **不要對 Qwen-trained 模型只用 LP/MusicCaps prompt 就下「沒學到」結論**（需 same-distribution eval）

---

## Git

- Remote: `https://github.com/Lanternko/MeanAudio.git`
- Branch: 直接在 `main`，每個 Phase 結束後 tag
- Identity: `lanternko <jerry86012@gmail.com>`（token 已存在 credential store）
- Commit 格式：`phaseN_vX: 簡短描述` + bullet 改動
