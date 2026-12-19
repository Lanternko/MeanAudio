# MeanAudio 模型與訓練查詢

以下保留模型沿革、資料位置與研究限制。執行前依 [AGENTS.md](../AGENTS.md) 和對應契約核對環境、授權與資源。路徑以專案根目錄為準。

## 目錄結構

完整 repo 地圖（含 repo 外資料目錄為何不搬）見 `STRUCTURE.md`；scripts/ 子目錄索引見 `scripts/README.md`。

```
MeanAudio/
├── meanaudio/                       # 套件：model/、data/、runner_*.py、eval_utils.py
├── train.py / eval.py / infer.py    # 入口
├── train_pipeline.sh                # historical S1 → migrate → S2 → eval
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

**實驗變體 pipeline** 一律在 `scripts/training_pipelines/`，歷史呼叫形式為 `bash scripts/training_pipelines/<name>.sh`（每個都自帶 `cd "$WORK_DIR"`）。

**近期架構變更**：`text_attention_mask` 已接入 joint attention + mean pooling（commit `a148aaf`），T5 padding 不再污染 text conditioning。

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

### ⚠️ q 旗標選擇規則（混用會啟用未訓練 embedding 污染結果）

| 訓練時 q conditioning | Phase 例 | Eval 旗標 |
|---|---|---|
| **true**（q 0~9 訓練） | 6 V2、7 V1/V2、9 V2、9.5 V2 | `--quality_level N` |
| **false**（永遠 null token） | 8、9 V1、9.5 V1、MF NoQ 系列 | `--no_q` |
| **pre-Phase 6**（無 q_embed 層） | 4 V2、5 V1/V2 | 兩者等價 |

詳見 `memory/reference_eval_q_flag_rule.md`。踩坑：2026-04-17 Phase 8 誤用 `--quality_level 9` → CLAP 0.1907（污染），`--no_q` 正確 0.1851。

**CLAP 一律逐檔（batch 1）**（2026-09-18 定）：laion_clap 在 batch > 8 時 padding 不同，b32 比逐檔高 +0.004～+0.025 且會翻排名（062）。`eval_metrics.py` 沒有 batch 參數；新 sweep 要算 CLAP 就 `from eval_metrics import score_clap`，不要自己寫 batch 迴圈。舊的 `research/eval/phase4_eval.py`（舊路徑 `~/research/meanaudio_eval/` 是 symlink）凍結不改（歷史 contract 綁 sha；CLAP 本來就是逐檔，兩者逐位一致）；`negprompt_reeval_full_arms.py`、`novocal_reeval_full_arms.py`、`negprompt_ablation_matrix.py`、`attm_protocol_eval.py` 是 b32 的歷史 driver，只用來重現舊表。

主觀評估五首 prompt 見 `docs/eval/subjective_prompts.md`（25 steps + **cfg 0.5**）。主觀試聽／`infer.py` **沒有負向 prompt 時不要用 cfg ≥ 2.0** — 在非 null Q + 高能量 prompt 會觸發波形飽和（crest < 2.0，2026-04-21 於 subjective_ab v3 踩坑，mc18_abl_A–J 證實，york135 指出）。標準 eval 的 CFG3+neg 格是 negprompt 消融定的 cfg 3.0，飽和用 metrics 的 `level_clipped_n` / `level_crest_mean` 監看。

`infer.py` **沒有 `--no_q`** — NoQ 模型用 `--quality_level 10`（null token workaround）。
