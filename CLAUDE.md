# MeanAudio 工作入口

@AGENTS.md

上方匯入專案共用規則。若工具未展開，先讀 [AGENTS.md](AGENTS.md)。本機記憶、研究筆記、舊指令與實驗摘要都不能改變授權、協定或排程。既有工作依原契約和狀態機接續。

## 依需求查閱

| 任務 | 先讀 | 需要深入時 |
|---|---|---|
| 接續研究、論文、197 投影片、223–225、264 | [目前交接](docs/CURRENT.md) | 按其中的連結核對原表與決策 |
| 找舊實驗、反例、結論 | 在 [研究索引](docs/RESEARCH_INDEX.md) 搜尋編號或方法 | [歷史 Phase、更正及命名](docs/experiments/phase_status.md)、[歷史基準](docs/experiments/best_results.md) |
| 修改模型、訓練或評估程式 | [模型筆記與 q 旗標](docs/MODEL_NOTES.md) | [目錄圖](STRUCTURE.md)、[腳本索引](scripts/README.md) |
| 新主評估、公平比較 | [評估政策](docs/experiments/evaluation_policy.md) | [機讀協定](docs/experiments/canonical_eval_cfg3_fidelity8_policy.json)、[新 HARN 登錄與啟動防護](scripts/experiment_harness/canonical_generation.py) |
| 實驗登錄、啟動、恢復、停機、清理 | [實驗治理索引](docs/experiments/README.md) | 依共用規則讀通知、監控、語料等適用政策，核對契約、隊列、帳本與終態證據 |

只取任務需要的段落。實驗狀態有矛盾時標 unknown，先核對，不重跑。健康輪詢只用本機確定性監控，禁止模型定時輪詢。短任務、tmux、GPU 空閒或歷史手動操作均不提供插隊或直接執行的授權。

## 開工與研究限制

- 工作在主專案目錄，保留未提交修改。不要切到其他工作樹改主專案。常用環境為 `~/venvs/dac`，Music Flamingo 另用 `~/venvs/music_flamingo`。GPU 依資源鎖與已核准契約取得。
- 既有訓練與評估包裝腳本可能預設跑兩格，`eval.py` 的歷史預設及 help 也不代表現行主協定。新主評估只用 CFG3 + fidelity8。CFG0、CFG4.5 與 MIR 等額外比較均不得由舊範例推定授權。舊結果保留原標籤。
- 不改 `meanaudio/model/networks.py` 的 MeanAudio 類別。S1 用 `fluxaudio_s`，S1→S2 用 `ckpt_last.pth` 並保留 q_embed。外層 shell 使用 `set -eo pipefail`，串接工作交由控制器處理。
- 先核對訓練時 q conditioning。Q 用 `--quality_level N`，NoQ 用 `--no_q`，兩者不可混用。P8 legacy repro 是 Q-trained。單檔 `infer.py` 的 NoQ 用 `--quality_level 10`。
- 訓練前核對腳本版本與遠端存證。提交、推送、標籤及發布須有對應授權，臨時 `run_*.sh` 不提交。caption 多樣性用 `research/training/sanity_check_50.py`，唯一率低於 90% 停止，例外須有已核准的契約依據。
- Multi-cap 由 `npz_cache_train.txt` 配對，禁止按列號猜 NPZ。用 `gen_multicap_npz.py --gt-cache` 與 `validate_multicap_npz.py` 核對 v2 manifest 及 mean/std。Phase 9/9.5 錯配快取不得重訓或當作方法結果。
- 顯式指定 TSV。CLAP 逐檔 batch 1，不可同時用 CLAP 篩訓練資料與評估。換 caption 來源需同分布評估，跨風格只談泛化。新指標先用真實標籤證明判別力。攻擊看 MeanAudio 自身改變，不用測試集目標評分器挑樣本，並報客觀改變量。
- 生成數量、格式、靜音、非有限值、異常分數與輸出雜湊均需核對。先排查錯誤，再解釋結果。log、程序、檔數及報告存在本身不能通過閘門。

## 如何更新記憶

決策變更時先更新對應設計、結果、會議或政策來源，保留取代範圍。同步更新交接頁的阻塞、下一步與證據，歷史列只進研究索引。Phase 更正、最佳數字、工具改名分別同步 Phase 表、基準表、腳本索引。報告用描述性名稱，遵循 Phase 表的命名與例外。

使用者糾正、非直覺決策、研究原則與環境限制記入適用的本機 feedback、project 或 reference 筆記並更新本機索引。私人偏好只留本機。團隊必要依據須在專案內可查，禁止將私人記憶全文匯入。更新後執行 `python scripts/check_project_memory.py`。
