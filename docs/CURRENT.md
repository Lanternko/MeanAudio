# MeanAudio 研究交接

最後核對 2026-12-20。此頁只記研究進度與待查證事項。執行權限依 [AGENTS.md](../AGENTS.md)，運行狀態依[實驗治理索引](experiments/README.md)指定的契約、控制器與事件帳本。未驗證的終態一律記作 unknown。

## 論文與簡報

- 依 [11 月 30 日投稿決策](experiments/taslp_paper_status_and_decisions_20261126.md)，目標為 **IEEE TASLP，2027 年 2 月**。[12 月 1 日會議](meetings/2026-12-01_taslp_conclusions_datasets_and_fixes.md)估計 1–2 月，方向是先收攏總表。舊 ISMIR 六頁限制與據此提出的封箱建議已作廢。主題是音樂評分模型的盲點、修補與泛化邊界。人類盲測、模型範圍與修補對照，引用前先核對後續決定，不能由舊清單推定已核准。
- **197 MIDI 錯音**。在[表 2](experiments/results/attack_metric_matrix_197_table2.md)找「全部錯音高」的 combined 列，CE −0.073，微降且在平手帶內。[投影片](../open-slide/slides/attack-matrix-197/index.tsx)搜尋「錯音只微降」及 `PageEnd`，顯示為下降 0.07。更新時核對欄位、合併方式與平手判讀，不把微降寫成完全沒變。

## 264 的結論與限制

[設計及預登錄門檻](experiments/a1star_ablation_simple_264_20261217.md) → [主結果](experiments/results/a1star_ablation_simple_264_results.md) → [Part D 詳表](experiments/results/a1star_ablation_simple_264d_cmirm_report.md)與[評分程式](../scripts/eval/cmirm_partd_264d.py)。

- MuQ-Eval A1 的 Base_ME4 相對 E_only 在 fresh 區塊的 Arena 差 +0.019，95% CI [+0.003, +0.035]，lp6k 翻盤率 0.161 → 0.103。四項簡化門檻通過。對 A1* 的 Arena 是平手。
- **Part D 已有結果，CMI-RM 的 P1、P2 均未過**。僅改 head 不支持跨模型泛化。空 prompt 核對 `score_projector`，不要把 `quality_head` 視為實際評分路徑。零樣本人類對齊上升屬探索結果。
- 下一步是撰稿時分列 A1 與 CMI-RM 的證據。沒有從這些結果推定下一個 GPU 工作。

## 223–225 跨主機證據

**223 終態 unknown，禁止據此重跑或接續。** 原規格的 217 編號已占用，對應[設計 223](experiments/muqeval_ml_robustness_223_20261207.md)與[原契約](experiments/muqeval_ml_robustness_223_contract.json)。原設計受契約雜湊鎖定，內文所指的結果 Markdown 未找到，不能視為已交付。本機有移機標記，缺契約的 `summary_223.json` 和 `table_223.md`。224 引用其讀數，225 指向另一台主機的 checkpoint，均不能證明原登錄成功。

下一步先唯讀核對 gpu5090-3 的 eval_223、移機授權、對應 run ID、實際契約、postflight、報告雜湊、終態及通知收據。依[監督程式](../scripts/eval/run_muqeval_ml_robustness_223_guest.py)確認身分與終態要求。缺證據就維持 unknown，不補造完成紀錄，不憑排隊日期、日誌或檔案存在重啟。

| 後續研究 | 設計與契約 | 可查結果 |
|---|---|---|
| 224 小尺度 Embed-TRADES 與 L2 | [設計](experiments/muqeval_trades_l2_fulleval_224_20261208.md) · [契約](experiments/muqeval_trades_l2_fulleval_224_contract.json) | [表](experiments/results/muqeval_trades_l2_fulleval_224_table.md) · [摘要](experiments/results/muqeval_trades_l2_fulleval_224_summary.json) |
| 225 DefBoth × Embed-TRADES | [設計](experiments/muqeval_defboth_trades_combo_225_20261209.md) · [契約](experiments/muqeval_defboth_trades_combo_225_contract.json) | [表](experiments/results/table_225.md) · [摘要](experiments/results/summary_225.json) |

查舊稱與失效判讀見[更正表](CORRECTIONS.md)。查契約、設計、結果或取代關係可按 ID 或檔名搜尋[版本庫文件索引](EXPERIMENT_INDEX.tsv)。其他研究按編號搜尋[研究索引](RESEARCH_INDEX.md)。歷史命名、快取失效與更正見 [Phase 表](experiments/phase_status.md)。跨主機交接前執行 `python scripts/check_project_memory.py --head` 確認版本庫與此頁依據一致。不要複製本機記憶、GPU 輸出或憑證。
