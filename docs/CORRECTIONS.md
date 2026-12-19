# 研究更正與舊名稱查詢

最後核對 2026-12-20。先按舊名稱或編號找更正，再讀[目前交接](CURRENT.md)與原始證據。舊契約、結果和腳本保留原文。以下更正只說明判讀，不能授權啟動、續跑或改動契約。

## 197

舊摘要的「錯音全盲」只指未超過平手帶。[表 2](experiments/results/attack_metric_matrix_197_table2.md)的全部錯音高 combined 列為 PQ −0.039、CE −0.073。兩者微降，不能寫成分數完全不變。[結果](experiments/results/attack_metric_matrix_197_results.md)中的「沒反應」是分類標記。[簡報](../open-slide/slides/attack-matrix-197/index.tsx)結論頁 PageEnd 顯示 CE 下降 0.07。

## 223

舊規格的 217 已由 HEAR 使用。查 [223 設計](experiments/muqeval_ml_robustness_223_20261207.md)及[契約](experiments/muqeval_ml_robustness_223_contract.json)時，注意文中的預期結果檔未找到。登錄時的 pending 與 224、225 引用都無法證明終態。**223 終態 unknown，禁止據此重跑或接續。** 先按[交接頁](CURRENT.md)核對移機授權、run ID、postflight、雜湊、終態與通知收據。

## 264

[設計](experiments/a1star_ablation_simple_264_20261217.md)的「未排」是登錄當時的情況。Part D 已有[實測詳表](experiments/results/a1star_ablation_simple_264d_cmirm_report.md)。原擬修改的 quality_head 未進入空 prompt 評分路徑，實作使用 score_projector。依[主結果](experiments/results/a1star_ablation_simple_264_results.md)，CMI-RM 的 P1、P2 均未過，僅改 head 不支持跨模型泛化。簡化結論限 MuQ-Eval A1。

## ISMIR

舊檔名 `ismir_paper_status_and_decisions_20261126.md` 對應[現行投稿決策](experiments/taslp_paper_status_and_decisions_20261126.md)。2026-11-30 的 IEEE TASLP 決定取代此論文的 ISMIR 六頁規劃，目標為 2027 年 2 月。[12 月 1 日會議](meetings/2026-12-01_taslp_conclusions_datasets_and_fixes.md)記載估計時程。其他歷史 ISMIR 研究及投稿保留原標示。

## CFG0

[舊 CFG0 規劃](experiments/cfg0_mf25_policy_and_quarter_rerun_v1.md)、舊 CLI 說明和雙格預設只適用相應歷史流程。2026-08-31T18:13:35+08:00 後新登錄的主評估與公平比較依[評估政策](experiments/evaluation_policy.md)，採 CFG3 + fidelity8。已登錄契約保留協定與順序，其他次要協定須另行明確核准。

## 196

[原契約](experiments/ce_push_196_contract.json)記載的舊檔名 `ce_push_196_20261113.md` 在版本庫內查無檔案。[11 月 14 日設計](experiments/ce_push_196_20261114.md)的 SHA-256 與原契約相符。索引依此提供閱讀路徑，不改動原契約或執行時路徑。
