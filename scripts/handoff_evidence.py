"""Read-only evidence for research claims and the unresolved 223 handoff."""

import hashlib
import json
import re
from dataclasses import dataclass
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS = ROOT / "docs/experiments"
HOLD = ROOT / "docs/hold_223.json"
HELD_EXPERIMENT = "muqeval-ml-robustness-223-20261207"
CONTRACT = EXPERIMENTS / "muqeval_ml_robustness_223_contract.json"
TABLE = EXPERIMENTS / "results/attack_metric_matrix_197_table2.md"
REPORT = EXPERIMENTS / "results/a1star_ablation_simple_264_results.md"


def _one(items, description):
    if len(items) != 1:
        raise ValueError(f"expected exactly one {description}")
    return items[0]


def _row(text, header, prefix):
    rows = [[cell.strip().strip("*") for cell in line.strip("|").split("|")]
            for line in text.splitlines() if line.startswith("|")]
    columns = _one([r for r in rows if r[:len(header)] == header], "table header")
    values = _one([r for r in rows if r[:len(prefix)] == prefix], "evidence row")
    if len(set(columns)) != len(columns):
        raise ValueError("ambiguous table columns")
    if len(columns) != len(values):
        raise ValueError("incomplete evidence row")
    return dict(zip(columns, values))


def ce_197(table):
    row = _row(table, ["處理", "預期", "SoundFont"], ["全部錯音高", "變差", "combined"])
    value, verdict = row["CE"].split()
    delta = Decimal(value.rstrip("*"))
    if not delta.is_finite() or delta >= 0 or verdict != "沒反應":
        raise ValueError("CE no longer shows a small drop inside the tie band")
    return delta, abs(delta).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)


@dataclass(frozen=True)
class FreshComparison:
    arena: Decimal
    lower: Decimal
    upper: Decimal
    baseline_flip: Decimal
    candidate_flip: Decimal

    def claim(self):
        return (f"Arena 差 {self.arena:+.3f}，95% CI [{self.lower:+.3f}, {self.upper:+.3f}]，"
                f"lp6k 翻盤率 {self.baseline_flip:.3f} → {self.candidate_flip:.3f}。")


def comparison_264(report):
    # Use the paired estimate. Subtracting rounded arm means loses precision.
    table, paired = report.split("配對 bootstrap（battle 層，fresh）：")
    _, table = table.split("## 拆解（fresh 平均）")
    paired = paired.split("## 判讀")[0]
    estimates = re.findall(
        r"^- Base_ME4 − E_only：Arena ([+−-]\d+\.\d+) "
        r"\[([+−-]\d+\.\d+), ([+−-]\d+\.\d+)\]、", paired, re.M)
    delta, low, high = (Decimal(n.replace("−", "-")) for n in _one(estimates, "paired Arena CI"))
    baseline, candidate = (Decimal(_row(table, ["arm", "做了什麼"], [arm])["lp6k 翻盤"])
                           for arm in ("E_only", "Base_ME4"))
    if not (0 < low <= delta <= high and 0 <= candidate < baseline <= 1
            and "四條全過" in paired and "P1、P2 都不過" in report):
        raise ValueError("264 evidence no longer supports the recorded conclusion")
    return FreshComparison(delta, low, high, baseline, candidate)


def _unique(pairs):
    record = dict(pairs)
    if len(record) != len(pairs):
        raise ValueError("duplicate field in hold record")
    return record


def hold_223():
    record = json.loads(HOLD.read_text(), object_pairs_hook=_unique)
    contract = json.loads(CONTRACT.read_text(), object_pairs_hook=_unique)
    design = EXPERIMENTS / Path(contract["design_document"]).name
    if hashlib.sha256(design.read_bytes()).hexdigest() != contract["design_document_sha256"]:
        raise ValueError("223 design differs from contract")
    if (record["experiment_id"] != HELD_EXPERIMENT or contract["experiment_id"] != HELD_EXPERIMENT
            or record["state"] != "unknown"
            or record["permitted"] != ["inspect_evidence"]
            or set(record["blocked"]) != {"register", "launch", "restart", "resume"}
            or record["review_requires"] != [
                "移機授權", "對應 run ID", "實際契約", "postflight", "報告雜湊", "終態及通知收據"]):
        raise ValueError("223 requires explicit evidence review before changing the hold")
    reports = [Path(r["path"]).name for r in contract["reports"]]
    return record, reports


def check_research_hold(experiment_id, action):
    """A hold may veto an action. Its absence never grants authorization."""
    if experiment_id != HELD_EXPERIMENT:
        return
    record, _ = hold_223()
    if action not in record["permitted"]:
        raise PermissionError(f"223: {record['state']}, cannot {action}")


def hold_paragraphs():
    record, reports = hold_223()
    missing = " 和 ".join(f"`{name}`" for name in reports)
    requirements = "、".join(record["review_requires"])
    return (
        f"**223 終態 {record['state']}，禁止據此重跑或接續。** 原規格的 217 編號已占用，"
        "對應[設計 223](experiments/muqeval_ml_robustness_223_20261207.md)"
        "與[原契約](experiments/muqeval_ml_robustness_223_contract.json)。"
        "原設計受契約雜湊鎖定，內文所指的結果 Markdown 未找到，不能視為已交付。"
        f"本機有移機標記，缺契約的 {missing}。224 引用其讀數，225 指向另一台主機的 checkpoint，"
        "均不能證明原登錄成功。\n\n"
        f"下一步先唯讀核對 gpu5090-3 的 eval_223、{requirements}。"
        "依[監督程式](../scripts/eval/run_muqeval_ml_robustness_223_guest.py)確認身分與終態要求。"
        "缺證據就維持 unknown，不補造完成紀錄，不憑排隊日期、日誌或檔案存在重啟。"
    )
