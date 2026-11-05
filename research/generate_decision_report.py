"""Generate an evidence-bound manuscript readiness decision report."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def main():
    integrity = json.loads((ROOT / "outputs" / "research" / "data_integrity" / "validation_gate.json").read_text())
    seeds = pd.read_csv(ROOT / "outputs" / "research" / "phase3_summary" / "seed_completeness.csv")
    phase4 = json.loads((ROOT / "outputs" / "research" / "phase4_selection.json").read_text())
    registry = pd.read_csv(ROOT / "outputs" / "experiments" / "experiment_registry.csv")
    gate = integrity["decision"]
    recommendation = "CONDITIONAL GO" if gate == "CONDITIONAL_PASS" and bool(seeds.seed_complete.all()) else "NO-GO"
    lines = ["# Final research decision", "", f"## Recommendation: {recommendation}", "",
             "## Evidence available", f"- Data gate: **{gate}**.", f"- Primary five-seed groups complete: **{bool(seeds.seed_complete.all())}**.",
             f"- Registered completed experiment artefacts: **{len(registry)}**.",
             f"- Selected Phase 4 checkpoint: `{phase4['selected']['checkpoint']}` (validation RMSE {phase4['selected']['validation_soh_rmse']:.4f}).", "",
             "## Data issues and limitations", "- 4,880 records have SOH above 1.30; these remain label-definition review evidence, not silent deletions.",
             "- 16 CALCE A123 protocol records require an explicit characterisation-versus-aging inclusion rationale.",
             "- Eight XJTU Batch-6 cells require raw-source semantic review before cross-domain conclusions are attributed solely to electrochemistry.",
             "- RUL is reported only where EOL is observed; it is not a universal RUL claim for censored cells.",
             "- OOD results are public-source shift screening, not real OEM/fleet OOD proof.",
             "- Deployment results are host laptop CPU/GPU measurements; no MCU/NPU/power/vehicle claim is supported.", "",
             "## Manuscript decision", "The completed experiments support drafting a carefully scoped research manuscript. Before submission, complete the documented raw-source protocol review and either add selective-risk/MCU-proxy studies or clearly omit those claims. Do not describe the work as validated on real EV packs, BMS telemetry, or an MCU unless those measurements are added."]
    reports = ROOT / "reports"; reports.mkdir(exist_ok=True); (reports / "FINAL_RESEARCH_DECISION.md").write_text("\n".join(lines) + "\n")
    print(json.dumps({"recommendation": recommendation, "report": str(reports / "FINAL_RESEARCH_DECISION.md")}, indent=2))


if __name__ == "__main__": main()
