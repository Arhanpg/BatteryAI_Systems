from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from phase3.train import ROOT


def generate():
    out=ROOT/"outputs"/"phase7"; out.mkdir(parents=True,exist_ok=True)
    safety=pd.read_csv(ROOT/"outputs"/"phase4"/"safety_decisions.csv")
    phase5=json.loads((ROOT/"outputs"/"phase5"/"deployment_report.json").read_text())
    selected=phase5["best_measured_variant_by_soh_mae"]
    contract={"pilot_type":"shadow-mode only", "minimum_duration_days":90, "minimum_batteries":100,
              "required_fields":["event_time_utc","oem_battery_id","pack_serial","vehicle_id","bms_firmware","cell_chemistry","cell_configuration","pack_nominal_kwh","odometer_km","soc_pct","pack_voltage_v","pack_current_a","cell_voltage_min_v","cell_voltage_max_v","temperature_max_c","insulation_or_resistance_ohm","charge_session_id","service_outcome","ground_truth_capacity_ah"],
              "acceptance_gates":["No automated safety/warranty action during shadow mode.","Battery ID and pack configuration are stable and versioned.","At least one independently measured capacity/outcome label per enrolled battery where feasible.","Model abstentions and missing telemetry are reviewed weekly.","OEM signs data-processing and security agreement before transfer."],
              "prohibited_claims":["Component-level diagnosis without labelled pack-fault evidence.","Universal performance across OEM batteries without calibration.","Safety certification or automatic warranty denial."]}
    (out/"pilot_data_contract.json").write_text(json.dumps(contract,indent=2))
    pd.DataFrame(columns=contract["required_fields"]).to_csv(out/"oem_pilot_intake_template.csv",index=False)
    action=safety.recommended_action.value_counts().rename_axis("action").reset_index(name="shadow_predictions")
    safety["abs_soh_error"] = (safety["actual_soh"] - safety["predicted_soh"]).abs()
    source=safety.groupby("source").agg(predictions=("cell_id","size"), cells=("cell_id","nunique"), soh_mae=("abs_soh_error","mean")).reset_index()
    action.to_csv(out/"shadow_action_distribution.csv",index=False); source.to_csv(out/"shadow_source_coverage.csv",index=False)
    report={"phase":7,"status":"shadow_pilot_readiness_complete","not_a_real_field_pilot":True,"shadow_test_predictions":int(len(safety)),"shadow_cells":int(safety.cell_id.nunique()),
            "action_distribution":action.set_index("action").shadow_predictions.to_dict(),"selected_phase5_deployment":selected,
            "next_external_dependency":"Obtain authorized OEM/fleet BMS/CAN telemetry and independently measured service/capacity outcomes."}
    (out/"shadow_pilot_report.json").write_text(json.dumps(report,indent=2))
    (out/"PILOT_PROTOCOL.md").write_text("# Shadow pilot protocol\n\n1. Ingest telemetry without automated interventions.\n2. Compare predictions with verified service/capacity outcomes.\n3. Review OOD abstentions, missing data and drift weekly.\n4. Only after accepted calibration evidence, discuss restricted operational use.\n\nThis repository has completed a simulated shadow-pilot readiness exercise only. No OEM or fleet field pilot has occurred.\n")
    return report


if __name__=="__main__": print(json.dumps(generate(),indent=2))
