"""Exploratory Gate 2 event manifest from v1 extracted records.

It preserves source fields and deliberately labels classifications provisional;
the v1 parts do not retain every raw operation boundary needed for a final RPT
decision. No capacity-magnitude threshold is used for classification.
"""
from __future__ import annotations
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
from .common import ROOT,now,write_json

TAXONOMY=['INITIAL_CAPACITY_CHARACTERIZATION','FULL_REFERENCE_STANDARD','FULL_REFERENCE_VARIABLE_RATE','PARTIAL_VOLTAGE_WINDOW','PARTIAL_FIXED_DURATION','PARTIAL_RANDOM_WALK','DYNAMIC_DRIVE_PROFILE','UNKNOWN_REVIEW_REQUIRED']

def classify(row):
    source=str(row.source); protocol=str(row.protocol); cell=str(row.cell_id)
    # Source/protocol names, not capacity magnitude, define only a provisional class.
    if source=='CALCE' and 'A123' in cell:
        return ('DYNAMIC_DRIVE_PROFILE' if any(x in cell.upper() for x in ('DST','US06','FUDS')) else 'INITIAL_CAPACITY_CHARACTERIZATION','SOURCE_METADATA','NOT_REFERENCE_ELIGIBLE','A123 campaign role requires member-level source review.')
    if source=='CALCE' and any(x in cell for x in ('CS2_5','CS2_6','CS2_24','CS2_25')):
        return ('PARTIAL_VOLTAGE_WINDOW','SOURCE_DOCUMENTED_RULE','NOT_REFERENCE_ELIGIBLE','Restricted-window candidate; retain any independently verified reference event separately.')
    if source=='XJTU' and 'Batch-4' in protocol:
        return ('PARTIAL_VOLTAGE_WINDOW','SOURCE_METADATA','REVIEW_REQUIRED','Batch-4 may contain partial operations and reference checks; raw signal confirmation required.')
    if source=='XJTU' and 'Batch-5' in protocol:
        return ('PARTIAL_RANDOM_WALK','SOURCE_METADATA','REVIEW_REQUIRED','Batch-5 periodic reference schedule requires raw record validation.')
    if source=='XJTU' and 'Batch-6' in protocol:
        return ('DYNAMIC_DRIVE_PROFILE','SOURCE_METADATA','REVIEW_REQUIRED','Batch-6 GEO duty/reference distinction requires raw record validation.')
    if source=='XJTU' and protocol!='nan': return ('FULL_REFERENCE_STANDARD','SOURCE_METADATA','REVIEW_REQUIRED','Protocol candidate only; cutoffs/rates have not been independently reconstructed.')
    if source=='MIT': return ('UNKNOWN_REVIEW_REQUIRED','SOURCE_METADATA','REVIEW_REQUIRED','QDischarge summary and Qdlin/raw-cycle relationship retained separately; no automatic reference assumption.')
    return ('UNKNOWN_REVIEW_REQUIRED','UNKNOWN','REVIEW_REQUIRED','Insufficient raw operation metadata in v1 part.')

def protocol_yaml(frame):
    lines=['# Exploratory/provisional protocol registry. Not a final SOH reference policy.']
    for source, group in frame.groupby('source'):
      lines += ['',f'{source}:',f'  source: {source}','  confidence: PROVISIONAL','  official_source: PENDING_MANUAL_SOURCE_DOCUMENT_REVIEW',f'  observed_event_classes: {", ".join(sorted(group.measurement_type.unique()))}','  source_evidence: v1 extracted provenance plus conservative source/protocol rules']
    return '\n'.join(lines)+'\n'

def main():
 p=argparse.ArgumentParser(description='Exploratory Gate 2 event manifest; does not construct labels or train models.')
 p.add_argument('--parts-root',type=Path,default=ROOT/'outputs'/'phase1'/'parts');p.add_argument('--output-root',type=Path,default=ROOT/'outputs'/'research'/'measurement_semantics_v2');p.add_argument('--dry-run',action='store_true');a=p.parse_args();rows=[]
 for path in sorted(a.parts_root.glob('*/*.parquet')):
  f=pd.read_parquet(path)
  for ix,row in f.iterrows():
   kind,method,eligibility,evidence=classify(row)
   rows.append({'source':row.source,'physical_cell_id_candidate':row.cell_id,'identity_confidence':'UNRESOLVED','source_batch':row.protocol,'source_member':row.source_member,'archive_filename':row.source_file,'original_record_index':int(ix),'original_cycle_index':row.cycle_index,'event_index':row.cycle_index,'event_type':'V1_CYCLE_LEVEL_RECORD','measurement_type':kind,'classification_method':method,'protocol_id':row.protocol,'current_sign_convention':'UNRESOLVED_FROM_V1_FEATURE_PART','voltage_min_v':row.get('voltage_min',np.nan),'voltage_max_v':row.get('voltage_max',np.nan),'charge_duration_s':row.get('charge_duration_s',np.nan),'discharge_duration_s':np.nan,'current_profile_summary':f"mean={row.get('current_mean',np.nan)};std={row.get('current_std',np.nan)}",'discharge_rate_c':np.nan,'discharge_capacity_reported_ah':row.get('discharge_capacity_ah',np.nan),'discharge_capacity_integrated_ah':np.nan,'capacity_source_field':row.get('capacity_counter_method','UNRESOLVED'),'integration_status':'NOT_AVAILABLE_IN_V1_PART','temperature_min_c':np.nan,'temperature_mean_c':row.get('temperature_mean',np.nan),'temperature_max_c':row.get('temperature_max',np.nan),'reached_lower_cutoff':pd.NA,'reached_upper_cutoff':pd.NA,'classification_evidence':evidence,'classification_confidence':'PROVISIONAL','soh_reference_eligible':eligibility,'soh_reference_ineligibility_reason':evidence,'review_status':'EXPLORATORY_NOT_FINAL'})
 events=pd.DataFrame(rows)
 if not a.dry_run:
  out=a.output_root; (out/'events').mkdir(parents=True,exist_ok=True);(out/'manifests').mkdir(parents=True,exist_ok=True);(out/'audit').mkdir(parents=True,exist_ok=True)
  events.to_csv(out/'events'/'measurement_events_exploratory.csv',index=False);events.to_parquet(out/'events'/'measurement_events_exploratory.parquet',index=False);events.to_csv(out/'manifests'/'cycle_semantics_exploratory.csv',index=False);events.to_parquet(out/'manifests'/'cycle_semantics_exploratory.parquet',index=False)
  events[events.measurement_type.eq('UNKNOWN_REVIEW_REQUIRED')|events.soh_reference_eligible.eq('REVIEW_REQUIRED')].to_csv(out/'manifests'/'unknown_manual_review.csv',index=False)
  (out/'manifests'/'protocol_registry.yaml').write_text(protocol_yaml(events))
  for source in ('CALCE','MIT','XJTU'):
   g=events[events.source.eq(source)];(out/'audit'/f'{source.lower()}_exploratory_protocol_report.md').write_text(f'# {source} exploratory protocol report\n\nClassification counts are provisional and do not establish a reference policy.\n\n```json\n{json.dumps(g.measurement_type.value_counts().to_dict(),indent=2)}\n```\n')
  report=['# Gate 2 exploratory decision report','',f'- Cycle-level exploratory records: {len(events):,}','- Raw signal segmentation, cutoff attainment, and capacity integration are **not** established from v1 feature parts.','- Every event remains provisional; no final SOH labels, splits, or training outputs were created.','', '**Decision: EXPLORATORY ONLY — NOT APPROVED FOR PRIMARY BENCHMARK.**']
  (out/'audit'/'gate2_exploratory_decision_report.md').write_text('\n'.join(report)+'\n');write_json(out/'gate2_exploratory_summary.json',{'gate':2,'status':'EXPLORATORY_ONLY','created_at_utc':now(),'events':len(events),'measurement_type_counts':events.measurement_type.value_counts().to_dict(),'identity_confidence_counts':events.identity_confidence.value_counts().to_dict(),'historical_artifacts_modified':False})
 print(json.dumps({'events':len(events),'classes':events.measurement_type.value_counts().to_dict(),'status':'EXPLORATORY_ONLY'},indent=2))
if __name__=='__main__':main()
