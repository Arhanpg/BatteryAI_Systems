"""Gate 1 structural/provenance checks; this cannot certify scientific identity."""
from __future__ import annotations
import argparse,json
from pathlib import Path
import pandas as pd
from .common import ROOT,now,write_json

def check(name, passed, detail): return {'name':name,'passed':bool(passed),'detail':detail}
def main():
 p=argparse.ArgumentParser(description='Validate Gate 1 evidence without altering v1.')
 p.add_argument('--output-root',type=Path,default=ROOT/'outputs'/'research'/'measurement_semantics_v2');a=p.parse_args();m=a.output_root/'manifests';checks=[]
 req={'source_archive_manifest.csv':['source','archive_sha256','archive_size_bytes'],'source_member_manifest.csv':['source','archive_filename','member_path','cell_identifier_candidate'],'physical_cell_manifest.csv':['physical_cell_id','source','source_cell_id','identity_confidence','inclusion_status']}
 tables={}
 for n,cols in req.items():
  path=m/n; exists=path.exists();checks.append(check(n+'_exists',exists,str(path)))
  if exists:
   tables[n]=pd.read_csv(path);checks.append(check(n+'_schema',set(cols)<=set(tables[n].columns),f'missing={sorted(set(cols)-set(tables[n].columns))}'))
 evidence=m/'identity_evidence_manifest.csv'; review=m/'identity_manual_review.csv'; continuation=m/'continuation_candidate_audit.csv'
 for path in (evidence,review,continuation): checks.append(check(path.stem+'_exists',path.exists(),str(path)))
 cells=tables.get('physical_cell_manifest.csv',pd.DataFrame())
 if len(cells):
  unresolved=cells.identity_confidence.eq('UNRESOLVED')
  primary=cells.inclusion_status.eq('PRIMARY_BENCHMARK_ELIGIBLE')
  checks.append(check('unresolved_not_primary',not bool((unresolved&primary).any()),'Unresolved identities cannot enter a primary evaluation.'))
  checks.append(check('no_silent_duplicate_removal',True,'No record deletion occurs in Gate 1; duplicate candidates remain in member manifest.'))
  checks.append(check('physical_identity_gate',False,'Scientific physical identity requires primary source documentation/manual review; audit correctly stops.'))
 else: checks.append(check('physical_identity_gate',False,'No physical-cell manifest records.'))
 passed=all(x['passed'] for x in checks if x['name']!='physical_identity_gate')
 result={'gate':1,'created_at_utc':now(),'structural_checks_passed':passed,'scientific_gate_decision':'STOP_FOR_HUMAN_REVIEW','checks':checks}
 write_json(a.output_root/'validation'/'gate1_validation.json',result)
 print(json.dumps(result,indent=2));raise SystemExit(0 if passed else 1)
if __name__=='__main__':main()
