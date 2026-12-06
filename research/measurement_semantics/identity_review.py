"""Gate 1.2 append-only identity-review workflow.

No automatic rule promotes a candidate identity. A reviewer must provide a
decision, name, dated supporting evidence location, and rationale. Decisions
are appended to history and the original Gate 1/1.1 manifests remain intact.
"""
from __future__ import annotations
import argparse, hashlib, json
from pathlib import Path
import pandas as pd
from .common import ROOT, now, write_json

ALLOWED={'VERIFIED','REJECTED','UNRESOLVED','POSSIBLE_CONTINUATION'}
REQUIRED=['physical_cell_id','reviewer','decision','decision_date','supporting_documentation','evidence_location','decision_rationale']

def file_hash(path: Path):
 h=hashlib.sha256()
 with path.open('rb') as f:
  while b:=f.read(1024*1024):h.update(b)
 return h.hexdigest()

def template(cells):
 out=cells[['physical_cell_id','source','source_cell_id','source_batch','campaign_id','channel_id','identity_confidence','identity_evidence','review_notes']].copy()
 for col in REQUIRED[1:]:out[col]=''
 out['continuation_group_id']='';out['parent_physical_cell_id']='';out['review_status']='PENDING_HUMAN_REVIEW'
 return out

def validate(decisions):
 problems=[]
 for idx,row in decisions.iterrows():
  value=row.get('decision','');decision='' if pd.isna(value) else str(value).strip()
  if not decision:continue
  if decision not in ALLOWED:problems.append(f'row {idx}: invalid decision {decision}')
  for col in REQUIRED[1:]:
   value=row.get(col,'');text='' if pd.isna(value) else str(value).strip()
   if not text:problems.append(f'row {idx}: missing {col}')
  evidence=row.get('supporting_documentation','');evidence='' if pd.isna(evidence) else str(evidence).strip()
  if decision=='VERIFIED' and evidence.upper().startswith('FILENAME'):
   problems.append(f'row {idx}: filename-only documentation cannot verify physical identity')
 return problems

def main():
 p=argparse.ArgumentParser(description='Gate 1.2 explicit human identity-review workflow.')
 p.add_argument('--output-root',type=Path,default=ROOT/'outputs'/'research'/'measurement_semantics_v2');p.add_argument('--decisions',type=Path);p.add_argument('--apply',action='store_true',help='Validate and append explicitly supplied human decisions.');a=p.parse_args();m=a.output_root/'manifests';m.mkdir(parents=True,exist_ok=True)
 cells=pd.read_csv(m/'physical_cell_manifest.csv');template_path=m/'identity_review_template.csv';history_path=m/'identity_review_history.csv';current_path=m/'identity_review_decisions.csv'
 if not template_path.exists():template(cells).to_csv(template_path,index=False)
 if not current_path.exists():template(cells).to_csv(current_path,index=False)
 decisions=pd.read_csv(a.decisions) if a.decisions else pd.read_csv(current_path)
 problems=validate(decisions)
 applied=0
 if a.apply:
  if not a.decisions:raise ValueError('--apply requires --decisions reviewer file')
  if problems:raise ValueError('Decision validation failed: '+'; '.join(problems[:20]))
  reviewed=decisions[decisions.decision.astype(str).str.strip().ne('')].copy();reviewed['applied_at_utc']=now();reviewed['decision_file_sha256']=file_hash(a.decisions)
  prior=pd.read_csv(history_path) if history_path.exists() else pd.DataFrame(columns=reviewed.columns)
  pd.concat([prior,reviewed],ignore_index=True).to_csv(history_path,index=False)
  # Current view uses most-recent explicit decision per candidate; source
  # manifests are not overwritten.
  latest=reviewed.drop_duplicates('physical_cell_id',keep='last'); current=template(cells).set_index('physical_cell_id')
  for _,r in latest.iterrows():
   for col in latest.columns:
    if col in current.columns:current.loc[r.physical_cell_id,col]=r[col]
  current.reset_index().to_csv(current_path,index=False);applied=len(reviewed)
 current=pd.read_csv(current_path); explicit=current.decision.notna() & current.decision.astype(str).str.strip().ne('')
 decision='STOP_FOR_HUMAN_REVIEW' if not explicit.any() or current.loc[explicit,'decision'].eq('UNRESOLVED').any() else 'PARTIAL_PASS_EXPLORATORY_ONLY'
 result={'gate':'1.2','created_at_utc':now(),'template':str(template_path),'current_decisions':str(current_path),'history':str(history_path),'explicit_decisions':int(explicit.sum()),'validated_decisions_applied':applied,'validation_problems':problems,'decision':decision,'note':'Automatic code never promotes candidates; VERIFIED requires explicit human-reviewed evidence.'}
 write_json(a.output_root/'validation'/'gate1_2_validation.json',result)
 report=['# Gate 1.2 decision report','',f'- Explicit decisions recorded: {result["explicit_decisions"]}',f'- Valid decisions applied this invocation: {applied}',f'- Validation problems: {len(problems)}','',f'**Decision: {decision}.**','', 'Physical identity remains a human/source-documentation decision. Filename, archive, channel, and metadata similarity are evidence aids, not proof.']
 (a.output_root/'audit'/'gate1_2_decision_report.md').parent.mkdir(parents=True,exist_ok=True);(a.output_root/'audit'/'gate1_2_decision_report.md').write_text('\n'.join(report)+'\n')
 print(json.dumps(result,indent=2))
if __name__=='__main__':main()
