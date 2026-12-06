"""Gate 2.1 raw-signal event reconstruction (non-destructive, provisional)."""
from __future__ import annotations
import argparse, hashlib, json, shutil, tempfile, zipfile
from pathlib import Path
import numpy as np
import pandas as pd
from .common import ROOT, SOURCE_DIRS, now, write_json
from .raw_events import cutoff_status, sign_summary

def extract(z,member,tmp):
 p=tmp/f'{hashlib.sha1(member.encode()).hexdigest()}_{Path(member).name}'
 with z.open(member) as src,p.open('wb') as dst:shutil.copyfileobj(src,dst,1024*1024)
 return p
def base(source,archive,member,record,cycle,protocol,candidate):
 return {'source':source,'archive_filename':archive,'source_member':member,'physical_cell_id_candidate':candidate,'identity_confidence':'UNRESOLVED','source_batch':protocol,'original_record_index':record,'original_cycle_index':cycle,'event_index':cycle,'event_type':'RAW_CYCLE_OR_OPERATION_RECORD','measurement_type':'UNKNOWN_REVIEW_REQUIRED','classification_method':'RAW_SIGNAL_INVENTORY_ONLY','protocol_id':protocol,'classification_confidence':'PROVISIONAL','reference_eligibility':'REVIEW_REQUIRED','review_status':'EXPLORATORY_NOT_FINAL'}
def calce_events(root,tmp,max_events):
 rows=[]
 for archive in sorted(root.glob('*.zip')):
  if not archive.name.startswith(('CS2_','CX2_','A123_')):continue
  with zipfile.ZipFile(archive) as z:
   for member in z.namelist():
    if not member.lower().endswith(('.xlsx','.xls')):continue
    local=extract(z,member,tmp)
    try:
     with pd.ExcelFile(local) as book:
      sheet=next((x for x in book.sheet_names if str(x).lower().startswith('channel')),None)
      if sheet is None:continue
      df=pd.read_excel(book,sheet_name=sheet)
     cols={str(x).strip().lower():x for x in df.columns};need={'cycle_index','voltage(v)','current(a)'}
     if not need<=set(cols):continue
     cycle=pd.to_numeric(df[cols['cycle_index']],errors='coerce')
     time=pd.to_numeric(df[cols.get('test_time(s)')],errors='coerce') if 'test_time(s)' in cols else np.arange(len(df),dtype=float)
     for n,c in enumerate(sorted(cycle.dropna().unique())):
      g=df[cycle.eq(c)];sg=sign_summary(time[cycle.eq(c)],pd.to_numeric(g[cols['current(a)']],errors='coerce'));cut=cutoff_status(pd.to_numeric(g[cols['voltage(v)']],errors='coerce'))
      q=pd.to_numeric(g[cols['discharge_capacity(ah)']],errors='coerce') if 'discharge_capacity(ah)' in cols else pd.Series(dtype=float)
      r=base('CALCE',archive.name,member,n,int(c),archive.stem,f'CALCE:{archive.stem}:{Path(member).stem}');r.update({**sg,**cut,'source_reported_capacity_ah':float(q.max()-q.min()) if q.notna().any() else np.nan,'capacity_source_field':'discharge_capacity(ah)','integration_method':'trapezoidal_abs_current_over_raw_test_time','classification_evidence':'Raw workbook cycle/V/I/time inventory; current sign not asserted without source convention.','temperature_mean_c':np.nan,'temperature_max_c':np.nan});rows.append(r)
      if max_events and len(rows)>=max_events:return rows
    except Exception as exc: rows.append({**base('CALCE',archive.name,member,-1,-1,archive.stem,f'CALCE:{archive.stem}:{Path(member).stem}'),'raw_read_status':f'ERROR:{type(exc).__name__}','classification_evidence':str(exc)})
    finally:local.unlink(missing_ok=True)
 return rows
def main():
 p=argparse.ArgumentParser(description='Gate 2.1 raw-event reconstruction. Produces exploratory evidence only.')
 p.add_argument('--data-root',type=Path,required=True);p.add_argument('--output-root',type=Path,default=ROOT/'outputs'/'research'/'measurement_semantics_v2');p.add_argument('--sources',default='CALCE',help='Currently CALCE raw workbook reconstruction is implemented; MIT/XJTU are retained as planned/raw-inventory gaps.');p.add_argument('--max-events',type=int);p.add_argument('--dry-run',action='store_true');a=p.parse_args();chosen={x.strip() for x in a.sources.split(',')};tmp=Path(tempfile.mkdtemp(prefix='battery_gate21_'));rows=[]
 try:
  if 'CALCE' in chosen:rows+=calce_events(a.data_root/SOURCE_DIRS['CALCE'],tmp,a.max_events)
 finally:shutil.rmtree(tmp,ignore_errors=True)
 events=pd.DataFrame(rows)
 if not a.dry_run:
  out=a.output_root/'gate2_1';out.mkdir(parents=True,exist_ok=True);events.to_csv(out/'reconstructed_measurement_events.csv',index=False);events.to_parquet(out/'reconstructed_measurement_events.parquet',index=False)
  audit=events[['source','archive_filename','source_member','original_cycle_index','source_reported_capacity_ah','integrated_absolute_capacity_ah','integration_status','timestamp_discontinuities','classification_confidence','reference_eligibility']].copy() if len(events) else pd.DataFrame();audit['capacity_abs_discrepancy_ah']=audit.source_reported_capacity_ah-audit.integrated_absolute_capacity_ah;audit.to_csv(out/'capacity_reconstruction_audit.csv',index=False);events.to_csv(out/'event_classification_audit.csv',index=False)
  unknown=events[(events.reference_eligibility!='ELIGIBLE')|(events.identity_confidence!='VERIFIED')];unknown.to_csv(out/'unknown_manual_review.csv',index=False)
  report=['# Gate 2.1 decision report','',f'- Raw events reconstructed: {len(events):,}',f'- Sources processed: {sorted(chosen)}','- Current sign convention is unresolved unless independently documented; absolute-current integration is not a directional discharge-capacity claim.','- MIT/XJTU raw reconstruction is not silently substituted by v1 features.','', '**Decision: PARTIAL_PASS_EXPLORATORY_ONLY.** Raw CALCE workbook evidence is reconstructed, but no final reference eligibility, label, split, or training authorization is produced.']
  (out/'gate2_1_decision_report.md').write_text('\n'.join(report)+'\n');(out/'gate2_1_source_comparison.md').write_text('# Gate 2.1 source comparison\n\nCALCE raw workbook V/I/time signals were inspected. MIT and XJTU require source-specific raw MATLAB reconstruction before comparison; absence is recorded as a gap, not filled from v1 features.\n');write_json(out/'gate2_1_validation.json',{'gate':'2.1','created_at_utc':now(),'sources_processed':sorted(chosen),'raw_events':len(events),'decision':'PARTIAL_PASS_EXPLORATORY_ONLY','historical_artifacts_modified':False})
 print(json.dumps({'events':len(events),'sources':sorted(chosen),'decision':'PARTIAL_PASS_EXPLORATORY_ONLY'},indent=2))
if __name__=='__main__':main()
