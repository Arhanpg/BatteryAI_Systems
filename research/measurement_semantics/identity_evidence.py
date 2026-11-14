"""Gate 1.1: inspect raw member metadata without rewriting source evidence."""
from __future__ import annotations
import argparse, hashlib, json, shutil, tempfile, zipfile
from pathlib import Path
import numpy as np
import pandas as pd

from .common import ROOT, SOURCE_DIRS, now, sha256, write_json

def member_fingerprint(z: zipfile.ZipFile, member: str) -> str:
    h=hashlib.sha256()
    with z.open(member) as stream:
        while chunk:=stream.read(1024*1024): h.update(chunk)
    return h.hexdigest()

def local_member(z, member, folder):
    path=folder/f"{hashlib.sha1(member.encode()).hexdigest()}_{Path(member).name}"
    with z.open(member) as src, path.open('wb') as dst: shutil.copyfileobj(src,dst,1024*1024)
    return path

def excel_metadata(z, archive, member, folder):
    local=local_member(z,member,folder)
    try:
        with pd.ExcelFile(local) as workbook:
            sheets=';'.join(map(str,workbook.sheet_names)); selected=next((s for s in workbook.sheet_names if str(s).lower().startswith('channel')),workbook.sheet_names[0] if workbook.sheet_names else None)
            if not selected:return {'status':'NO_SHEET'}
            frame=pd.read_excel(workbook,sheet_name=selected,nrows=5000)
        normalized={str(c).strip().lower():str(c) for c in frame.columns}
        datecol=next((c for c in normalized if 'date' in c or 'time' in c),None); cyclecol=next((c for c in normalized if 'cycle' in c),None)
        dates=pd.to_datetime(frame[normalized[datecol]],errors='coerce') if datecol else pd.Series(dtype='datetime64[ns]')
        cycles=pd.to_numeric(frame[normalized[cyclecol]],errors='coerce') if cyclecol else pd.Series(dtype=float)
        return {'status':'METADATA_READ','sheet_names':sheets,'selected_sheet':str(selected),'column_names':';'.join(map(str,frame.columns)), 'sample_rows_read':len(frame),'timestamp_min':str(dates.min()) if dates.notna().any() else pd.NA,'timestamp_max':str(dates.max()) if dates.notna().any() else pd.NA,'cycle_min':float(cycles.min()) if cycles.notna().any() else pd.NA,'cycle_max':float(cycles.max()) if cycles.notna().any() else pd.NA}
    except Exception as exc:return {'status':'READ_ERROR','read_error':f'{type(exc).__name__}: {exc}'}
    finally: local.unlink(missing_ok=True)

def mat_metadata(z, member, folder, source):
    local=local_member(z,member,folder)
    try:
        if source=='MIT':
            import h5py
            with h5py.File(local,'r') as f:
                keys=';'.join(f.keys()); batch=f.get('batch'); fields=';'.join(batch.keys()) if batch else ''
                n=int(np.asarray(batch['summary']).size) if batch is not None and 'summary' in batch else 0
                return {'status':'HDF5_METADATA_READ','matlab_top_level_keys':keys,'matlab_batch_fields':fields,'matlab_summary_count':n}
        import scipy.io
        data=scipy.io.loadmat(local,squeeze_me=True,struct_as_record=False)
        keys=';'.join(k for k in data if not k.startswith('__')); summary=data.get('summary'); count=0
        if summary is not None and hasattr(summary,'discharge_capacity_Ah'): count=int(np.asarray(summary.discharge_capacity_Ah).size)
        return {'status':'MAT_METADATA_READ','matlab_top_level_keys':keys,'matlab_batch_fields':'summary/data' if 'data' in data else '', 'matlab_summary_count':count}
    except Exception as exc:return {'status':'READ_ERROR','read_error':f'{type(exc).__name__}: {exc}'}
    finally: local.unlink(missing_ok=True)

def main():
    p=argparse.ArgumentParser(description='Gate 1.1 content-level identity evidence. No labels or model training.')
    p.add_argument('--data-root',type=Path,required=True);p.add_argument('--output-root',type=Path,default=ROOT/'outputs'/'research'/'measurement_semantics_v2');p.add_argument('--max-members',type=int);p.add_argument('--primary-relevant-only',action='store_true',help='Inspect CALCE CS2/CX2/A123, MIT OSF archives, and XJTU drive-download archives; skip downloaded code/paper ZIPs.');p.add_argument('--dry-run',action='store_true');a=p.parse_args()
    members=pd.read_csv(a.output_root/'manifests'/'source_member_manifest.csv'); cells=pd.read_csv(a.output_root/'manifests'/'physical_cell_manifest.csv')
    rows=[];seen={}; temp=Path(tempfile.mkdtemp(prefix='battery_gate11_'))
    try:
      for source,directory in SOURCE_DIRS.items():
       base=a.data_root/directory
       archives={x.name:x for x in base.rglob('*.zip')}
       subset=members[members.source.eq(source)]
       if a.primary_relevant_only:
        patterns={'CALCE':r'^(?:CS2|CX2|A123)_','MIT':r'osfstorage-archive\.zip$','XJTU':r'^drive-download'}
        subset=subset[subset.archive_filename.astype(str).str.contains(patterns[source],case=False,regex=True)]
       for _,r in subset.iterrows():
        archive=archives.get(str(r.archive_filename)); member=str(r.member_path)
        if archive is None or member=='nan':continue
        if a.max_members and len(rows)>=a.max_members:break
        try:
         with zipfile.ZipFile(archive) as z:
          if member not in z.namelist():continue
          fp=member_fingerprint(z,member); ext=Path(member).suffix.lower()
          meta=excel_metadata(z,archive,member,temp) if source=='CALCE' and ext in {'.xlsx','.xls'} else (mat_metadata(z,member,temp,source) if ext=='.mat' else {'status':'INVENTORY_ONLY'})
          duplicate_of=seen.get(fp);seen.setdefault(fp,f'{archive.name}::{member}')
          rows.append({'source':source,'archive_filename':archive.name,'member_path':member,'member_sha256':fp,'duplicate_content_candidate':bool(duplicate_of),'duplicate_of':duplicate_of or pd.NA,'evidence_source':'RAW_MEMBER_METADATA','source_document_reference':'PENDING_MANUAL_SOURCE_DOCUMENT_REVIEW',**meta})
        except Exception as exc: rows.append({'source':source,'archive_filename':str(r.archive_filename),'member_path':member,'status':'ZIP_ERROR','read_error':f'{type(exc).__name__}: {exc}'})
    finally:shutil.rmtree(temp,ignore_errors=True)
    evidence=pd.DataFrame(rows); primary=cells[cells.source.isin(['CALCE','MIT','XJTU'])].copy(); primary['evidence_source']='Gate 1.1 raw member metadata plus v1 provenance';primary['supporting_original_file']=primary.campaign_id;primary['exact_member_path']=primary.identity_evidence.str.extract(r'source_member=([^\.]+(?:\.[A-Za-z0-9]+)?)',expand=False);primary['source_document_reference']='PENDING_MANUAL_SOURCE_DOCUMENT_REVIEW';primary['reviewer_decision']='UNDECIDED';primary['reason_unresolved']='Raw member metadata improves provenance but does not independently establish physical-cell identity or campaign continuity.'
    dup=evidence[evidence.duplicate_content_candidate.eq(True)].copy(); cont=primary[primary.source.eq('MIT')].copy();cont['continuation_candidate']='NOT_ASSERTED';cont['continuation_evidence']='No automatic merge: source documentation mapping required.'
    if not a.dry_run:
      out=a.output_root/'manifests';out.mkdir(parents=True,exist_ok=True);evidence.to_csv(out/'identity_evidence_manifest.csv',index=False);primary.to_csv(out/'identity_manual_review.csv',index=False);evidence[evidence.source.eq('CALCE')].to_csv(out/'calce_workbook_metadata.csv',index=False);evidence[evidence.source.eq('MIT')].to_csv(out/'mit_matlab_metadata.csv',index=False);evidence[evidence.source.eq('XJTU')].to_csv(out/'xjtu_matlab_metadata.csv',index=False);dup.to_csv(out/'duplicate_content_audit.csv',index=False);cont.to_csv(out/'continuation_candidate_audit.csv',index=False)
      report=['# Gate 1.1 decision report','',f'- Raw members inspected: {len(evidence):,}',f'- Exact duplicate-content candidates: {len(dup):,}',f'- Physical identities verified by this automated audit: 0','', '**Decision: PENDING HUMAN REVIEW.** Member metadata, fingerprints, workbook sheets, date/cycle coverage and MATLAB structure are evidence, but they do not independently prove physical-cell identity or continuations. No candidate has been promoted to VERIFIED.']
      (a.output_root/'audit'/'gate1_1_decision_report.md').write_text('\n'.join(report)+'\n');write_json(a.output_root/'gate1_1_summary.json',{'gate':'1.1','created_at_utc':now(),'members_inspected':len(evidence),'duplicate_content_candidates':len(dup),'verified_physical_identities':0,'decision':'PENDING_HUMAN_REVIEW','historical_artifacts_modified':False})
    print(json.dumps({'members_inspected':len(evidence),'duplicate_content_candidates':len(dup),'decision':'PENDING_HUMAN_REVIEW'},indent=2))
if __name__=='__main__':main()
