"""Gate 1 raw archive/member and conservative physical-identity audit."""
from __future__ import annotations
import argparse, json, re, zipfile
from pathlib import Path
import pandas as pd
from .common import ROOT,SOURCE_DIRS,candidate_identity,now,part_provenance,sha256,write_json

OFFICIAL={"CALCE":"https://web.calce.umd.edu/batteries/data.htm","MIT":"https://data.matr.io/1/","XJTU":"https://github.com/Stevenn9981/RUL-Datasets"}

def archive_rows(data_root: Path):
    archives=[];members=[]
    for source,directory in SOURCE_DIRS.items():
        base=data_root/directory
        for raw in sorted(p for p in base.rglob('*') if p.is_file()):
            suffix=raw.suffix.lower()
            if suffix not in {'.zip','.mat','.xlsx','.xls','.csv'}:continue
            archive_rel=str(raw.relative_to(data_root)); digest=sha256(raw)
            archives.append({"source":source,"archive_path":archive_rel,"archive_filename":raw.name,"archive_sha256":digest,"archive_size_bytes":raw.stat().st_size,"source_url_or_doi":OFFICIAL[source],"download_or_access_status":"VERIFIED_LOCAL_READABLE","inventory_timestamp":now(),"hash_algorithm":"SHA-256","notes":"Archive/member identity is not automatically a physical-cell identity."})
            if suffix=='.zip':
                try:
                    with zipfile.ZipFile(raw) as z:
                        for info in z.infolist():
                            if info.is_dir():continue
                            batch,channel,candidate=candidate_identity(source,raw.name,info.filename)
                            members.append({"source":source,"archive_filename":raw.name,"member_path":info.filename,"member_filename":Path(info.filename).name,"member_extension":Path(info.filename).suffix.lower(),"member_size_bytes":info.file_size,"batch_name":batch,"channel_id":channel,"cell_identifier_candidate":candidate,"source_cycle_count_candidate":pd.NA,"extraction_status":"INVENTORIED_ONLY","duplicate_candidate":False,"review_status":"UNRESOLVED_IDENTITY","evidence":"ZIP central-directory metadata; physical identity requires source documentation and/or raw member inspection."})
                except zipfile.BadZipFile:
                    members.append({"source":source,"archive_filename":raw.name,"member_path":pd.NA,"member_filename":pd.NA,"member_extension":pd.NA,"member_size_bytes":pd.NA,"batch_name":pd.NA,"channel_id":pd.NA,"cell_identifier_candidate":pd.NA,"source_cycle_count_candidate":pd.NA,"extraction_status":"BAD_ZIP","duplicate_candidate":False,"review_status":"UNREADABLE","evidence":"BadZipFile"})
            else:
                batch,channel,candidate=candidate_identity(source,raw.name,raw.name)
                members.append({"source":source,"archive_filename":raw.name,"member_path":raw.name,"member_filename":raw.name,"member_extension":suffix,"member_size_bytes":raw.stat().st_size,"batch_name":batch,"channel_id":channel,"cell_identifier_candidate":candidate,"source_cycle_count_candidate":pd.NA,"extraction_status":"INVENTORIED_STANDALONE_FILE","duplicate_candidate":False,"review_status":"UNRESOLVED_IDENTITY","evidence":"Standalone raw file metadata only."})
    return pd.DataFrame(archives),pd.DataFrame(members)

def physical_manifest(parts: pd.DataFrame, members: pd.DataFrame):
    records=[]
    for _,r in parts.dropna(subset=['source_cell_id']).iterrows():
        matching=members[(members.source==r.source)&(members.archive_filename.astype(str)==str(r.source_file))&(members.member_path.astype(str)==str(r.source_member))]
        evidence=f"V1 extracted part {r.part_path}; source_file={r.source_file}; source_member={r.source_member}."
        batch,channel,candidate=candidate_identity(str(r.source),str(r.source_file),str(r.source_member))
        if len(matching): evidence += " Exact member inventory match found."
        # Exact archive/member traceability is evidence of provenance, not of physical identity.
        records.append({"physical_cell_id":candidate,"source":r.source,"source_cell_id":r.source_cell_id,"source_batch":batch,"campaign_id":str(r.source_file),"channel_id":channel,"chemistry":pd.NA,"cell_model":pd.NA,"nominal_capacity_ah":pd.NA,"operating_voltage_min_v":pd.NA,"operating_voltage_max_v":pd.NA,"protocol_family":str(r.source_file).split('_')[0],"continuation_group_id":pd.NA,"is_continuation":pd.NA,"parent_physical_cell_id":pd.NA,"identity_confidence":"UNRESOLVED","identity_evidence":evidence,"inclusion_status":"PENDING_MANUAL_IDENTITY_REVIEW","review_notes":"Archive/member traceability is established where matched; physical-cell identity and continuation status are intentionally not inferred from filenames."})
    return pd.DataFrame(records)

def main():
 p=argparse.ArgumentParser(description="Gate 1 provenance audit. Does not build labels or train models.")
 p.add_argument('--data-root',type=Path,required=True);p.add_argument('--output-root',type=Path,default=ROOT/'outputs'/'research'/'measurement_semantics_v2');p.add_argument('--dry-run',action='store_true');a=p.parse_args()
 missing=[str(a.data_root/d) for d in SOURCE_DIRS.values() if not (a.data_root/d).is_dir()]
 if missing: raise FileNotFoundError('Required raw source directories missing: '+', '.join(missing))
 archives,members=archive_rows(a.data_root); parts=part_provenance(); cells=physical_manifest(parts,members)
 duplicate=members.duplicated(['source','archive_filename','member_path'],keep=False); members['duplicate_candidate']=duplicate
 if not a.dry_run:
  out=a.output_root/'manifests';out.mkdir(parents=True,exist_ok=True)
  archives.to_csv(out/'source_archive_manifest.csv',index=False);members.to_csv(out/'source_member_manifest.csv',index=False);cells.to_csv(out/'physical_cell_manifest.csv',index=False)
  report=['# Gate 1 — physical-cell provenance report','',f'- Raw archives/files inventoried: {len(archives):,}',f'- Archive members/files inventoried: {len(members):,}',f'- V1 extracted parts traced: {len(parts):,}',f'- Candidate physical identities: {len(cells):,}',f'- Identity confidence: `{cells.identity_confidence.value_counts().to_dict()}`','', '## Stop condition','', 'Physical identity is **not yet verified** merely because a v1 record can be traced to an archive/member. All v2 primary-benchmark inclusion remains pending manual/source-documentation review. No labels, splits, or models were changed.']
  (a.output_root/'audit'/'gate1_physical_identity_report.md').parent.mkdir(parents=True,exist_ok=True);(a.output_root/'audit'/'gate1_physical_identity_report.md').write_text('\n'.join(report)+'\n')
  write_json(a.output_root/'gate1_summary.json',{'gate':1,'created_at_utc':now(),'archive_count':len(archives),'member_count':len(members),'part_count':len(parts),'candidate_cell_count':len(cells),'identity_confidence':cells.identity_confidence.value_counts().to_dict(),'primary_benchmark_cells_verified':0,'decision':'STOP_FOR_HUMAN_REVIEW','historical_artifacts_modified':False})
 print(json.dumps({'archives':len(archives),'members':len(members),'parts':len(parts),'cells':len(cells),'decision':'STOP_FOR_HUMAN_REVIEW'},indent=2))
if __name__=='__main__':main()
