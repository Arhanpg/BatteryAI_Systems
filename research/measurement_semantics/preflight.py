from __future__ import annotations
import argparse, json, shutil, sys
from pathlib import Path
from .common import ROOT, SOURCE_DIRS, now, write_json

def main():
    p=argparse.ArgumentParser(description="Gate 0 preflight; reads data only and changes no historical evidence.")
    p.add_argument("--data-root",type=Path,required=True);p.add_argument("--output-root",type=Path,default=ROOT/"outputs"/"research"/"measurement_semantics_v2");p.add_argument("--dry-run",action="store_true")
    a=p.parse_args(); raw={s:{"path":str(a.data_root/d),"exists":(a.data_root/d).is_dir(),"zip_files":len(list((a.data_root/d).glob("*.zip"))) if (a.data_root/d).is_dir() else 0} for s,d in SOURCE_DIRS.items()}
    result={"gate":0,"created_at_utc":now(),"repository":str(ROOT),"python":sys.version,"disk_free_bytes":shutil.disk_usage(a.data_root).free,"raw_sources":raw,"phase1_parts_exists":(ROOT/"outputs"/"phase1"/"parts").is_dir(),"historical_artifacts_modified":False,"eligible_for_gate1":all(x["exists"] for x in raw.values())}
    if not a.dry_run: write_json(a.output_root/"preflight.json",result)
    print(json.dumps(result,indent=2));raise SystemExit(0 if result["eligible_for_gate1"] else 2)
if __name__=="__main__":main()
