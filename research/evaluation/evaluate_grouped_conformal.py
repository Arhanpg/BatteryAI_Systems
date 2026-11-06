"""Compare sequence and battery-cell grouped conformal intervals.

The validation partition calibrates all quantities.  The test partition is
used exactly once for reporting; no reported method is selected by test score.
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
ROOT=Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path: sys.path.insert(0,str(ROOT))
from phase3.data import prepare_mixed, sequences
from phase3.models import CrossDomainRNN
from phase3.train import DATA, device, evaluate, loader


def model(path,nfeatures,dev):
    m=CrossDomainRNN(nfeatures,"lstm",128,64,.20).to(dev);m.load_state_dict(torch.load(path,map_location=dev,weights_only=True));return m
def quantile(values,coverage):
    v=np.sort(np.asarray(values,float));return float(v[min(len(v)-1,int(np.ceil((len(v)+1)*coverage))-1)])
def result(name, multiplier, pred, y, info):
    hit=np.abs(y-pred)<=multiplier
    f=pd.DataFrame(info,columns=["cell_id","source","cycle_index","actual_rul_cycles","rul_observed"]);f["covered"]=hit
    width=2*np.asarray(multiplier,float)
    return {"method":name,"multiplier_summary":float(np.median(np.asarray(multiplier,float))),"pointwise_coverage":float(hit.mean()),"mean_width":float(width.mean()),"median_width":float(np.median(width)),"per_cell_coverage":f.groupby("cell_id").covered.mean().to_dict(),"per_source_coverage":f.groupby("source").covered.mean().to_dict(),"test_sequences":len(f),"test_cells":int(f.cell_id.nunique())}
def main():
 p=argparse.ArgumentParser();p.add_argument("--checkpoint",type=Path,required=True);p.add_argument("--data",type=Path,default=DATA);p.add_argument("--lookback",type=int,default=32);p.add_argument("--mc-dropout",type=int,default=20);p.add_argument("--output",type=Path,default=ROOT/"outputs"/"research"/"reliability"/"grouped_conformal.json");a=p.parse_args();dev=device();d=prepare_mixed(a.data);va=sequences(d,d.validation,a.lookback);te=sequences(d,d.test,a.lookback);m=model(a.checkpoint,va.nfeatures,dev)
 _,_,vy,vp,vs=evaluate(m,loader(va,128),d,dev,a.mc_dropout);_,_,ty,tp,ts=evaluate(m,loader(te,128),d,dev,a.mc_dropout)
 residual=np.abs(vy-vp)/np.maximum(vs,1e-6); vf=pd.DataFrame(va.info,columns=["cell_id","source","cycle_index","actual_rul_cycles","rul_observed"]);vf["score"]=residual
 out={"claim_limit":"Cell grouping changes the calibration target; neither result guarantees coverage under source shift.","calibration_sequences":len(vf),"calibration_cells":int(vf.cell_id.nunique()),"results":{}}
 for nominal in (.90,.95):
  seq=quantile(residual,nominal);cell=vf.groupby("cell_id").score.max().to_numpy();grp=quantile(cell,nominal)
  out["results"][str(nominal)]={"sequence_split":result("sequence_split",seq*ts,tp,ty,te.info),"cell_grouped_max_residual":result("cell_grouped_max_residual",grp*ts,tp,ty,te.info),"cell_grouped_target":"A calibration cell contributes its maximum standardized residual; reports simultaneous-within-cell proxy coverage, not pointwise marginal calibration."}
 a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(out,indent=2));print(json.dumps({"output":str(a.output),"calibration_cells":out["calibration_cells"]},indent=2))
if __name__=='__main__':main()
