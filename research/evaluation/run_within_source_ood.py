"""Validation-thresholded synthetic sensor-corruption OOD screening."""
from __future__ import annotations
import argparse,json,sys
from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path: sys.path.insert(0,str(ROOT))
from phase3.data import prepare_mixed,sequences
from research.statistics import auroc
def ap(labels,scores):
 order=np.argsort(-scores); y=np.asarray(labels,bool)[order];hit=np.cumsum(y);prec=hit/np.arange(1,len(y)+1);return float(prec[y].sum()/max(1,y.sum()))
def score(x,c,s):return np.sqrt(np.mean(((x-c)/s)**2,axis=1))
def main():
 p=argparse.ArgumentParser();p.add_argument('--data',type=Path,default=ROOT/'outputs'/'phase1'/'model_ready_all_sources.parquet');p.add_argument('--lookback',type=int,default=32);p.add_argument('--output',type=Path,default=ROOT/'outputs'/'research'/'reliability'/'within_source_ood.json');a=p.parse_args();d=prepare_mixed(a.data);tr=sequences(d,d.train,a.lookback);va=sequences(d,d.validation,a.lookback);te=sequences(d,d.test,a.lookback)
 def v(store):return np.stack([store[i][0][-1] for i in range(len(store))])
 tx,vx,ex=v(tr),v(va),v(te);center=np.median(tx,0);scale=np.median(np.abs(tx-center),0)*1.4826;scale=np.where(scale>1e-6,scale,1.)
 threshold=float(np.quantile(score(vx,center,scale),.99));rng=np.random.default_rng(20261105);cases={'gaussian_sensor_noise':ex+rng.normal(0,.75,ex.shape),'sensor_bias':ex+.75,'stuck_at_feature':np.repeat(ex[:,:1],ex.shape[1],axis=1),'missing_temperature_proxy':ex.copy()}
 temp=np.array([i for i,f in enumerate(d.features) if f.startswith('temperature_') and not f.endswith('_available')]);cases['missing_temperature_proxy'][:,temp]=0.
 rows=[]
 for source in sorted(set(x[1] for x in te.info)):
  idx=np.array([x[1]==source for x in te.info]);clean=ex[idx]
  for name,corrupted in cases.items():
   c=corrupted[idx];labels=np.r_[np.zeros(len(clean),bool),np.ones(len(c),bool)];scores=np.r_[score(clean,center,scale),score(c,center,scale)];neg=scores[:len(clean)];pos=scores[len(clean):]
   rows.append({'source':source,'condition':name,'synthetic':True,'auroc':auroc(labels,scores),'auprc':ap(labels,scores),'threshold_selected_on_validation':threshold,'tpr_at_validation_threshold':float((pos>threshold).mean()),'fpr_at_validation_threshold':float((neg>threshold).mean()),'n_clean':len(clean),'n_corrupt':len(c)})
 out={'claim_limit':'Synthetic sensor corruption/OOD only. This does not demonstrate naturally observed battery-fault detection. Threshold selected on validation data.','rows':rows};a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(out,indent=2));pd.DataFrame(rows).to_csv(a.output.with_suffix('.csv'),index=False);print(json.dumps({'output':str(a.output),'rows':len(rows)},indent=2))
if __name__=='__main__':main()
