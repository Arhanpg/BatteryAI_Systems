"""Validation-thresholded risk/coverage evaluation on saved prediction files."""
from __future__ import annotations
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
from research.statistics import regression_metrics
ROOT=Path(__file__).resolve().parents[2]
def main():
 p=argparse.ArgumentParser();p.add_argument('--validation-predictions',type=Path,required=True);p.add_argument('--test-predictions',type=Path,required=True);p.add_argument('--output',type=Path,default=ROOT/'outputs'/'research'/'reliability'/'selective_prediction.json');a=p.parse_args()
 va=pd.read_csv(a.validation_predictions);te=pd.read_csv(a.test_predictions)
 need={'actual_soh','predicted_soh','predictive_std'}
 if not need<=set(va) or not need<=set(te):raise ValueError('Both CSVs require actual_soh, predicted_soh, predictive_std')
 # Scores and all thresholds are validation-derived.  Curves are evaluated on test only.
 va=va.assign(score=va.predictive_std);te=te.assign(score=te.predictive_std)
 results=[]
 for coverage in (.50,.60,.70,.80,.90,1.0):
  threshold=float(va.score.quantile(coverage));accepted=te.score<=threshold;sub=te[accepted]
  metrics=regression_metrics(sub.actual_soh,sub.predicted_soh)
  results.append({'target_validation_coverage':coverage,'validation_threshold':threshold,'accepted_fraction_test':float(accepted.mean()),'abstained_fraction_test':float((~accepted).mean()),'selective_mae':metrics['mae'],'selective_rmse':metrics['rmse'],'accepted_count':int(accepted.sum())})
 output={'method':'Validation-quantile uncertainty threshold. Test error never selects the threshold.','results':results,'by_source':[]}
 threshold=float(va.score.quantile(.80))
 for source,g in te.groupby('source'):
  sub=g[g.score<=threshold];m=regression_metrics(sub.actual_soh,sub.predicted_soh);output['by_source'].append({'source':source,'validation_80pct_threshold':threshold,'accepted_fraction':float(len(sub)/len(g)),'selective_mae':m['mae'],'selective_rmse':m['rmse'],'test_cells':int(g.cell_id.nunique())})
 a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(output,indent=2));pd.DataFrame(results).to_csv(a.output.with_suffix('.csv'),index=False);print(json.dumps({'output':str(a.output),'conditions':len(results)},indent=2))
if __name__=='__main__':main()
