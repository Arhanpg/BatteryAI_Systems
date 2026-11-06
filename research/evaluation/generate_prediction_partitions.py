"""Generate validation/test prediction CSVs for threshold-separated studies."""
from __future__ import annotations
import argparse,sys
from pathlib import Path
import pandas as pd
import torch
ROOT=Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from phase3.data import prepare_mixed,sequences
from phase3.models import CrossDomainRNN
from phase3.train import DATA,device,evaluate,loader
def emit(model,store,data,path,mc):
 _,_,y,p,s=evaluate(model,loader(store,128),data,device(),mc)
 out=pd.DataFrame(store.info,columns=['cell_id','source','cycle_index','actual_rul_cycles','rul_observed']).assign(actual_soh=y,predicted_soh=p,predictive_std=s);out.to_csv(path,index=False)
def main():
 p=argparse.ArgumentParser();p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--data',type=Path,default=DATA);p.add_argument('--lookback',type=int,default=32);p.add_argument('--mc-dropout',type=int,default=20);p.add_argument('--output',type=Path,default=ROOT/'outputs'/'research'/'reliability'/'prediction_partitions');a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True);d=prepare_mixed(a.data);va=sequences(d,d.validation,a.lookback);te=sequences(d,d.test,a.lookback);m=CrossDomainRNN(va.nfeatures,'lstm',128,64,.20).to(device());m.load_state_dict(torch.load(a.checkpoint,map_location=device(),weights_only=True));emit(m,va,d,a.output/'validation_predictions.csv',a.mc_dropout);emit(m,te,d,a.output/'test_predictions.csv',a.mc_dropout);print(a.output)
if __name__=='__main__':main()
