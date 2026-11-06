"""Host-side replay of recorded model-ready sequences; not a vehicle test."""
from __future__ import annotations
import argparse,json,time,sys
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path: sys.path.insert(0,str(ROOT))
from phase3.data import prepare_mixed,sequences
from phase3.models import CrossDomainRNN
from phase3.train import DATA
def main():
 p=argparse.ArgumentParser();p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--data',type=Path,default=DATA);p.add_argument('--lookback',type=int,default=32);p.add_argument('--max-samples',type=int,default=2000);p.add_argument('--output',type=Path,default=ROOT/'outputs'/'phase_mcu'/'final'/'telemetry_replay.json');a=p.parse_args();d=prepare_mixed(a.data);store=sequences(d,d.test,a.lookback);m=CrossDomainRNN(store.nfeatures,'lstm',128,64,.20).cpu().eval();m.load_state_dict(torch.load(a.checkpoint,map_location='cpu',weights_only=True));timings=[]
 with torch.no_grad():
  for i in range(min(len(store),a.max_samples)):
   x,c,*_=store[i];t=time.perf_counter();m(torch.as_tensor(x).unsqueeze(0),torch.as_tensor(c).unsqueeze(0),0.);timings.append((time.perf_counter()-t)*1e3)
 out={'claim_limit':'Measured host CPU replay of recorded laboratory sequences. Not MCU, BMS, EV pack, vehicle, energy, or real-time CAN validation.','samples':len(timings),'latency_ms':{'mean':float(np.mean(timings)),'p50':float(np.median(timings)),'p95':float(np.quantile(timings,.95))}};a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
if __name__=='__main__':main()
