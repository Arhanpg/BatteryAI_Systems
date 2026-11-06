"""Measure CPU dynamic-INT8 parity; static INT8 is attempted only if supported."""
from __future__ import annotations
import argparse,json,time,sys
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path: sys.path.insert(0,str(ROOT))
from phase3.data import prepare_mixed,sequences
from phase3.models import CrossDomainRNN
from phase3.train import DATA,device,evaluate,loader
def size(m):
 import io
 b=io.BytesIO();torch.save(m.state_dict(),b);return len(b.getvalue())
def main():
 p=argparse.ArgumentParser();p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--data',type=Path,default=DATA);p.add_argument('--lookback',type=int,default=32);p.add_argument('--iterations',type=int,default=250);p.add_argument('--output',type=Path,default=ROOT/'outputs'/'phase_mcu'/'final'/'quantization.json');a=p.parse_args();d=prepare_mixed(a.data);te=sequences(d,d.test,a.lookback);m=CrossDomainRNN(te.nfeatures,'lstm',128,64,.20).cpu().eval();m.load_state_dict(torch.load(a.checkpoint,map_location='cpu',weights_only=True));q=torch.quantization.quantize_dynamic(m,{torch.nn.Linear,torch.nn.LSTM},dtype=torch.qint8).eval();fp=evaluate(m,loader(te,128),d,torch.device('cpu'),1)[0];qi=evaluate(q,loader(te,128),d,torch.device('cpu'),1)[0];x,c,*_=te[0];x=torch.as_tensor(x).unsqueeze(0);c=torch.as_tensor(c).unsqueeze(0)
 def bench(model):
  for _ in range(10):model(x,c,0.)
  values=[]
  with torch.no_grad():
   for _ in range(a.iterations):t=time.perf_counter();model(x,c,0.);values.append((time.perf_counter()-t)*1e3)
  return {'p50_ms':float(np.median(values)),'p95_ms':float(np.quantile(values,.95))}
 out={'method':'CPU dynamic INT8 measured on this host; static integer graph conversion is NOT claimed. Calibration test data was not used.','fp32':{'size_bytes':size(m),'soh':fp,'latency':bench(m)},'dynamic_int8':{'size_bytes':size(q),'soh':qi,'latency':bench(q)},'soh_mae_drift':float(qi['mae']-fp['mae']),'static_int8':'NOT_ATTEMPTED: recurrent operator/backend support must be validated per target toolchain.'};a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
if __name__=='__main__':main()
