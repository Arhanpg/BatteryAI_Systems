"""Check ONNX export compatibility; an export is not a claim of MCU support."""
from __future__ import annotations
import argparse,json,sys
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path: sys.path.insert(0,str(ROOT))
from phase3.models import CrossDomainRNN
def main():
 p=argparse.ArgumentParser();p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--features',type=int,default=40);p.add_argument('--lookback',type=int,default=32);p.add_argument('--output',type=Path,default=ROOT/'outputs'/'phase_mcu'/'final');a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True);m=CrossDomainRNN(a.features,'lstm',128,64,.20).eval();m.load_state_dict(torch.load(a.checkpoint,map_location='cpu',weights_only=True));x=torch.zeros(1,a.lookback,a.features);c=torch.zeros(1,a.lookback,128);out=a.output/'selected_lstm.onnx';status={'onnx_export':'NOT_ATTEMPTED','claim_limit':'ONNX export compatibility is not MCU-toolchain compatibility.'}
 try:
  torch.onnx.export(m,(x,c,0.0),out,input_names=['features','curves','reversal_weight'],output_names=['soh','rul','domain'],opset_version=17);status['onnx_export']='SUCCESS';status['path']=str(out)
 except Exception as e: status['onnx_export']='FAILED';status['error']=f'{type(e).__name__}: {e}'
 (a.output/'export_compatibility.json').write_text(json.dumps(status,indent=2));print(json.dumps(status,indent=2))
if __name__=='__main__':main()
