"""Analytical model-resource report; never claims physical MCU measurement."""
from __future__ import annotations
import argparse,json,sys
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path: sys.path.insert(0,str(ROOT))
from phase3.models import CrossDomainRNN
def main():
 p=argparse.ArgumentParser();p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--features',type=int,default=40);p.add_argument('--lookback',type=int,default=32);p.add_argument('--output',type=Path,default=ROOT/'outputs'/'phase_mcu'/'final'/'embedded_resource_analysis.json');a=p.parse_args();m=CrossDomainRNN(a.features,'lstm',128,64,.20);m.load_state_dict(torch.load(a.checkpoint,map_location='cpu',weights_only=True));params=sum(x.numel() for x in m.parameters());input_bytes=a.lookback*(a.features+128)*4
 lstm=4*128*(a.features+64+128+1)*a.lookback;conv=(32*5*128)+(64*32*5*64);linear=64*64+128*2+128*2+128*96+96*3
 report={'claim':'MCU-class resource-feasibility proxy; no board latency, power, flash, RAM or vehicle measurement.', 'parameters':params,'weight_bytes_fp32':params*4,'weight_bytes_int8_ideal':params,'input_tensor_bytes_fp32':input_bytes,'activation_memory_note':'Peak activation memory requires backend graph planning; this is an input-plus-curve-encoder-output proxy, not measured peak RAM.','activation_proxy_bytes_fp32':input_bytes,'macs_analytical_per_inference':int(lstm+conv+linear),'operator_inventory':['Conv1d','GELU','MaxPool1d','AdaptiveAvgPool1d','Linear','LSTM','Dropout'], 'static_int8_status':'NOT_ATTEMPTED_BY_THIS_ANALYSIS; run evaluate_quantization.py after checking backend export compatibility.'}
 a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
if __name__=='__main__':main()
