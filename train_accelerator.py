"""All-three-source SOH workload builder and hardware-aware recurrent benchmark.

This intentionally fails closed: a run cannot silently train on only one source.
MATLAB fields are read from the schemas verified in the supplied local archives.
"""
from __future__ import annotations
import argparse, json, shutil, tempfile, zipfile, time
from pathlib import Path
import numpy as np
import pandas as pd
import scipy.io
import h5py
import torch
from torch import nn

SOURCES = {"CALCE": "University of maryland", "MIT": "MIT Standford", "XJTU": "XJTU Dataset"}

def require_sources(root: Path):
    missing = [k for k, v in SOURCES.items() if not (root / v).is_dir()]
    if missing: raise FileNotFoundError(f"All three source folders are required; missing {missing}")

def normalized_rows(source, cell, capacity, protocol="unknown"):
    q = np.asarray(capacity, dtype=float).reshape(-1)
    q = q[np.isfinite(q) & (q > 0)]
    if len(q) < 12: return []
    base = np.median(q[: min(10, len(q))])
    return [{"source":source,"cell_id":f"{source}:{cell}","protocol":protocol,
             "cycle":i,"soh":float(v/base),"capacity_ah":float(v)} for i,v in enumerate(q)]

def xjtu_rows(root: Path, work: Path):
    rows=[]
    for archive in (root / SOURCES["XJTU"]).glob("drive-download*.zip"):
        with zipfile.ZipFile(archive) as z:
            members=[m for m in z.namelist() if m.endswith('.mat') and 'battery-' in m]
            for member in members:
                local=work / Path(member).name
                with z.open(member) as src, open(local,'wb') as dst: shutil.copyfileobj(src,dst)
                try:
                    mat=scipy.io.loadmat(local, squeeze_me=True, struct_as_record=False)
                    summary=mat['summary']
                    rows += normalized_rows('XJTU', member, summary.discharge_capacity_Ah, Path(member).parent.name)
                finally: local.unlink(missing_ok=True)
    return rows

def h5_value(f, ref):
    """Dereference a MATLAB-v7.3 field and return a flat numeric vector."""
    a=np.asarray(ref)
    if a.size == 0: return np.array([])
    obj=f[a.reshape(-1)[0]] if a.dtype == h5py.ref_dtype else ref
    return np.asarray(obj).squeeze()

def mit_rows(root: Path, work: Path):
    rows=[]; archive=root / SOURCES['MIT'] / 'archive.zip'
    with zipfile.ZipFile(archive) as z:
        members=[m for m in z.namelist() if m.endswith('.mat')]
        for member in members:
            local=work / Path(member).name
            with z.open(member) as src, open(local,'wb') as dst: shutil.copyfileobj(src,dst)
            try:
                with h5py.File(local,'r') as f:
                    b=f['batch']; summaries=b['summary']
                    # MIT stores a MATLAB struct array; each item is a reference to a summary struct.
                    for i, ref in enumerate(np.asarray(summaries).reshape(-1)):
                        s=f[ref]
                        keys=set(s.keys())
                        qkey=next((k for k in ('QDischarge','discharge_capacity_Ah','Qd') if k in keys), None)
                        if qkey is not None:
                            rows += normalized_rows('MIT', f'{Path(member).stem}_{i}', h5_value(f,s[qkey]), Path(member).stem)
            finally: local.unlink(missing_ok=True)
    return rows

def calce_rows(root: Path, work: Path):
    rows=[]
    calce_root=root / SOURCES['CALCE']
    archives=sorted(list(calce_root.glob('CS2_*.zip')) + list(calce_root.glob('CX2_*.zip')))
    for archive in archives:
        capacities=[]
        with zipfile.ZipFile(archive) as z:
            # The local CALCE archives contain Channel_* sheets, not a separate
            # Statistics_* workbook.  Recover one capacity value per cycle here.
            books=sorted(m for m in z.namelist() if m.lower().endswith(('.xlsx','.xls')))
            for member in books:
                local=work / Path(member).name
                with z.open(member) as src, open(local,'wb') as dst: shutil.copyfileobj(src,dst)
                try:
                    sheets=pd.ExcelFile(local).sheet_names
                    channel=next((s for s in sheets if str(s).lower().startswith('channel_')),None)
                    if channel is None: continue
                    df=pd.read_excel(local,sheet_name=channel)
                    cycle_col=next((c for c in df.columns if str(c).strip().lower()=='cycle_index'),None)
                    q_col=next((c for c in df.columns if str(c).strip().lower()=='discharge_capacity(ah)'),None)
                    if cycle_col is None or q_col is None: continue
                    df['_cycle']=pd.to_numeric(df[cycle_col],errors='coerce')
                    df['_q']=pd.to_numeric(df[q_col],errors='coerce')
                    for _,g in df.dropna(subset=['_cycle','_q']).groupby('_cycle',sort=True):
                        q=g['_q'].to_numpy(float)
                        # The instrument counter can be cumulative or cycle-reset;
                        # max-min handles both charge/discharge traces safely.
                        cap=float(np.nanmax(q)-np.nanmin(q))
                        if cap > 0.02: capacities.append(cap)
                except Exception as exc:
                    print(f'CALCE skipped {member}: {exc}')
                finally: local.unlink(missing_ok=True)
        rows += normalized_rows('CALCE', archive.stem, capacities, archive.stem.split('_')[0])
    return rows

def make_sequences(frame, lookback=16):
    x=[]; y=[]; groups=[]
    for cell,g in frame.sort_values('cycle').groupby('cell_id'):
        vals=g.soh.to_numpy(np.float32)
        for i in range(lookback, len(vals)):
            x.append(vals[i-lookback:i,None]); y.append(vals[i]); groups.append(cell)
    return np.stack(x),np.asarray(y,np.float32),np.asarray(groups)

class RNN(nn.Module):
    def __init__(self, kind):
        super().__init__(); self.rnn=(nn.GRU if kind=='gru' else nn.LSTM)(1,32,batch_first=True); self.out=nn.Linear(32,1)
    def forward(self,x): return self.out(self.rnn(x)[0][:,-1]).squeeze(-1)

def latency_ms(model, example, runs=100):
    """Median single-item CPU latency; this is a benchmark, not an MCU claim."""
    model.eval()
    with torch.inference_mode():
        for _ in range(10): model(example)
        ts=[]
        for _ in range(runs):
            t=time.perf_counter(); model(example); ts.append((time.perf_counter()-t)*1000)
    return float(np.median(ts))

def saved_size_kb(model, path):
    torch.save(model.state_dict(), path)
    return round(path.stat().st_size/1024, 2)

def magnitude_prune(model, sparsity=0.50):
    weights=[p.detach().abs().reshape(-1) for p in model.parameters() if p.ndim > 1]
    threshold=torch.quantile(torch.cat(weights), sparsity)
    with torch.no_grad():
        for p in model.parameters():
            if p.ndim > 1: p.mul_(p.abs() >= threshold)
    return float(threshold)

def main():
    p=argparse.ArgumentParser(); p.add_argument('--root',type=Path,required=True); p.add_argument('--all-sources',action='store_true',required=True)
    p.add_argument('--architecture',choices=['gru','lstm'],default='gru'); p.add_argument('--epochs',type=int,default=30); args=p.parse_args()
    require_sources(args.root); out=Path(__file__).parent/'outputs'; out.mkdir(exist_ok=True); work=Path(tempfile.mkdtemp(prefix='battery_accel_'))
    try:
        rows=calce_rows(args.root,work)+mit_rows(args.root,work)+xjtu_rows(args.root,work)
    finally: shutil.rmtree(work,ignore_errors=True)
    df=pd.DataFrame(rows); found=set(df.source.unique()) if not df.empty else set()
    if found != set(SOURCES): raise RuntimeError(f'All sources required; parsed {sorted(found)}')
    df.to_parquet(out/'all_three_sources_cycle_table.parquet',index=False)
    cells=np.array(sorted(df.cell_id.unique())); rng=np.random.default_rng(42); rng.shuffle(cells); test=set(cells[-max(1,len(cells)//5):])
    x,y,g=make_sequences(df); train=~np.isin(g,list(test)); model=RNN(args.architecture); opt=torch.optim.Adam(model.parameters(),lr=1e-3)
    tx,ty=torch.tensor(x[train]),torch.tensor(y[train]);
    for _ in range(args.epochs): opt.zero_grad(); loss=nn.functional.mse_loss(model(tx),ty); loss.backward(); opt.step()
    test_x=torch.tensor(x[~train]); example=test_x[:1]
    with torch.no_grad(): pred=model(test_x).numpy()
    fp32_path=out/'fp32_model.pt'
    metrics={'architecture':args.architecture,'rows':len(df),'cells':len(cells),'test_cells':len(test),
             'test_rmse':float(np.sqrt(np.mean((pred-y[~train])**2))),'sources':sorted(found),
             'fp32_parameter_count':sum(p.numel() for p in model.parameters()),
             'fp32_size_kb':saved_size_kb(model,fp32_path),'fp32_cpu_median_latency_ms':latency_ms(model,example)}
    prune_threshold=magnitude_prune(model)
    with torch.no_grad(): pruned_pred=model(test_x).numpy()
    metrics.update({'pruning_sparsity_target':0.50,'pruning_threshold':prune_threshold,
                    'pruned_test_rmse':float(np.sqrt(np.mean((pruned_pred-y[~train])**2))),
                    'pruned_fp32_size_kb':saved_size_kb(model,out/'pruned_fp32_model.pt'),
                    'pruned_cpu_median_latency_ms':latency_ms(model,example)})
    quantized=torch.quantization.quantize_dynamic(model.cpu(),{nn.GRU,nn.LSTM,nn.Linear},dtype=torch.qint8)
    with torch.no_grad(): qpred=quantized(test_x).numpy()
    quant_path=out/'pruned_dynamic_int8_model.pt'
    torch.save(quantized.state_dict(),quant_path)
    metrics.update({'dynamic_int8_test_rmse':float(np.sqrt(np.mean((qpred-y[~train])**2))),
                    'dynamic_int8_size_kb':round(quant_path.stat().st_size/1024,2),
                    'dynamic_int8_cpu_median_latency_ms':latency_ms(quantized,example)})
    try:
        torch.onnx.export(model, example, out/'pruned_fp32_model.onnx', input_names=['soh_history'], output_names=['predicted_soh'], opset_version=17)
        metrics['onnx_export']='pruned_fp32_model.onnx'
    except Exception as exc: metrics['onnx_export_error']=str(exc)
    (out/'metrics.json').write_text(json.dumps(metrics,indent=2)); print(json.dumps(metrics,indent=2))
if __name__=='__main__': main()
