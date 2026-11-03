from __future__ import annotations
import argparse, json, random, time
from pathlib import Path
import numpy as np
import pandas as pd
from .data import prepare, make_static, make_sequences, save_preprocessor
try:
    import torch
    from torch import nn
    from torch.utils.data import DataLoader, TensorDataset
    TORCH_ERROR = None
except (ImportError, OSError) as exc:
    torch = None; nn = None; DataLoader = None; TensorDataset = None; TORCH_ERROR = str(exc)

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'outputs'/'phase1'/'model_ready_all_sources.parquet'

def seed(v):
    random.seed(v); np.random.seed(v)
    if torch is not None: torch.manual_seed(v); torch.cuda.manual_seed_all(v)
def metric(y,p):
    if len(y)==0:return {"count":0}
    y=np.asarray(y);p=np.asarray(p); ss=np.sum((y-y.mean())**2)
    return {"count":int(len(y)),"mae":float(np.mean(np.abs(y-p))),"rmse":float(np.mean((y-p)**2)**.5),"r2":float(1-np.sum((y-p)**2)/ss) if len(y)>1 and ss>0 else None,"max_abs_error":float(np.max(np.abs(y-p)))}

class NumpyRidge:
    def __init__(self, alpha): self.alpha=alpha
    def fit(self,x,y):
        x=np.asarray(x,float); self.mean_=x.mean(0); self.bias_=float(np.mean(y)); z=x-self.mean_; eye=np.eye(z.shape[1]); self.coef_=np.linalg.solve(z.T@z+self.alpha*eye,z.T@(y-self.bias_)); return self
    def predict(self,x): return (np.asarray(x)-self.mean_)@self.coef_+self.bias_

class NumpyPCR:
    def __init__(self, components, alpha): self.components=components; self.alpha=alpha
    def fit(self,x,y):
        self.mean_=np.mean(x,0); _,_,vt=np.linalg.svd(x-self.mean_,full_matrices=False); self.components_=vt[:self.components]; self.ridge_=NumpyRidge(self.alpha).fit((x-self.mean_)@self.components_.T,y); return self
    def predict(self,x): return self.ridge_.predict((np.asarray(x)-self.mean_)@self.components_.T)
def nll(mean,logvar,target,mask=None):
    loss=.5*(torch.exp(-logvar)*(target-mean).square()+logvar)
    return loss[mask].mean() if mask is not None and mask.any() else (loss.mean() if mask is None else mean.sum()*0)
def device(): return torch.device('cuda' if torch.cuda.is_available() else 'cpu') if torch is not None else 'pytorch-unavailable'
def outdir(args):
    tag=args.experiment if args.experiment=='mixed' else f'lodo_{args.holdout_source}'
    p=ROOT/'outputs'/'phase2'/tag/args.model; p.mkdir(parents=True,exist_ok=True); return p
def write(path,obj): path.write_text(json.dumps(obj,indent=2),encoding='utf-8')
def save_preds(path,info,y,p,extra=None):
    d=pd.DataFrame(info,columns=['cell_id','source','cycle_index']); d['actual_soh']=y; d['predicted_soh']=p
    if extra:
        for k,v in extra.items():d[k]=v
    d.to_csv(path,index=False)

def static_train(args, prep, kind):
    tr=make_static(prep,prep.train_mask); va=make_static(prep,prep.val_mask); te=make_static(prep,prep.test_mask)
    xtr,ytr=tr[0],tr[1]; xva,yva=va[0],va[1]; xte,yte=te[0],te[1]
    if kind=='pcr':
        n=min(args.pca_components,xtr.shape[1],len(xtr)-1); model=NumpyPCR(n,args.ridge_alpha).fit(xtr,ytr)
    else: model=NumpyRidge(args.ridge_alpha).fit(xtr,ytr)
    # The Phase 1 SOH label contract is [0, 1.30].  Linear baselines can
    # otherwise emit impossible negative or multi-times-nominal health values.
    out=outdir(args); preds={'validation':np.clip(model.predict(xva),0.0,1.30),'test':np.clip(model.predict(xte),0.0,1.30)}
    metrics={'model':kind,'validation_soh':metric(yva,preds['validation']),'test_soh':metric(yte,preds['test']),"ridge_alpha":args.ridge_alpha}
    if kind=='pcr': metrics['pca_components']=int(model.components)
    write(out/'metrics.json',metrics); save_preds(out/'test_predictions.csv',[(r.cell_id,r.source,int(r.cycle_index)) for _,r in te[4].iterrows()],yte,preds['test']); save_preprocessor(prep,out/'preprocessor.pkl')
    import pickle
    with open(out/'model.pkl','wb') as f:pickle.dump(model,f)
    return metrics

def eval_deep(model,loader,kind,dev,mc=0):
    model.eval(); ys=[]; ps=[]; rs=[]; rp=[]; sig=[]; infos=[]
    if mc: model.train()
    with torch.no_grad():
        for batch in loader:
            x,c,y,r,rm,dom,reg=[z.to(dev) for z in batch]
            if kind=='gru': soh=model(x); rul=None; std=None
            elif kind=='hierarchical':soh,rul=model(x,c);std=None
            else:
                if mc:
                    draws=[model(x,c,0)[0][:,0] for _ in range(mc)]; soh=torch.stack(draws).mean(0); std=torch.stack(draws).std(0)
                    _,rout,_,_=model(x,c,0); rul=rout[:,0]
                else:
                    sout,rout,_,_=model(x,c,0);soh=sout[:,0];rul=rout[:,0];std=torch.exp(.5*sout[:,1])
            ys.extend(y.cpu().numpy());ps.extend(soh.cpu().numpy()); infos.extend(zip(dom.cpu().numpy(),reg.cpu().numpy()))
            if rul is not None: rs.extend(r[rm].cpu().numpy());rp.extend(rul[rm].cpu().numpy())
            if std is not None:sig.extend(std.cpu().numpy())
    extra={}
    if sig:
        s=np.asarray(sig); err=np.abs(np.asarray(ys)-np.asarray(ps)); extra={'mean_predictive_std':float(s.mean()),'error_std_correlation':float(np.corrcoef(s,err)[0,1]) if len(s)>2 and s.std()>0 else None,
        'interval_95_coverage':float((err<=1.96*s).mean()),'interval_95_mean_width':float((3.92*s).mean())}
    return metric(np.asarray(ys),np.asarray(ps)),metric(np.asarray(rs),np.asarray(rp)),np.asarray(ys),np.asarray(ps),extra

def deep_train(args,prep,kind):
    if torch is None: raise RuntimeError(f"{kind} requires a working PyTorch runtime. Current import error: {TORCH_ERROR}")
    from .models import FeatureGRU, Hierarchical, DomainMultiTask
    look=args.lookback; tr=make_sequences(prep,prep.train_mask,look); va=make_sequences(prep,prep.val_mask,look); te=make_sequences(prep,prep.test_mask,look)
    train_loader=DataLoader(tr,batch_size=args.batch_size,shuffle=True,num_workers=0); val_loader=DataLoader(va,batch_size=args.batch_size); test_loader=DataLoader(te,batch_size=args.batch_size)
    dev=device(); nf=tr.nfeatures
    model=FeatureGRU(nf,args.hidden,args.dropout) if kind=='gru' else (Hierarchical(nf,args.hidden,64,args.dropout) if kind=='hierarchical' else DomainMultiTask(nf,args.hidden,64,args.dropout))
    model.to(dev); opt=torch.optim.AdamW(model.parameters(),lr=args.lr,weight_decay=args.weight_decay); best=float('inf'); history=[]; out=outdir(args); patience=0
    for epoch in range(1,args.epochs+1):
        model.train(); losses=[]
        for batch in train_loader:
            x,c,y,r,rm,dom,reg=[z.to(dev) for z in batch]; opt.zero_grad()
            if kind=='gru': loss=nn.functional.mse_loss(model(x),y)
            elif kind=='hierarchical':
                soh,rul=model(x,c); loss=nn.functional.mse_loss(soh,y)+args.rul_weight*nn.functional.smooth_l1_loss(rul[rm],r[rm]) if rm.any() else nn.functional.mse_loss(soh,y)
            else:
                alpha=min(1.,epoch/max(1,args.epochs//2)); so,rout,dp,rp=model(x,c,alpha); loss=nll(so[:,0],so[:,1],y)+args.rul_weight*nll(rout[:,0],rout[:,1],r,rm)+args.domain_weight*nn.functional.cross_entropy(dp,dom)+args.regime_weight*nn.functional.cross_entropy(rp,reg)
            loss.backward(); nn.utils.clip_grad_norm_(model.parameters(),1.0); opt.step(); losses.append(loss.item())
        val_soh,_,_,_,_=eval_deep(model,val_loader,kind,dev); history.append({'epoch':epoch,'train_loss':float(np.mean(losses)),'validation_rmse':val_soh['rmse']})
        if val_soh['rmse'] < best:
            best=val_soh['rmse']; patience=0; torch.save(model.state_dict(),out/'best.pt')
        else:
            patience+=1
            if patience>=args.patience:break
    model.load_state_dict(torch.load(out/'best.pt',map_location=dev,weights_only=True)); vs,vr,_,_,ve=eval_deep(model,val_loader,kind,dev,mc=args.mc_dropout if kind=='domain_mtl' else 0); ts,trul,y,p,extra=eval_deep(model,test_loader,kind,dev,mc=args.mc_dropout if kind=='domain_mtl' else 0)
    metrics={'model':kind,'device':str(dev),'parameters':sum(x.numel() for x in model.parameters()),'best_validation_soh':vs,'best_validation_rul':vr,'test_soh':ts,'test_rul':trul,'uncertainty':extra,'epochs_completed':len(history),'lookback':look}
    write(out/'metrics.json',metrics); pd.DataFrame(history).to_csv(out/'history.csv',index=False); save_preds(out/'test_predictions.csv',te.info,y,p); save_preprocessor(prep,out/'preprocessor.pkl'); return metrics

def main():
    p=argparse.ArgumentParser(); p.add_argument('--model',choices=['ridge','pcr','gru','hierarchical','domain_mtl','all'],required=True);p.add_argument('--experiment',choices=['mixed','leave-one-source-out'],default='mixed');p.add_argument('--holdout-source',choices=['CALCE','MIT','XJTU']);p.add_argument('--data',type=Path,default=DATA);p.add_argument('--epochs',type=int,default=35);p.add_argument('--batch-size',type=int,default=128);p.add_argument('--lookback',type=int,default=32);p.add_argument('--hidden',type=int,default=112);p.add_argument('--dropout',type=float,default=.2);p.add_argument('--lr',type=float,default=1e-3);p.add_argument('--weight-decay',type=float,default=1e-4);p.add_argument('--ridge-alpha',type=float,default=2.0);p.add_argument('--pca-components',type=int,default=24);p.add_argument('--rul-weight',type=float,default=.15);p.add_argument('--domain-weight',type=float,default=.03);p.add_argument('--regime-weight',type=float,default=.05);p.add_argument('--mc-dropout',type=int,default=20);p.add_argument('--patience',type=int,default=8);p.add_argument('--seed',type=int,default=42);p.add_argument('--dry-run',action='store_true');args=p.parse_args()
    if args.experiment=='leave-one-source-out' and not args.holdout_source:p.error('--holdout-source is required for leave-one-source-out')
    seed(args.seed); prep=prepare(args.data,args.experiment,args.holdout_source); contract={'data':str(args.data),'rows':len(prep.frame),'features':prep.features,'experiment':args.experiment,'holdout_source':args.holdout_source,'device':str(device()),'cuda_available':bool(torch is not None and torch.cuda.is_available()),'pytorch_error':TORCH_ERROR}
    if args.dry_run:
        sequences=make_sequences(prep,prep.train_mask,args.lookback); contract['train_sequence_shape']=list(sequences.shape); print(json.dumps(contract,indent=2));return
    models=['ridge','pcr','gru','hierarchical','domain_mtl'] if args.model=='all' else [args.model]; results={}
    for m in models:
        args.model=m; out=outdir(args); write(out/'config.json',{**vars(args),**contract,'data':str(args.data)}); results[m]=static_train(args,prep,m) if m in ['ridge','pcr'] else deep_train(args,prep,m)
    print(json.dumps(results,indent=2))
