from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader

from .data import prepare, sequences
from .models import CrossDomainRNN
from research.statistics import cell_bootstrap

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "outputs" / "phase1" / "model_ready_all_sources.parquet"


def set_seed(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    if torch.cuda.is_available(): torch.backends.cudnn.benchmark = True


def device(): return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def nll(mean, logvar, target, mask=None):
    loss = .5 * (torch.exp(-logvar) * (target - mean).square() + logvar)
    if mask is not None:
        return loss[mask].mean() if mask.any() else mean.sum() * 0
    return loss.mean()


def metrics(y, pred):
    if len(y) == 0: return {"count": 0}
    y, pred = np.asarray(y), np.asarray(pred); ss = np.sum((y-y.mean())**2)
    return {"count":int(len(y)), "mae":float(np.mean(np.abs(y-pred))), "rmse":float(np.sqrt(np.mean((y-pred)**2))), "r2":float(1-np.sum((y-pred)**2)/ss) if ss > 0 else None}


def loader(store, batch, shuffle=False):
    return DataLoader(store, batch_size=batch, shuffle=shuffle, num_workers=0, pin_memory=torch.cuda.is_available())


def evaluate(model, batches, data, dev, mc=20):
    model.eval(); all_y=[]; all_p=[]; all_sd=[]; all_r=[]; all_rp=[]
    # MC dropout is used only for prediction sampling; batch normalization is absent.
    model.train()
    with torch.no_grad():
        for x,c,y,r,rm,dom,_ in batches:
            x,c,y,r,rm = x.to(dev),c.to(dev),y.to(dev),r.to(dev),rm.to(dev)
            draws=[]; vars=[]; rdraws=[]
            for _ in range(mc):
                so, ru, _ = model(x,c,0.0); draws.append(so[:,0]); vars.append(torch.exp(so[:,1])); rdraws.append(ru[:,0])
            stacked=torch.stack(draws); pred=stacked.mean(0); sd=torch.sqrt(torch.stack(vars).mean(0)+stacked.var(0,unbiased=False))
            all_y.extend(y.cpu().numpy()); all_p.extend(pred.cpu().numpy()); all_sd.extend(sd.cpu().numpy())
            if rm.any():
                raw=np.expm1(r[rm].cpu().numpy()*data.rul_std+data.rul_mean)
                rpred=np.expm1(torch.stack(rdraws).mean(0)[rm].cpu().numpy()*data.rul_std+data.rul_mean)
                all_r.extend(raw); all_rp.extend(rpred)
    model.eval()
    return metrics(all_y,all_p), metrics(all_r,all_rp), np.asarray(all_y),np.asarray(all_p),np.asarray(all_sd)


def train_base(args, data, tr, va):
    dev=device(); model=CrossDomainRNN(tr.nfeatures,args.model,args.hidden,64,args.dropout).to(dev)
    opt=torch.optim.AdamW(model.parameters(),lr=args.lr,weight_decay=args.weight_decay)
    train_loader, val_loader=loader(tr,args.batch_size,True),loader(va,args.batch_size)
    best=np.inf; stalled=0; history=[]; out=args.output
    for epoch in range(1,args.epochs+1):
        model.train(); losses=[]
        for x,c,y,r,rm,dom,_ in train_loader:
            x,c,y,r,rm,dom=x.to(dev),c.to(dev),y.to(dev),r.to(dev),rm.to(dev),dom.to(dev); opt.zero_grad()
            alpha=min(1.0,epoch/max(1,args.epochs//2)); so,ru,dp=model(x,c,alpha)
            loss=nll(so[:,0],so[:,1],y)+args.rul_weight*nll(ru[:,0],ru[:,1],r,rm)+args.domain_weight*nn.functional.cross_entropy(dp,dom)
            loss.backward(); nn.utils.clip_grad_norm_(model.parameters(),1.0); opt.step(); losses.append(loss.item())
        m,_,_,_,_=evaluate(model,val_loader,data,dev,args.mc_dropout)
        history.append({"epoch":epoch,"train_loss":float(np.mean(losses)),"validation_soh_rmse":m["rmse"]})
        if m["rmse"]<best:
            best=m["rmse"]; stalled=0; torch.save(model.state_dict(),out/"base_best.pt")
        else:
            stalled+=1
            if stalled>=args.patience: break
    model.load_state_dict(torch.load(out/"base_best.pt",map_location=dev,weights_only=True))
    return model,history


def adapt(model, args, data, adaptation):
    """Few-shot simulation: labels from held-out adaptation *cells* only; test cells remain unseen."""
    if args.mode != "few_shot": return []
    dev=device(); model.to(dev); model.train()
    # Preserve generic encoder and adapt output heads only, reducing overfit on a small customer pilot.
    for p in list(model.curve.parameters())+list(model.temporal.parameters()): p.requires_grad=False
    opt=torch.optim.AdamW(filter(lambda p:p.requires_grad,model.parameters()),lr=args.adapt_lr)
    history=[]
    for epoch in range(1,args.adapt_epochs+1):
        losses=[]
        for x,c,y,r,rm,_,_ in loader(adaptation,args.batch_size,True):
            x,c,y,r,rm=x.to(dev),c.to(dev),y.to(dev),r.to(dev),rm.to(dev);opt.zero_grad();so,ru,_=model(x,c,0.)
            loss=nll(so[:,0],so[:,1],y)+args.rul_weight*nll(ru[:,0],ru[:,1],r,rm);loss.backward();opt.step();losses.append(loss.item())
        history.append({"adapt_epoch":epoch,"adapt_loss":float(np.mean(losses))})
    return history


def main():
    p=argparse.ArgumentParser(description="Phase 3 cross-domain battery adaptation")
    p.add_argument("--model",choices=["lstm","gru"],default="lstm"); p.add_argument("--holdout-source",choices=["CALCE","MIT","XJTU"],required=True)
    p.add_argument("--mode",choices=["zero_shot","few_shot"],default="zero_shot");p.add_argument("--adapt-fraction",type=float,default=.20);p.add_argument("--adapt-epochs",type=int,default=12);p.add_argument("--adapt-lr",type=float,default=3e-4)
    p.add_argument("--data",type=Path,default=DATA);p.add_argument("--epochs",type=int,default=50);p.add_argument("--batch-size",type=int,default=128);p.add_argument("--lookback",type=int,default=32);p.add_argument("--hidden",type=int,default=128);p.add_argument("--dropout",type=float,default=.20);p.add_argument("--lr",type=float,default=1e-3);p.add_argument("--weight-decay",type=float,default=1e-4);p.add_argument("--rul-weight",type=float,default=.15);p.add_argument("--domain-weight",type=float,default=.03);p.add_argument("--mc-dropout",type=int,default=20);p.add_argument("--patience",type=int,default=8);p.add_argument("--seed",type=int,default=42);p.add_argument("--bootstrap-repeats",type=int,default=1000);p.add_argument("--output-root",type=Path,default=ROOT/"outputs"/"phase3_research");p.add_argument("--include-availability-masks",action=argparse.BooleanOptionalAction,default=True);p.add_argument("--label-mode",choices=["native","relative_early"],default="native");p.add_argument("--dry-run",action="store_true")
    args=p.parse_args(); set_seed(args.seed)
    tag=f"lodo_{args.holdout_source}_{args.mode}_{args.model}_{args.label_mode}_{'masks' if args.include_availability_masks else 'no_masks'}_seed{args.seed}"; args.output=args.output_root/tag;args.output.mkdir(parents=True,exist_ok=True)
    data=prepare(args.data,args.holdout_source,args.adapt_fraction,args.include_availability_masks,args.label_mode); tr=sequences(data,data.train,args.lookback);va=sequences(data,data.validation,args.lookback);ad=sequences(data,data.adaptation,args.lookback);te=sequences(data,data.test,args.lookback)
    contract={"holdout_source":args.holdout_source,"mode":args.mode,"model":args.model,"seed":args.seed,"availability_masks_included":args.include_availability_masks,"label_mode":args.label_mode,"rows":len(data.frame),"features":data.features,"train_sequences":len(tr),"adaptation_sequences":len(ad),"test_sequences":len(te),"device":str(device()),"cuda_available":torch.cuda.is_available(),"torch":torch.__version__,"cuda_build":torch.version.cuda}
    if args.dry_run: print(json.dumps(contract,indent=2));return
    (args.output/"config.json").write_text(json.dumps({**vars(args),**contract,"data":str(args.data),"output":str(args.output)},indent=2,default=str))
    model,history=train_base(args,data,tr,va); adapt_history=adapt(model,args,data,ad); torch.save(model.state_dict(),args.output/"final.pt")
    dev=device(); vm,vr,vy,vp,vs=evaluate(model,loader(va,args.batch_size),data,dev,args.mc_dropout); tm,trul,y,pred,std=evaluate(model,loader(te,args.batch_size),data,dev,args.mc_dropout)
    q=float(np.quantile(np.abs(vy-vp)/np.maximum(vs,1e-6),.95)); coverage=float((np.abs(y-pred)<=q*std).mean())
    records=pd.DataFrame(te.info,columns=["cell_id","source","cycle_index","actual_rul_cycles","rul_observed"]).assign(actual_soh=y,predicted_soh=pred,predictive_std=std)
    soh_ci=cell_bootstrap(records,"actual_soh","predicted_soh",repeats=args.bootstrap_repeats,seed=args.seed)
    result={**contract,"selection_metric":"validation SOH RMSE only; held-out test metrics are not used for model selection","validation_soh":vm,"validation_rul":vr,"test_soh":tm,"test_soh_cell_bootstrap":soh_ci,"test_rul":{**trul,"selection_note":"RUL is evaluated only for sequences with independently observed EOL; it is not representative of censored/unobserved-EOL cells."},"conformal":{"calibration_multiplier":q,"test_95_coverage":coverage,"mean_interval_width":float(np.mean(2*q*std))},"base_epochs":len(history),"adapt_epochs":len(adapt_history)}
    (args.output/"metrics.json").write_text(json.dumps(result,indent=2)); pd.DataFrame(history+adapt_history).to_csv(args.output/"history.csv",index=False)
    records.to_csv(args.output/"test_predictions.csv",index=False)
    print(json.dumps(result,indent=2))
