"""Five-seed, source-held-out partial-telemetry study.

Unlike Phase 4 mixed-source testing, the held-out public source is excluded
from fitting, preprocessing and early stopping.  The partial model receives
prefix augmentation only from the two training sources.
"""
from __future__ import annotations

import argparse, json, sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path: sys.path.insert(0,str(ROOT))

from phase3.data import prepare, sequences
from phase3.models import CrossDomainRNN
from phase3.train import device, evaluate, loader, set_seed, train_base
from phase4.data import PartialTelemetryDataset
from phase4.run import fit_partial
from research.statistics import cell_bootstrap

DATA=ROOT/"outputs"/"phase1"/"model_ready_all_sources.parquet"
CONDITIONS={"full":1.0,"prefix_50":.50,"prefix_25":.25,"voltage_only":.25}


def complete(path: Path) -> bool:
    return all((path/n).exists() and (path/n).stat().st_size for n in ("config.json","metrics.json","baseline_lstm.pt","partial_robust_lstm.pt","predictions.csv"))


def prediction_frame(model, store, data, features, fraction, batch, mc, temp_missing=False):
    ds=PartialTelemetryDataset(store,features,data.imputer,data.scaler,fraction,mask_temperature=temp_missing)
    _,_,y,p,sd=evaluate(model,loader(ds,batch),data,device(),mc)
    out=pd.DataFrame(store.info,columns=["cell_id","source","cycle_index","actual_rul_cycles","rul_observed"])
    return out.assign(actual_soh=y,predicted_soh=p,predictive_std=sd)


def main() -> None:
    p=argparse.ArgumentParser(description="Run strict LODO partial-telemetry experiments")
    p.add_argument("--data",type=Path,default=DATA);p.add_argument("--sources",default="CALCE,MIT,XJTU");p.add_argument("--seeds",default="11,22,33,44,55")
    p.add_argument("--epochs",type=int,default=50);p.add_argument("--batch-size",type=int,default=128);p.add_argument("--lookback",type=int,default=32);p.add_argument("--hidden",type=int,default=128);p.add_argument("--dropout",type=float,default=.20);p.add_argument("--lr",type=float,default=1e-3);p.add_argument("--weight-decay",type=float,default=1e-4);p.add_argument("--rul-weight",type=float,default=.15);p.add_argument("--domain-weight",type=float,default=.03);p.add_argument("--patience",type=int,default=8);p.add_argument("--mc-dropout",type=int,default=20);p.add_argument("--bootstrap-repeats",type=int,default=1000);p.add_argument("--output",type=Path,default=ROOT/"outputs"/"lodo_partial_telemetry");p.add_argument("--resume",action=argparse.BooleanOptionalAction,default=True);p.add_argument("--dry-run",action="store_true")
    args=p.parse_args(); output_root=args.output
    # This study deliberately fixes both candidates to LSTM: the comparison is
    # full-input versus partial-input augmentation, not an architecture search.
    # ``train_base`` is shared with Phase 3 and expects this field.
    args.model = "lstm"
    for source in args.sources.split(","):
      for seed_text in args.seeds.split(","):
        seed=int(seed_text); out=output_root/source/f"seed{seed}"
        if args.resume and complete(out):
            print(f"SKIP complete: {out}"); continue
        set_seed(seed); out.mkdir(parents=True,exist_ok=True)
        data=prepare(args.data,source,adapt_fraction=.20,include_availability_masks=True,label_mode="native")
        train,valid,test=sequences(data,data.train,args.lookback),sequences(data,data.validation,args.lookback),sequences(data,data.test,args.lookback)
        contract={"study":"strict_lodo_partial_telemetry","heldout_source":source,"seed":seed,"data":str(args.data),"rows":len(data.frame),"features":data.features,"lookback":args.lookback,"test_cells":len(set(x[0] for x in test.info)),"selection":"validation sources only; held-out source excluded from preprocessing/training/early stopping","conditions":{"full":"all model-ready inputs","prefix_50":"first 50% voltage prefix; unavailable current/time/full-cycle features masked","prefix_25":"first 25% voltage prefix; unavailable current/time/full-cycle features masked","voltage_only":"same 25% voltage-only surrogate (not raw partial charge)","missing_temperature":"full curve with temperature values masked to training median"}}
        if args.dry_run:
            print(json.dumps(contract,indent=2)); continue
        (out/"config.json").write_text(json.dumps({**contract,**vars(args)},default=str,indent=2))
        args.output=out
        baseline,hist=train_base(args,data,train,valid);torch.save(baseline.state_dict(),out/"baseline_lstm.pt")
        robust=CrossDomainRNN(train.nfeatures,"lstm",args.hidden,64,args.dropout).to(device());robust.load_state_dict(baseline.state_dict())
        augmented=PartialTelemetryDataset(train,data.features,data.imputer,data.scaler,1.0,augment=True,seed=seed)
        robust,robust_hist=fit_partial(robust,augmented,PartialTelemetryDataset(valid,data.features,data.imputer,data.scaler,.50),data,args,out)
        all_predictions=[]; result={**contract,"conditions":contract["conditions"],"models":{}}
        for name,fraction in CONDITIONS.items():
            for label,model in (("baseline_lstm",baseline),("partial_robust_lstm",robust)):
                frame=prediction_frame(model,test,data,data.features,fraction,args.batch_size,args.mc_dropout)
                m=cell_bootstrap(frame,"actual_soh","predicted_soh",repeats=args.bootstrap_repeats,seed=seed)
                result["models"].setdefault(label,{})[name]=m
                frame["model"]=label;frame["condition"]=name;frame["seed"]=seed;all_predictions.append(frame)
        for label,model in (("baseline_lstm",baseline),("partial_robust_lstm",robust)):
            frame=prediction_frame(model,test,data,data.features,1.0,args.batch_size,args.mc_dropout,temp_missing=True)
            m=cell_bootstrap(frame,"actual_soh","predicted_soh",repeats=args.bootstrap_repeats,seed=seed)
            result["models"].setdefault(label,{})["missing_temperature"]=m
            frame["model"]=label;frame["condition"]="missing_temperature";frame["seed"]=seed;all_predictions.append(frame)
        pred=pd.concat(all_predictions,ignore_index=True); pred.to_csv(out/"predictions.csv",index=False)
        pd.DataFrame(hist+robust_hist).to_csv(out/"history.csv",index=False);(out/"metrics.json").write_text(json.dumps(result,indent=2));print(json.dumps({"heldout":source,"seed":seed,"output":str(out)},indent=2))
    if not args.dry_run: summarize(output_root)


def summarize(root: Path) -> None:
    frames=[]
    for path in root.glob("*/*/predictions.csv"):
        df=pd.read_csv(path); frames.append(df)
    if not frames:return
    allp=pd.concat(frames,ignore_index=True); rows=[]
    for key,g in allp.groupby(["source","model","condition"]):
        per_seed=g.groupby("seed").apply(lambda x: np.mean(np.abs(x.actual_soh-x.predicted_soh)),include_groups=False)
        rows.append({"heldout_source":key[0],"model":key[1],"condition":key[2],"soh_mae_mean":float(per_seed.mean()),"soh_mae_std":float(per_seed.std(ddof=1)) if len(per_seed)>1 else 0.,"seeds":int(len(per_seed))})
    pd.DataFrame(rows).to_csv(root/"lodo_partial_summary.csv",index=False)


if __name__=="__main__": main()
