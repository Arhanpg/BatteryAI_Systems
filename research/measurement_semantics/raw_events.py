"""Safe raw-signal utilities used by Gate 2.1 reconstruction."""
from __future__ import annotations
import numpy as np

def clean_time_signal(time, current):
 t=np.asarray(time,dtype=float).reshape(-1);i=np.asarray(current,dtype=float).reshape(-1);n=min(len(t),len(i));t,i=t[:n],i[:n];valid=np.isfinite(t)&np.isfinite(i);return t[valid],i[valid]

def integrate_abs_ah(time,current):
 """Integrate |I| over monotonic positive time steps; return diagnostics."""
 t,i=clean_time_signal(time,current)
 if len(t)<2:return np.nan,{'status':'INSUFFICIENT_SAMPLES','samples':len(t)}
 dt=np.diff(t);valid=dt>0
 if not valid.any():return np.nan,{'status':'NO_POSITIVE_TIMESTEPS','samples':len(t),'nonpositive_intervals':len(dt)}
 q=float(np.sum((np.abs(i[:-1][valid])+np.abs(i[1:][valid]))*.5*dt[valid])/3600)
 return q,{'status':'OK','samples':len(t),'nonpositive_intervals':int((~valid).sum()),'timestamp_discontinuities':int((dt<0).sum())}

def sign_summary(time,current,sign_convention='UNKNOWN'):
 t,i=clean_time_signal(time,current); q,diag=integrate_abs_ah(t,i)
 summary={'current_sign_convention':sign_convention,'current_mean_a':float(np.mean(i)) if len(i) else np.nan,'current_std_a':float(np.std(i)) if len(i) else np.nan,'current_min_a':float(np.min(i)) if len(i) else np.nan,'current_max_a':float(np.max(i)) if len(i) else np.nan,'integrated_absolute_capacity_ah':q,**diag}
 if sign_convention not in {'POSITIVE_DISCHARGE','NEGATIVE_DISCHARGE'}:summary.update({'integrated_discharge_capacity_ah':np.nan,'integrated_charge_capacity_ah':np.nan,'sign_status':'UNRESOLVED_NO_DIRECTIONAL_INTEGRATION'})
 else:
  discharge=i>0 if sign_convention=='POSITIVE_DISCHARGE' else i<0;charge=~discharge
  def area(mask):
   if len(t)<2:return np.nan
   dt=np.diff(t);valid=(dt>0)&mask[:-1]&mask[1:];return float(np.sum((np.abs(i[:-1][valid])+np.abs(i[1:][valid]))*.5*dt[valid])/3600)
  summary.update({'integrated_discharge_capacity_ah':area(discharge),'integrated_charge_capacity_ah':area(charge),'sign_status':'DIRECTIONAL'})
 return summary

def cutoff_status(voltage,lower=None,upper=None,tol=.02):
 v=np.asarray(voltage,dtype=float).reshape(-1);v=v[np.isfinite(v)]
 return {'voltage_min_v':float(v.min()) if len(v) else np.nan,'voltage_max_v':float(v.max()) if len(v) else np.nan,'reached_lower_cutoff':bool(v.min()<=lower+tol) if len(v) and lower is not None else None,'reached_upper_cutoff':bool(v.max()>=upper-tol) if len(v) and upper is not None else None}
