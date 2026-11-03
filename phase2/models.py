from __future__ import annotations
import torch
from torch import nn
from torch.autograd import Function

class FeatureGRU(nn.Module):
    def __init__(self, n_features: int, hidden: int = 96, dropout: float = .15):
        super().__init__(); self.gru=nn.GRU(n_features,hidden,batch_first=True,dropout=dropout if 1>1 else 0); self.head=nn.Sequential(nn.Dropout(dropout),nn.Linear(hidden,1))
    def forward(self, x): return (1.30 * torch.sigmoid(self.head(self.gru(x)[0][:,-1]))).squeeze(-1)

class CurveEncoder(nn.Module):
    def __init__(self, dim: int = 64):
        super().__init__(); self.net=nn.Sequential(nn.Conv1d(1,24,5,padding=2),nn.GELU(),nn.MaxPool1d(2),nn.Conv1d(24,48,5,padding=2),nn.GELU(),nn.AdaptiveAvgPool1d(1),nn.Flatten(),nn.Linear(48,dim),nn.GELU())
    def forward(self, x):
        b,t,n=x.shape; return self.net(x.reshape(b*t,1,n)).reshape(b,t,-1)

class Hierarchical(nn.Module):
    def __init__(self, n_features: int, hidden: int = 112, curve_dim: int = 64, dropout: float = .2):
        super().__init__(); self.curve=CurveEncoder(curve_dim); self.gru=nn.GRU(n_features+curve_dim,hidden,batch_first=True); self.drop=nn.Dropout(dropout); self.soh=nn.Linear(hidden,1); self.rul=nn.Linear(hidden,1)
    def encode(self, features, curves): return self.gru(torch.cat([features,self.curve(curves)],-1))[0][:,-1]
    def forward(self, features, curves):
        h=self.drop(self.encode(features,curves))
        return (1.30 * torch.sigmoid(self.soh(h))).squeeze(-1), nn.functional.softplus(self.rul(h)).squeeze(-1)

class Reverse(Function):
    @staticmethod
    def forward(ctx,x,alpha): ctx.alpha=alpha; return x.view_as(x)
    @staticmethod
    def backward(ctx,g): return -ctx.alpha*g, None

def reverse(x, alpha): return Reverse.apply(x,alpha)

class DomainMultiTask(Hierarchical):
    """CPLSTM-style encoder + DANN alignment + heteroscedastic SOH/RUL heads."""
    def __init__(self,n_features:int,hidden:int=128,curve_dim:int=64,dropout:float=.25,domains:int=3):
        super().__init__(n_features,hidden,curve_dim,dropout); self.soh=nn.Linear(hidden,2); self.rul=nn.Linear(hidden,2); self.domain=nn.Sequential(nn.Linear(hidden,96),nn.GELU(),nn.Dropout(dropout),nn.Linear(96,domains)); self.regime=nn.Linear(hidden,3)
    def forward(self,features,curves,alpha:float=0.0):
        h=self.drop(self.encode(features,curves)); soh_raw=self.soh(h); rul_raw=self.rul(h)
        soh=torch.cat((1.30*torch.sigmoid(soh_raw[:,:1]),soh_raw[:,1:]),dim=1)
        rul=torch.cat((nn.functional.softplus(rul_raw[:,:1]),rul_raw[:,1:]),dim=1)
        return soh,rul,self.domain(reverse(h,alpha)),self.regime(h)
