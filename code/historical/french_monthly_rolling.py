"""Historically invested benchmark-relative strategy comparison from official Kenneth R. French monthly CSV ZIPs.

Reproducible evaluation: long-only, fully invested portfolios of (US market, 1-month Tbill, sector or
style portfolios), quarterly rebalance, estimated using past 120 monthly observations.
The constraints are convex, fixed-state-coupling (paired) distance analogues; they imply conservative
bounds for unweighted empirical Wp, but are not identical to freely coupled distributional Wp.

Run:
 python french_monthly_rolling.py --factors ...zip --industries ...zip --styles ...zip --out DIR
"""
from __future__ import annotations
import argparse,hashlib,zipfile,re,os,time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import minimize

KINDS=('W2','W3','Weighted W2','Adaptive')
CALIBS=('broad','lower-tail')
TARGET=.02  # matched hypothetical 2% monthly RMS benchmark displacement
REF_TAIL_SHARE=.20
TRAIN=120
EVAL_START='2000-01'


def extract_text(path):
    with zipfile.ZipFile(path) as z:
        fn=next(n for n in z.namelist() if n.lower().endswith('.csv'))
        return z.read(fn).decode('latin-1'), fn


def parse_panel(path, panel):
    raw,_=extract_text(path)
    lines=raw.splitlines()
    if panel=='factors':
        hd=next(i for i,s in enumerate(lines) if s.replace(' ','').startswith(',Mkt-RF,SMB,HML,RF'))
    else:
        hd=next(i for i,s in enumerate(lines) if 'Average Value Weighted Returns -- Monthly' in s)+1
    cols=[c.strip() for c in lines[hd].split(',')][1:]
    rec=[]
    for line in lines[hd+1:]:
        vals=[x.strip() for x in line.split(',')]
        if len(vals)!=len(cols)+1 or not re.fullmatch(r'\d{6}',vals[0]):
            if rec:break
            else:continue
        try: row=[float(a)/100 for a in vals[1:]]
        except ValueError:continue
        row=[np.nan if (a<=-0.99 or abs(a)>5) else a for a in row]
        rec.append([pd.Period(vals[0],freq='M')]+row)
    if not rec:raise RuntimeError(f'Could not parse monthly panel in {path}')
    return pd.DataFrame(rec,columns=['month']+cols).drop_duplicates('month').set_index('month').sort_index()


def build_panels(factors,industry,style):
    ff=parse_panel(factors,'factors').loc[:'2026-09']; i=parse_panel(industry,'industries').loc[:'2026-09']; s=parse_panel(style,'styles').loc[:'2026-09']
    if any(frame.index.min() > pd.Period('1926-07', freq='M') or frame.index.max() < pd.Period('2026-09', freq='M') for frame in (ff,i,s)):
        raise ValueError('Historical inputs must cover July 1926 through September 2026.')
    ff['Market']=ff['Mkt-RF']+ff['RF']
    panels={}
    for name,frame in [('Ten industries',i),('Six size/value',s)]:
        x=ff[['RF','Market']].join(frame,how='inner')
        x=x.replace([np.inf,-np.inf],np.nan).dropna()
        x=x.loc[(x> -1).all(axis=1)]
        panels[name]=x
    meta={'factors':len(ff),'industries':len(i),'style':len(s), 'first':str(ff.index[0]),'last':str(ff.index[-1]),'SHA256':{Path(p).name:hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in [factors,industry,style]}}
    return panels,meta


def risk_bottom(y, mat, alpha=.10):
    """Equal-probability expected shortfall with possible fractional tail scenario."""
    n=len(y); k=alpha*n
    ix=np.argsort(y,kind='stable')
    whole=int(np.floor(k)); extra=k-whole
    sw=np.zeros(n)
    if whole:sw[ix[:whole]]=1/k
    if extra>1e-12:sw[ix[whole]]=extra/k
    return float(sw@y),sw@mat


def calc_pen_grad(d,A,kind,wr):
    n=len(d); sq=d*d
    if kind=='W2':
        pen=float(np.mean(sq));gr=2*(d@A)/n
    elif kind=='W3':
        pen=float(np.mean(np.abs(d)**3));gr=3*((d*np.abs(d))@A)/n
    elif kind=='Weighted W2':
        pen=float(np.mean(wr*sq));gr=2*((wr*d)@A)/n
    elif kind=='Adaptive':
        # support weights w∈[.5,1.5], E w=1, maximises squared displacement.
        n_top=n//2; n_bottom=n-n_top
        ind=np.argsort(sq,kind='stable')
        k=np.zeros(n);k[ind[-n_top:]]=1.
        if n%2: k[ind[-n_top-1]]=.5
        pen=float(.5*np.mean(sq)+np.mean(k*sq));gr=2*(((.5+k)*d)@A)/n
    else:raise KeyError(kind)
    return pen,gr


def metric_pen(d,kind,wr):return calc_pen_grad(d,np.zeros((len(d),1)),kind,wr)[0]


def radius_scale(ref,kind,wr):return max(metric_pen(ref,kind,wr),1e-10)


def opt_quarter(train, kind, calibration='broad', target=TARGET, nstart=1):
    """Convex sample problem. x includes cash and non-market satellite weights; market=1-sum(x)."""
    ret=train.to_numpy();
    market=ret[:,1];A=np.column_stack([ret[:,0]-market,ret[:,2:]-market[:,None]])
    n,p=A.shape
    order=np.argsort(market,kind='stable'); rank=np.empty(n);rank[order]=(np.arange(n)+.5)/n
    wr=(1+rank)/1.5
    if calibration=='broad':
        ref=np.full(n,target)
    elif calibration=='lower-tail':
        ref=np.zeros(n);low=int(np.ceil(REF_TAIL_SHARE*n));ref[order[:low]]=.05  # five-point improvement concentrated in the bottom fifth
    else:raise ValueError(calibration)
    eps=radius_scale(ref,kind,wr)
    def f(x):
        v,gr=risk_bottom(market+A@x,A)
        return -v,-gr+2e-8*x
    def con(x):
        val,gr=calc_pen_grad(A@x,A,kind,wr)
        return (eps-val)/eps,-gr/eps
    def obj(x):return f(x)[0]+1e-8*float(np.dot(x,x))
    def jac(x):return f(x)[1]
    def funcon(x):return con(x)[0]
    def jaccon(x):return con(x)[1]
    constraints=[{'type':'ineq','fun':funcon,'jac':jaccon},
                 {'type':'ineq','fun':lambda x:1-float(np.sum(x)),'jac':lambda x:-np.ones(p)}]
    bounds=[(0,1)]*p
    x0=np.zeros(p)
    res=minimize(obj,x0,jac=jac,method='SLSQP',constraints=constraints,bounds=bounds,options={'ftol':5e-11,'maxiter':600})
    # Secondary warm-start may improve near non-differentiable CVaR kinks
    if ((not res.success) or funcon(res.x)<-5e-7):
        seed=np.zeros(p);seed[0]=min(.25, target/(max(.001,np.std(market-train.RF.to_numpy()))))
        res2=minimize(obj,seed,jac=jac,method='SLSQP',constraints=constraints,bounds=bounds,options={'ftol':1e-10,'maxiter':1000})
        if (res2.success and funcon(res2.x)>=-1e-6 and (not res.success or obj(res2.x)<=obj(res.x)+1e-7)):
            res=res2
    x=np.clip(res.x,0,1); w=np.r_[x[0],max(0,1-sum(x)),x[1:]]  # cash, market, industries/styles
    pen=metric_pen(A@x,kind,wr)
    residual=max(0.,pen/eps-1.,-min(w),abs(sum(w)-1.))
    ok=residual<1e-5 and ((res.success) or (abs(obj(x)-obj(x0))>1e-8 and res.status==8))
    return dict(weights=w, success=ok, message=res.message, penalty=pen, eps=eps, residual=residual,
                training_tail=risk_bottom(ret@w,np.empty((n,0)))[0],benchmark_training_tail=risk_bottom(market,np.empty((n,0)))[0], nit=res.nit)


def calc_oos(returns,w,bench):
    r=returns@w;return r


def run(panels,start=EVAL_START,train_months=TRAIN,calibs=CALIBS,verbose=True):
    res=[]; weights=[]; fails=[];t0=time.time(); fee=0.001  # 10 basis points per unit of one-way turnover
    for universe,df in panels.items():
        base=df.index >= pd.Period(start,'M')
        months=df.index[base]
        quarters=sorted(set((m.year,(m.month-1)//3) for m in months))
        drifted={}
        for qi,(year,quart) in enumerate(quarters):
            start_per=pd.Period(f'{year}-{quart*3+1:02d}',freq='M')
            tr=df.loc[df.index<start_per].tail(train_months)
            te=df.loc[(df.index>=start_per)&(df.index<start_per+3)]
            if len(tr)<train_months or len(te)==0:continue
            for cal in calibs:
                for ki in KINDS:
                    o=opt_quarter(tr,ki,cal)
                    if not o['success']:
                        fails.append(dict(universe=universe,quarter=str(start_per),calibration=cal,distance=ki,reason=str(o['message']),residual=o['residual']))
                        continue
                    wt=o['weights']; key=(cal,ki)
                    pre=drifted.get(key,None)
                    if pre is None:
                        pre=np.zeros(len(wt));pre[1]=1.  # initial benchmark-only holdings
                    turnover=.5*float(np.sum(np.abs(wt-pre)))
                    holdings=wt.copy()
                    for kk,(month,row) in enumerate(te.iterrows()):
                        asset_r=row.to_numpy();rr=float(asset_r@holdings);bm=float(row['Market'])
                        cost=fee*turnover if kk==0 else 0.
                        net=(1-cost)*(1+rr)-1
                        res.append(dict(universe=universe,month=str(month),quarter=str(start_per),calibration=cal,distance=ki,portfolio_return=rr,net_return=net,transaction_cost_fraction=cost,quarter_turnover=turnover if kk==0 else 0.,benchmark_return=bm,active_return=rr-bm,train_tail=o['training_tail'],benchmark_train_tail=o['benchmark_training_tail'],penalty=o['penalty'],radius_squared=o['eps'],constraint_relative_residual=o['residual'],cash_weight=holdings[0],market_weight=holdings[1],satellite_weight=holdings[2:].sum()))
                        holdings=holdings*(1+asset_r)/(1+rr)
                    drifted[key]=holdings
                    weights.append(dict(universe=universe,quarter=str(start_per),calibration=cal,distance=ki,turnover_at_rebalance=turnover,**{c:float(v) for c,v in zip(df.columns,wt)}))
            if verbose and (qi%16==0):print(f'{universe}: {start_per} [{qi+1}/{len(quarters)}], time {time.time()-t0:.1f}s',flush=True)
    return pd.DataFrame(res),pd.DataFrame(weights),pd.DataFrame(fails)


def summarize(ret, w):
    df=ret.copy();ws=w.copy()
    df['month']=pd.PeriodIndex(df.month,freq='M')
    summ=[]
    for (uni,cal,kind),g in df.groupby(['universe','calibration','distance']):
        g=g.sort_values('month')
        p=g.portfolio_return.to_numpy();b=g.benchmark_return.to_numpy();a=p-b
        if np.any(p<=-1):raise ValueError('Portfolio month lost more than 100%')
        wv=ws[(ws.universe==uni)&(ws.calibration==cal)&(ws.distance==kind)].copy()
        turn=wv.turnover_at_rebalance.to_numpy()
        net=g.net_return.to_numpy()
        ann=12.
        summ.append(dict(universe=uni,calibration=cal,distance=kind,n_months=len(g),start=str(g.month.iloc[0]),end=str(g.month.iloc[-1]),
             gross_CAGR=float(np.exp(12*np.mean(np.log1p(p)))-1),net_CAGR_10bps=float(np.exp(12*np.mean(np.log1p(net)))-1),market_CAGR=float(np.exp(12*np.mean(np.log1p(b)))-1),
             annualized_mean_active=float(12*np.mean(a)),active_mean_t_stat=float(np.mean(a)/(np.std(a,ddof=1)/np.sqrt(len(a)))),
             active_vol_ann=float(np.std(a,ddof=1)*np.sqrt(12)),tracking_RMSE_month=float(np.sqrt(np.mean(a*a))),
             worst_10pct_monthly_return=float(risk_bottom(p,np.empty((len(p),0)))[0]),
             market_worst_10pct_monthly_return=float(risk_bottom(b,np.empty((len(b),0)))[0]),
             lower_tail_gain=float(risk_bottom(p,np.empty((len(p),0)))[0]-risk_bottom(b,np.empty((len(b),0)))[0]),
             mean_quarterly_one_way_turnover=float(np.mean(turn)) if len(turn) else np.nan,
             mean_cash_weight=float(g.cash_weight.mean()),mean_market_weight=float(g.market_weight.mean()),
             positive_months=int(np.sum(a>0)),negative_months=int(np.sum(a<0))))
    return pd.DataFrame(summ)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--factors',required=True);ap.add_argument('--industries',required=True);ap.add_argument('--styles',required=True);
    ap.add_argument('--out',default='historical_french_results');ap.add_argument('--start',default=EVAL_START);ap.add_argument('--train-months',type=int,default=TRAIN)
    args=ap.parse_args()
    out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    panel,meta=build_panels(args.factors,args.industries,args.styles)
    print(meta,flush=True)
    for k,p in panel.items():print(k,len(p),p.index.min(),p.index.max(),list(p.columns),flush=True)
    ret,weights,fails=run(panel,start=args.start,train_months=args.train_months)
    ret.to_csv(out/'monthly_out_of_sample.csv',index=False);weights.to_csv(out/'quarterly_weights.csv',index=False);fails.to_csv(out/'solver_issues.csv',index=False)
    sm=summarize(ret,weights);sm.to_csv(out/'historical_summary.csv',index=False)
    pd.Series(meta).to_json(out/'data_metadata.json',indent=2)
    if len(fails): raise RuntimeError(f'{len(fails)} unsuccessful quarterly solves; see solver_issues.csv')
    print('\nSOLVER FAILS',len(fails),'out of',len(weights)+len(fails),flush=True)
    print(sm[['universe','calibration','distance','lower_tail_gain','tracking_RMSE_month','gross_CAGR','mean_quarterly_one_way_turnover']].to_string(index=False),flush=True)

if __name__=='__main__':main()
