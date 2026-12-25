"""Paired policy and fixed-controller comparisons, retaining all trials and seeds."""
import json
from pathlib import Path
from collections import Counter
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
OUT = ROOT/"benchmarks/v2"
FIG = ROOT/"docs/images/v2"
RUN = ROOT/"results/v2"
SPLITS = {'original':('',2000),'extra':('extra',3000),'holdout':('holdout',4000),'blind':('blind',5000)}
CORE = ["warm_start","cruise","fixed32","fixed44"]
KEYS = ['split','train_seed','scenario_seed','traffic_density']


def load():
    frames,actions,budgets = [],[],[]
    for split,(folder,start) in SPLITS.items():
        roads = {}
        methods=CORE + (['residual','adaptive'] if start<=3000 else []) + (['pace'] if start<=4000 else [])
        for method in methods:
            for seed in range(1 if method.startswith('fixed') else 3):
                path=RUN/folder/f'{method}-{seed}'
                d=pd.read_csv(path/'eval.csv')
                assert len(d)==24 and set(d.train_seed)=={seed} and set(d.method)=={method}
                assert set(zip(d.scenario_seed,d.traffic_density))=={(i,v) for i in range(start,start+12) for v in [.03,.1]}
                if split=='original':
                    if method=='warm_start':
                        source=ROOT/'results/transfer'/path.name
                        pd.testing.assert_frame_equal(d,pd.read_csv(source/'eval.csv'),rtol=1e-5,atol=1e-6)
                    if not method.startswith('fixed'):
                        meta=json.loads(((source if method=='warm_start' else path)/'run.json').read_text())
                        assert meta['realized_steps']==65536 and meta['workers']==2
                        budgets.append(dict(method=method,seed=seed,workers=2,steps=65536,
                            pretraining=311296 if method=='warm_start' else 0))
                frames.append(d.assign(split=split,arrival_s=d.steps.where(d.success==1)*0.1))
                traces=json.loads((path/'trajectories.json').read_text())
                assert len(traces)==len(d)
                for trace,row in zip(traces,d.itertuples()):
                    k=trace['scenario'],trace['traffic_density']
                    assert k==(row.scenario_seed,row.traffic_density)
                    assert len(trace['actions'])==len(trace['speeds'])==row.steps
                    if k not in roads:
                        roads[k]=(trace['road'],trace['route'][0])
                    assert trace['road']==roads[k][0] and np.allclose(trace['route'][0],roads[k][1])
                    if method in ('adaptive','pace','cruise'):
                        counts=Counter(trace['actions'])
                        actions.append([split,method,seed,*k,counts[0],counts[1],counts[2]])
    pd.DataFrame(actions,columns=['split','method','seed','map','density','target24','target32','target44']).to_csv(OUT/'actions.csv',index=False)
    pd.DataFrame(budgets).to_csv(OUT/'training-budget.csv',index=False)
    return pd.concat(frames,ignore_index=True)


def summary(d, keys, name):
    t=d.groupby(keys,sort=False).agg(episodes=('success','size'),arrivals=('success','sum'),
        collisions=('collision','sum'),offroad=('out_of_road','sum'),completion=('completion','mean'),
        rmse_m=('lateral_rmse_m','mean'),speed_kmh=('mean_speed_kmh','mean'),mean_arrival_s=('arrival_s','mean'))
    t.to_csv(OUT/name)
    return t


def pairs(d):
    final=d[d.method=='cruise'].copy()
    all_pairs=[]
    for baseline in ['warm_start','fixed32','fixed44']:
        fixed=baseline.startswith('fixed')
        keys=[k for k in KEYS if k!='train_seed' or not fixed]
        t=final.merge(d[d.method==baseline],on=keys,validate='many_to_one' if fixed else 'one_to_one',suffixes=('','_old'))
        assert len(t)==len(final)
        diffs=t[KEYS].copy()
        diffs['vs']=baseline
        for k in ['success','collision','out_of_road','completion','lateral_rmse_m','arrival_s']:
            diffs[k+'_delta']=t[k]-t[k+'_old']
        all_pairs.append(diffs)
    all_pairs=pd.concat(all_pairs)
    all_pairs.to_csv(OUT/'paired.csv',index=False)
    all_pairs.groupby(['split','vs']).mean(numeric_only=True).filter(regex='_delta$').to_csv(OUT/'mean-delta.csv')


def trace(folder,method,scenario,density):
    records=json.loads((RUN/folder/f'{method}-0/trajectories.json').read_text())
    return next(x for x in records if x['scenario']==scenario and x['traffic_density']==density)


def scenes():
    fig,axes=plt.subplots(1,3,figsize=(12,4.7),layout='constrained')
    for ax,(folder,k,v) in zip(axes,[('',2000,.03),('',2008,.03),('blind',5000,.1)]):
        base=trace(folder,'cruise',k,v)
        for lane in base['road']:
            ax.plot(*np.asarray(lane).T,color='#adbcca',lw=.8)
        for method,label,col in [('warm_start','Warm-start PPO','#b75335'),('fixed44','Fixed 44 km/h','#526b86'),('cruise','Speed-selecting PPO','#008474')]:
            xy=np.asarray(trace(folder,method,k,v)['route'])
            ax.plot(*xy.T,color=col,lw=2.2,label=label)
            ax.scatter(*xy[-1],c=col,s=90,marker='x',lw=2,zorder=6)
        ax.set_aspect('equal')
        ax.set_title(f'Map {k}    density {v:.2f}',fontsize=13)
        ax.axis('off')
    fig.legend(*axes[0].get_legend_handles_labels(),loc='outside lower center',ncol=3,frameon=False,fontsize=12)
    fig.savefig(FIG/'paired-scenes.png',dpi=180)
    plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(11.8,4.6),layout='constrained',sharey=True)
    for ax,k in zip(axes,[2000,2008]):
        for method,col,label in [('fixed32','#577290','Fixed 32'),('fixed44','#be622f','Fixed 44'),('cruise','#008474','PPO speed')]:
            t=trace('',method,k,.03)
            seconds=np.arange(1,len(t['speeds'])+1)*.1
            ax.plot(seconds,t['speeds'],label=label,color=col,lw=2.2)
            ax.scatter(seconds[-1],t['speeds'][-1],marker='x',color=col,s=60)
        ax.step(seconds,np.array([24,32,44])[t['actions']],where='pre',label='PPO target',color='#152c48',ls='--',lw=1.4)
        ax.set(title=f'Map {k}     density 0.03',xlabel='Simulation time (s)',ylim=(0,48))
        ax.spines[['top','right']].set_visible(False)
        ax.grid(alpha=.2)
    axes[0].set_ylabel('Speed (km/h)')
    fig.legend(*axes[0].get_legend_handles_labels(),loc='outside lower center',ncol=4,frameon=False)
    fig.savefig(FIG/'speed-traces.png',dpi=180)
    plt.close(fig)


if __name__=='__main__':
    OUT.mkdir(parents=True,exist_ok=True)
    FIG.mkdir(parents=True,exist_ok=True)
    d=load()
    d.to_csv(OUT/'runs.csv',index=False)
    print(summary(d,['split','method'],'summary.csv').round(5).to_string())
    summary(d,['split','method','train_seed'],'by-seed.csv')
    summary(d,['split','method','traffic_density'],'by-density.csv')
    pairs(d)
    scenes()
