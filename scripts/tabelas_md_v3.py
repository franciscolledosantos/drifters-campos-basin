"""Gera as Tabelas 1 e 3 (markdown) da v3 (GLORYS12 + ERA5) com IC por bootstrap de derivadores."""
import pandas as pd, numpy as np
R='resultados/'; rng=np.random.default_rng(1)
ORD=['Persistence','GLORYS12 (OpenDrift-equivalent)','GLORYS12 + calibrated windage','GLORYS12 + windage + r0 decay','Hybrid ridge','Hybrid ridge + history','Hybrid LightGBM','Hybrid MLP','Hybrid LightGBM + history','Hybrid Transformer']
NOME={'GLORYS12 (OpenDrift-equivalent)':'GLORYS12','GLORYS12 + calibrated windage':'GLORYS12 + windage','GLORYS12 + windage + r0 decay':'GLORYS12 + windage + r₀ decay'}
def tab(cv):
    s='' if cv=='drifter' else '_cvano'
    a=pd.read_csv(f'{R}resultados_deriva_glorys_era5{s}_v3.csv'); b=pd.read_csv(f'{R}baselines_residuo_era5{s}.csv'); b=b[~b.model.isin(a.model.unique())]
    d=pd.concat([a,b]); d=d[d.model.isin(ORD)]
    ids=np.array(sorted(d.ID.unique())); B=[rng.choice(len(ids),len(ids)) for _ in range(2000)]
    def boot(m,v):
        g=d[d.model==m].groupby('ID')[v].agg(['sum','count']).reindex(ids).fillna(0).values
        bs=[g[b,0].sum()/g[b,1].sum() for b in B]; return g[:,0].sum()/g[:,1].sum(),*np.percentile(bs,[2.5,97.5])
    p=d.pivot_table(index=['ID','i0'],columns='model',values='d72'); ref='GLORYS12 + calibrated windage'
    L=['| Model | 24 h | 48 h | 72 h | Median 72 h | Skill 72 h | Δ72 h vs. windage | Undrogued 72 h | Drogued 72 h |','|---|---|---|---|---|---|---|---|---|']
    for m in ORD:
        c=[]
        for v,f in [('d24','%.1f'),('d48','%.1f'),('d72','%.1f')]:
            x,lo,hi=boot(m,v); c.append(f'{f%x} [{f%lo}, {f%hi}]')
        med=d[d.model==m].d72.median(); x,lo,hi=boot(m,'ss72')
        if m==ref: dd='–'
        else:
            df=(p[m]-p[ref]).groupby(level=0).agg(['sum','count']).reindex(ids).fillna(0).values
            bs=[df[b,0].sum()/df[b,1].sum() for b in B[:1000]]; dd='%+.1f [%+.1f, %+.1f]'%(df[:,0].sum()/df[:,1].sum(),*np.percentile(bs,[2.5,97.5]))
        un=d[(d.model==m)&(d.drog==0)].d72.mean(); dr=d[(d.model==m)&(d.drog==1)].d72.mean()
        L.append(f'| {NOME.get(m,m)} | {c[0]} | {c[1]} | {c[2]} | {med:.1f} | {x:.2f} [{lo:.2f}, {hi:.2f}] | {dd} | {un:.1f} | {dr:.1f} |')
    # paired differences of interest
    P=[]
    for (m1,m2) in [('Hybrid Transformer','GLORYS12 + windage + r0 decay'),('Hybrid ridge + history','GLORYS12 + windage + r0 decay'),('Hybrid ridge','GLORYS12 + windage + r0 decay'),('Hybrid LightGBM + history','GLORYS12 + windage + r0 decay'),('Hybrid LightGBM','GLORYS12 + windage + r0 decay'),('Hybrid MLP','GLORYS12 + windage + r0 decay'),('Hybrid Transformer','Hybrid ridge + history'),('Hybrid Transformer','Hybrid LightGBM + history'),('Hybrid LightGBM + history','Hybrid LightGBM'),('Hybrid ridge','Hybrid LightGBM'),('Hybrid LightGBM + history','Hybrid ridge + history')]:
        for v in ['d24','d72']:
            q=d.pivot_table(index=['ID','i0'],columns='model',values=v)
            df=(q[m1]-q[m2]).groupby(level=0).agg(['sum','count']).reindex(ids).fillna(0).values
            bs=[df[b,0].sum()/df[b,1].sum() for b in B[:1000]]
            P.append(f'{cv} {v} {m1} − {m2}: %+.2f [%+.2f, %+.2f]'%(df[:,0].sum()/df[:,1].sum(),*np.percentile(bs,[2.5,97.5])))
    fb=(p['Hybrid Transformer']<p[ref]).mean()
    return '\n'.join(L), P, fb
for cv in ['drifter','year']:
    t,P,fb=tab(cv); open(f'{R}tabela_md_v3_{cv}.md','w').write(t); print(t); print('\n'.join(P)); print('frac Transformer better than windage',round(fb,3))
