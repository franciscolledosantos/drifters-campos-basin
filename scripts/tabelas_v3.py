"""Tabelas v3 (GLORYS12 + ERA5): médias por modelo e horizonte, IC 95% por bootstrap de derivadores (2.000 réplicas),
e diferenças pareadas contra o melhor baseline físico e contra o resíduo persistido com decaimento."""
import pandas as pd, numpy as np, os
R=os.path.join(os.path.dirname(__file__),'..','resultados')
rng=np.random.default_rng(0)
def carrega(cv):
    s='' if cv=='drifter' else '_cvano'
    a=pd.read_csv(f'{R}/resultados_deriva_glorys_era5{s}_v3.csv'); b=pd.read_csv(f'{R}/baselines_residuo_era5{s}.csv')
    b=b[~b.model.isin(a.model.unique())]
    d=pd.concat([a,b]); return d
out=[]; dif=[]
for cv in ['drifter','year']:
    d=carrega(cv); ids=d.ID.unique()
    # starts common to all models
    k=d.groupby(['ID','i0']).model.nunique(); full=k[k==d.model.nunique()].index
    d=d.set_index(['ID','i0']).loc[full].reset_index()
    g=d.groupby(['model','ID'])[['d24','d48','d72','ss24','ss72']].agg(['sum','count'])
    B=[rng.choice(ids,len(ids)) for _ in range(2000)]
    for m in d.model.unique():
        gm=d[d.model==m].groupby('ID')[['d24','d48','d72','ss24','ss72']].agg(['sum','count'])
        row=dict(cv=cv,model=m,n=int(gm[('d24','count')].sum()))
        for v in ['d24','d48','d72','ss24','ss72']:
            s=gm[(v,'sum')].reindex(ids).fillna(0).values; c=gm[(v,'count')].reindex(ids).fillna(0).values
            bs=[s[np.searchsorted(ids,b) if False else pd.Index(ids).get_indexer(b)].sum()/c[pd.Index(ids).get_indexer(b)].sum() for b in B]
            row[v]=s.sum()/c.sum(); row[v+'_lo'],row[v+'_hi']=np.percentile(bs,[2.5,97.5])
        out.append(row)
    for ref in ['GLORYS12 + calibrated windage','GLORYS12 + windage + r0 decay']:
        p=d.pivot_table(index=['ID','i0'],columns='model',values='d72')
        for m in p.columns:
            if m==ref: continue
            x=(p[m]-p[ref]).groupby(level=0).agg(['sum','count']).reindex(ids).fillna(0)
            bs=[x['sum'].values[pd.Index(ids).get_indexer(b)].sum()/x['count'].values[pd.Index(ids).get_indexer(b)].sum() for b in B[:1000]]
            dif.append(dict(cv=cv,ref=ref,model=m,diff_d72=x['sum'].sum()/x['count'].sum(),lo=np.percentile(bs,2.5),hi=np.percentile(bs,97.5)))
T=pd.DataFrame(out); T.to_csv(f'{R}/tabela_principal_v3_ic.csv',index=False)
D=pd.DataFrame(dif); D.to_csv(f'{R}/diferencas_pareadas_v3.csv',index=False)
pd.set_option('display.width',200)
print(T.round(3).sort_values(['cv','d72']).to_string()); print(D.round(2).to_string())
