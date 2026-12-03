"""Sensibilidade aos hiperparâmetros dos modelos de resíduo (07/11/2026, regra do Prof.: mostrar a análise de hiperparâmetros).
Mesmas 3.834 previsões, mesmas 10 dobras por derivador e mesmas forçantes de deriva.py (GLORYS12 + ERA5). Em cada dobra,
treina variantes "um fator por vez" em torno da configuração do artigo e integra as previsões de teste:
  - Transformer: dimensão (16/32/64), camadas (1/2/4), épocas (4/8/16), taxa de aprendizado (1e-3/2e-3/5e-3),
    comprimento do histórico lido (6/12/24 h);
  - LightGBM + histórico: folhas (15/63/255), taxa de aprendizado (0,02/0,05/0,1; árvores ajustadas para ~30 passos efetivos),
    mínimo por folha (10/50/200), número de árvores (300/600/1200);
  - ridge + histórico: penalidade 0,01–10⁴ e escolha aninhada (GroupKFold(5) por derivador dentro do treino);
  - resíduo persistido com decaimento: T fixo 6, 12, 24, 48 h e ∞, contra o T ajustado no treino.
Saída: resultados/S_sensibilidade_hiperparametros<sufixo>.csv (uma linha por previsão × variante) e o resumo
resultados/tabela_sensibilidade_hiperparametros<sufixo>.csv (médias e IC por bootstrap de derivadores).
Uso: VENTO=era5 GRUPO=trans|lgbh|ridge|decay python3 sensibilidade_hiperparametros.py  (retoma por dobra)."""
import os, sys, time, numpy as np, pandas as pd, torch, lightgbm as lgb
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold

os.environ.setdefault('FORC', 'glorys'); os.environ.setdefault('VENTO', 'era5'); os.environ['CV'] = 'drifter'
GRUPO = os.environ.get('GRUPO', 'all')
# reaproveita dados, forçantes, pares, integração e modelos de deriva.py (tudo antes do laço de validação)
_src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'deriva.py'), encoding='utf-8').read()
exec(_src.split('# ---------------- validação agrupada por derivador')[0])
torch.set_num_threads(2)
OUT = D + 'resultados/'
VTAG = '_' + os.environ['VENTO']
CSV = OUT + f'S_sensibilidade_hiperparametros{VTAG}_{GRUPO}.csv'


class TransVar(torch.nn.Module):
    def __init__(self, nf, d=32, camadas=2, L=24):
        super().__init__()
        self.L = L
        self.emb_seq = torch.nn.Linear(6, d); self.emb_q = torch.nn.Linear(nf, d)
        self.pos = torch.nn.Parameter(torch.zeros(1, L + 1, d))
        lay = torch.nn.TransformerEncoderLayer(d, 4, 2 * d, dropout=0.1, batch_first=True)
        self.enc = torch.nn.TransformerEncoder(lay, camadas)
        self.out = torch.nn.Linear(d, 2)

    def forward(self, seq, q):
        seq = seq[:, -self.L:]
        x = torch.cat([self.emb_seq(seq), self.emb_q(q)[:, None]], 1) + self.pos
        return self.out(self.enc(x)[:, -1])


ESC = np.array([0.3, 0.3, 0.5, 0.5, 8, 8], np.float32)


def treinar_trans(Xtr, Ytr, Str, d=32, camadas=2, L=24, epocas=8, lr=2e-3, seed=0):
    torch.manual_seed(seed)
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-9
    net = TransVar(Xtr.shape[1], d, camadas, L); opt = torch.optim.AdamW(net.parameters(), lr, weight_decay=1e-4)
    Xt = torch.tensor((Xtr - mu) / sd, dtype=torch.float32); Yt = torch.tensor(Ytr, dtype=torch.float32)
    St = torch.tensor(Str / ESC)
    n = len(Xt); bs = 512
    for ep in range(epocas):
        perm = torch.randperm(n)
        for b in range(0, n, bs):
            j = perm[b:b + bs]
            loss = torch.nn.functional.huber_loss(net(St[j], Xt[j]), Yt[j], delta=0.2)
            opt.zero_grad(); loss.backward(); opt.step()
    net.eval()
    def f(X, S):
        with torch.no_grad():
            return net(torch.tensor(S / ESC), torch.tensor((X - mu) / sd, dtype=torch.float32)).numpy()
    return f


def lgb_hist(Xh, Y, **kw):
    q = dict(n_estimators=600, learning_rate=0.05, num_leaves=63, min_child_samples=50, subsample=0.8, subsample_freq=1,
             colsample_bytree=0.8, verbose=-1, n_jobs=2); q.update(kw)
    m = [lgb.LGBMRegressor(**q).fit(Xh, Y[:, j]) for j in range(2)]
    return lambda X, S: (lambda Z: np.c_[m[0].predict(Z), m[1].predict(Z)])(np.c_[X, resumo_hist(S)])


def ridge_hist(Xh, Y, alpha):
    mu, sd = Xh.mean(0), Xh.std(0) + 1e-9
    m = [Ridge(alpha=alpha).fit((Xh - mu) / sd, Y[:, j]) for j in range(2)]
    return lambda X, S: (lambda Z: np.c_[m[0].predict(Z), m[1].predict(Z)])((np.c_[X, resumo_hist(S)] - mu) / sd)


def decay_model(alfa, T):
    """windage + r0 (sem windage) persistido com decaimento exp(-tau/T); X: colunas 3,4 vento, 13 drogue, 14,15 r0, 16 tau."""
    def f(X, S):
        a = np.where(X[:, 13] == 1, alfa[1], alfa[0])
        r0w = X[:, 14:16] - a[:, None] * S[:, -1, 4:6]
        fT = np.exp(-X[:, 16] / T) if np.isfinite(T) else np.ones(len(X))
        return a[:, None] * X[:, 3:5] + fT[:, None] * r0w
    return f


def T_ajustado(Xtr, Ytr, i0tr, alfa):
    a_tr = np.where(Xtr[:, 13] == 1, alfa[1], alfa[0])[:, None]
    Y_w = Ytr - a_tr * Xtr[:, 3:5]; r0_w = Xtr[:, 14:16] - a_tr * g.loc[i0tr, ['uw', 'vw']].values
    tau = Xtr[:, 16]; grade = np.r_[np.arange(3, 97, 3), np.inf]
    sse = [((Y_w - np.exp(-tau / T)[:, None] * r0_w) ** 2).sum() for T in grade]
    return float(grade[int(np.argmin(sse))])


ids_start = g.loc[starts, 'ID'].values
gkf = GroupKFold(10)
res = []; feitos = set()
if os.path.exists(CSV):
    res = pd.read_csv(CSV).to_dict('records'); feitos = {r['fold'] for r in res}
for f, (tr_s, te_s) in enumerate(gkf.split(starts, groups=ids_start)):
    if f in feitos:
        continue
    t0 = time.time()
    ids_te = np.unique(ids_start[te_s]); ids_tr = np.setdiff1d(g.ID.unique(), ids_te)
    gtr = g[g.ID.isin(ids_tr)]
    alfa = {}
    for dg in (0, 1):
        s = gtr[gtr.drog == dg]
        W = np.r_[s.uw.values, s.vw.values]; Rr = np.r_[s.rU.values, s.rV.values]; okw = np.isfinite(W) & np.isfinite(Rr)
        alfa[dg] = float(W[okw] @ Rr[okw] / (W[okw] @ W[okw]))
    P = pares(ids_tr); Xtr, Ytr, i0tr = montar(P)
    ok = np.isfinite(Xtr).all(1) & np.isfinite(Ytr).all(1); Xtr, Ytr, i0tr = Xtr[ok], Ytr[ok], i0tr[ok]
    sub = rng.choice(len(Xtr), size=min(len(Xtr), 250000), replace=False)   # mesma sequência de deriva.py
    sub2 = sub[:120000]
    Str = historico(i0tr[sub2]); Xh = np.c_[Xtr[sub2], resumo_hist(Str)]; okh = np.isfinite(Xh).all(1)
    i0s = starts[te_s]; obs = obs_traj(i0s)
    V_ = {}
    if GRUPO in ('trans', 'all'):
        base = dict(d=32, camadas=2, L=24, epocas=8, lr=2e-3)
        var = [('baseline (d=32, 2 layers, 8 epochs, lr 2e-3, 24 h)', {})]
        var += [(f'model dimension = {v}', dict(d=v)) for v in (16, 64)]
        var += [(f'encoder layers = {v}', dict(camadas=v)) for v in (1, 4)]
        var += [(f'epochs = {v}', dict(epocas=v)) for v in (4, 16)]
        var += [(f'learning rate = {v:g}', dict(lr=v)) for v in (1e-3, 5e-3)]
        var += [(f'history length = {v} h', dict(L=v)) for v in (6, 12)]
        if os.environ.get('TRANS_RAPIDO'):   # 07/11: 7 variantes mais informativas, para caber no tempo de máquina
            manter = ('baseline', 'model dimension', 'encoder layers', 'learning rate = 0.001', 'history length = 6 h')
            var = [(n, k) for n, k in var if n.startswith(manter)]
        for nome, kw in var:
            q = {**base, **kw}
            V_['Transformer | ' + nome] = treinar_trans(Xtr[sub2], Ytr[sub2], Str, **q)
    if GRUPO in ('lgbh', 'all'):
        Xo, Yo = Xh[okh], Ytr[sub2][okh]
        var = [('baseline (63 leaves, lr 0.05, 600 trees, min_child 50)', {})]
        var += [(f'num_leaves = {v}', dict(num_leaves=v)) for v in (15, 255)]
        var += [(f'learning_rate = {v:g} ({int(30 / v)} trees)', dict(learning_rate=v, n_estimators=int(30 / v))) for v in (0.02, 0.1)]
        var += [(f'min_child_samples = {v}', dict(min_child_samples=v)) for v in (10, 200)]
        var += [(f'n_estimators = {v}', dict(n_estimators=v)) for v in (300, 1200)]
        var += [('no subsampling', dict(subsample=1.0, colsample_bytree=1.0))]
        for nome, kw in var:
            V_['LightGBM + history | ' + nome] = lgb_hist(Xo, Yo, **kw)
    if GRUPO in ('ridge', 'all'):
        Xo, Yo = Xh[okh], Ytr[sub2][okh]
        for a in (0.01, 1.0, 100.0, 1e4):
            V_['Ridge + history | ' + ('baseline (alpha = 1)' if a == 1 else f'alpha = {a:g}')] = ridge_hist(Xo, Yo, a)
        # escolha aninhada da penalidade: 5 blocos por derivador dentro do treino
        grid = np.logspace(-2, 4, 13); grp = g.loc[i0tr[sub2][okh], 'ID'].values; sse = np.zeros(len(grid))
        for itr, iva in GroupKFold(5).split(Xo, Yo, grp):
            mu, sd = Xo[itr].mean(0), Xo[itr].std(0) + 1e-9
            for k, a in enumerate(grid):
                for j in range(2):
                    m = Ridge(alpha=a).fit((Xo[itr] - mu) / sd, Yo[itr, j]); sse[k] += ((m.predict((Xo[iva] - mu) / sd) - Yo[iva, j]) ** 2).sum()
        abest = float(grid[int(np.argmin(sse))])
        V_[f'Ridge + history | nested CV (chosen alpha = {abest:g})'] = ridge_hist(Xo, Yo, abest)
    if GRUPO in ('decay', 'all'):
        Tb = T_ajustado(Xtr[sub], Ytr[sub], i0tr[sub], alfa)
        V_[f'Persisted residual | fitted T (= {Tb:g} h)'] = decay_model(alfa, Tb)
        for T in (6, 12, 24, 48, np.inf):
            V_['Persisted residual | ' + ('no decay (T = inf)' if not np.isfinite(T) else f'T = {T:g} h')] = decay_model(alfa, T)
    for nome, mod in V_.items():
        pv = integrar(i0s, 'trans', mod)
        d = dist(pv, obs)
        for j, i0 in enumerate(i0s):
            res.append(dict(fold=f, ID=g.loc[i0, 'ID'], i0=i0, drog=g.loc[i0, 'drog'], variant=nome,
                            d24=d[j, 24], d48=d[j, 48], d72=d[j, 72], ss72=skill_lw(pv[j:j + 1], obs[j:j + 1])[0]))
    pd.DataFrame(res).to_csv(CSV, index=False)
    print(f'fold {f}: {len(i0s)} inícios, {len(V_)} variantes, {time.time() - t0:.0f}s', flush=True)

r = pd.DataFrame(res)
print(r.groupby('variant')[['d24', 'd48', 'd72', 'ss72']].mean().round(2).to_string())
print('FIM')
