"""Fig. 1 v6 (15/11/2026): igual à v5, com a isóbata de 200 m (Natural Earth 1:10m, ne_10m_bathymetry_K_200)
e um mapa de localização (Natural Earth 1:50m). Shapefiles em ne/ (domínio público, naturalearthdata.com).
Saída: figuras/v6/Fig1_main.png"""
import os, numpy as np, pandas as pd, matplotlib, matplotlib.ticker, xarray as xr, geopandas as gpd
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..') + '/'
F = D + 'figuras/v6/'; os.makedirs(F, exist_ok=True)
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False})
TAG = os.environ.get('TAG', '_glorys_era5_v3')
r = pd.read_csv(D + f'resultados/resultados_deriva{TAG}.csv'); meta = r[r.model == 'Persistence']
X0, X1, Y0, Y1 = -43.5, -37.5, -26, -19


def graus(ax):
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, p: f'{abs(v):g}°W'))
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, p: f'{abs(v):g}°S'))
    ax.set_xlabel('Longitude'); ax.set_ylabel('Latitude')


gl = xr.open_dataset(D + 'glorys/glorys_2005_2021.nc').isel(depth=0)
sp = np.hypot(gl.uo, gl.vo).mean('time').load(); um = gl.uo.mean('time').load(); vm = gl.vo.mean('time').load()
gdp = pd.read_csv(D + 'gdp.csv', skiprows=[1], usecols=['ID', 'time', 'latitude', 'longitude'], parse_dates=['time']).sort_values(['ID', 'time'])
fig, ax = plt.subplots(figsize=(4.6, 4.6))
pc = ax.pcolormesh(sp.longitude, sp.latitude, sp, cmap='Blues', vmin=0, vmax=0.6, shading='auto')
terra = np.isnan(sp.values).astype(float)
ax.pcolormesh(sp.longitude, sp.latitude, np.ma.masked_where(terra < 0.5, terra), cmap=matplotlib.colors.ListedColormap(['#d9d4c7']), shading='auto')
s = 6; ax.quiver(um.longitude[::s], um.latitude[::s], um.values[::s, ::s], vm.values[::s, ::s], scale=6, width=0.003, color='#333')
used = set(meta.ID)
for i, gi in gdp.groupby('ID'):
    if i not in used:
        continue
    lo = gi.longitude.values.astype(float).copy(); la = gi.latitude.values.astype(float).copy()
    gap = np.r_[False, np.diff(gi.time.values).astype('timedelta64[m]').astype(float) > 61]
    lo[gap] = np.nan; la[gap] = np.nan
    ax.plot(lo, la, lw=0.35, color='#c1121f', alpha=0.45)
# isóbata de 200 m: contorno dos polígonos "mais fundo que 200 m"
b200 = gpd.read_file(D + 'ne/ne_10m_bathymetry_K_200.shp').clip((X0 - 1, Y0 - 1, X1 + 1, Y1 + 1))
b200.boundary.plot(ax=ax, color='black', lw=0.7, ls='--', zorder=4)
ax.plot([], [], color='black', lw=0.7, ls='--', label='200-m isobath')
ax.legend(loc='lower right', frameon=True, fontsize=7, framealpha=0.85)
ax.set_xlim(X0, X1); ax.set_ylim(Y0, Y1); ax.set_aspect(1 / np.cos(np.deg2rad(22.5)))
graus(ax)
for nome, x, y in [('Cabo Frio', -42.0, -23.0), ('Cabo de São Tomé', -41.0, -22.0)]:
    ax.plot(x, y, 'k.', ms=3, zorder=5); ax.text(x - 0.1, y + 0.12, nome, fontsize=7, ha='right', zorder=5)
plt.colorbar(pc, ax=ax, shrink=0.7, label='Mean surface speed, GLORYS12 (m s$^{-1}$)')
# mapa de localização
ins = ax.inset_axes([0.01, 0.70, 0.30, 0.29])
land = gpd.read_file(D + 'ne/ne_50m_land.shp').clip((-82, -56, -30, 13))
cty = gpd.read_file(D + 'ne/ne_50m_admin_0_countries.shp').clip((-82, -56, -30, 13))
land.plot(ax=ins, color='#d9d4c7', lw=0)
cty[cty.ADMIN == 'Brazil'].plot(ax=ins, color='#bfb7a3', lw=0)
cty.boundary.plot(ax=ins, color='white', lw=0.3)
ins.add_patch(Rectangle((X0, Y0), X1 - X0, Y1 - Y0, fill=False, ec='#c1121f', lw=1.0))
ins.set_xlim(-82, -30); ins.set_ylim(-56, 13); ins.set_aspect(1); ins.set_xticks([]); ins.set_yticks([]); ins.set_xlabel(''); ins.set_ylabel('')
ins.set_facecolor('#eef4fa')
for sname in ins.spines: ins.spines[sname].set_visible(True); ins.spines[sname].set_linewidth(0.6)
fig.tight_layout(); fig.savefig(F + 'Fig1_main.png', dpi=300); plt.close()
print('ok', F + 'Fig1_main.png')
