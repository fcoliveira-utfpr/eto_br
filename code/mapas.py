"""Mapas do projeto (EPSG:5880). Uso: python code/mapas.py [nome ...] (sem nomes, gera todos)."""
import sys

import cartografia as ct
import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr
from estilo_mapas import AZUL, CENARIOS, DADOS, DIV, LARANJA, SEQ, SEQ2, TINTA, TINTA2, num, salvar
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from shapely.geometry import box

CRS = 5880
EXT = (2.60e6, 6.05e6, 7.35e6, 10.68e6)
VIZINHOS = {"Bolivia": (-64.6, -17.2), "Peru": (-74.3, -11.5), "Colombia": (-72.3, 2.6), "Venezuela": (-66.3, 4.9),
            "Paraguay": (-59.6, -23.2), "Argentina": (-63.5, -28.5), "Atlantic Ocean": (-38, -27)}
KOPPEN = {1: ("Af", "#0000fe"), 2: ("Am", "#0077ff"), 4: ("Aw", "#46a9fa"), 3: ("As", "#79baec"), 7: ("BWh", "#fe0000"),
          5: ("BSh", "#f5a301"), 9: ("Cfa", "#c6ff4e"), 10: ("Cfb", "#66ff33"), 15: ("Cwa", "#96ff96"), 16: ("Cwb", "#63c764")}


def base(ax, rotulos=True, detalhe=True, estados=True):
    ct.fundo(ax, CRS, EXT, VIZINHOS if rotulos else None)
    ct.limites(ax, CRS, estados)
    ct.graticulado(ax, CRS, EXT, 10, 6.5 if detalhe else 5.5)
    ax.set_title(ax.get_title())


def acabar(ax, escala=True):
    ax.set(xlabel="", ylabel="")
    ax.figure.canvas.draw()
    ct.norte(ax)
    if escala:
        ct.escala(ax, 1000, .05, .05)


def grade(ax, a, **k):
    """Desenha uma grade regular lat/lon no CRS do mapa, sem reamostrar."""
    def bordas(v):
        p = np.diff(v).mean()
        return np.append(v - p / 2, v[-1] + p / 2)
    lo, la = np.meshgrid(bordas(a.lon.values), bordas(a.lat.values))
    p = gpd.points_from_xy(lo.ravel(), la.ravel(), crs=4326).to_crs(CRS)
    return ax.pcolormesh(p.x.reshape(lo.shape), p.y.reshape(lo.shape), a.values, zorder=2, rasterized=True, **k)


def estacoes():
    e = pd.read_csv(DADOS / "estacoes_regioes.csv", dtype={"cod_estacao": str})
    return gpd.GeoDataFrame(e, geometry=gpd.points_from_xy(e.lon, e.lat, crs=4326)).to_crs(CRS)


def barra(fig, im, ax, rotulo, **k):
    cb = fig.colorbar(im, ax=ax, **{**dict(shrink=.7, pad=.02, aspect=22), **k})
    cb.set_label(rotulo, fontsize=7)
    cb.ax.tick_params(labelsize=6.5, length=2)
    cb.outline.set_visible(False)
    cb.ax.yaxis.set_major_formatter(lambda v, _: f"{v:g}".replace("-", "−"))
    return cb


def particoes():
    e = estacoes()
    fig, ax = plt.subplots(figsize=(5.6, 5.4))
    base(ax)
    t = e[e.teste == 1]
    q = np.unique(np.floor(t[["lon", "lat"]].to_numpy() / 3) * 3, axis=0)
    assert len(q) == t.bloco.nunique()
    b = gpd.GeoSeries([box(x, y, x + 3, y + 3).segmentize(.25) for x, y in q], crs=4326).to_crs(CRS)
    b.plot(ax=ax, fc=LARANJA, ec=LARANJA, alpha=.16, lw=0, zorder=2)
    b.boundary.plot(ax=ax, color=LARANJA, lw=.7, zorder=3)
    for v, cor in ((0, AZUL), (1, LARANJA)):
        s = e[e.teste == v]
        ax.scatter(s.geometry.x, s.geometry.y, s=11, color=cor, ec="white", lw=.35, zorder=6 + v)
    h = [Line2D([], [], marker="o", ls="", mfc=c, mec="white", ms=6) for c in (AZUL, LARANJA)]
    h.append(Patch(fc="#fde3d6", ec=LARANJA, lw=.7))
    ax.legend(h, [f"Development ({(e.teste == 0).sum()} stations)", f"Test ({len(t)} stations)", f"Test blocks, 3° × 3° ({len(q)})"],
              loc="upper center", bbox_to_anchor=(.5, -.04), ncol=3, fontsize=7)
    acabar(ax)
    salvar(fig, "map_01_stations_partitions")


def koppen():
    k = xr.open_dataset(DADOS / "koppen_1991-2020.nc").koppen.load()
    ids = list(KOPPEN)
    a = xr.full_like(k, np.nan, dtype=float)
    for i, c in enumerate(ids):
        a = a.where(k != c, i)
    pct = [100 * float(((a == i) * np.cos(np.deg2rad(a.lat))).sum() / (a.notnull() * np.cos(np.deg2rad(a.lat))).sum()) for i in range(len(ids))]
    fig, ax = plt.subplots(figsize=(5.6, 5.4))
    base(ax)
    grade(ax, a, cmap=ListedColormap([KOPPEN[c][1] for c in ids]), vmin=-.5, vmax=len(ids) - .5)
    ax.legend([Patch(fc=KOPPEN[c][1], ec=TINTA2, lw=.3) for c in ids],
              [f"{KOPPEN[c][0]}  ({num(p, 1) if p >= .1 else '< 0.1'}%)" for c, p in zip(ids, pct)], title="Köppen climate (% of area)", title_fontsize=7.5,
              loc="upper center", bbox_to_anchor=(.5, -.03), fontsize=7, ncol=5, columnspacing=1.2, handlelength=1.4)
    acabar(ax)
    salvar(fig, "map_02_koppen")


def regioes():
    g = xr.open_dataset(DADOS / "regioes.nc").kmeans10.load()
    bio = gpd.read_parquet(DADOS / "naturalearth" / "biomas.parquet").to_crs(CRS)
    cb = {"Amazônia": "#7fb685", "Cerrado": "#e8c468", "Caatinga": "#e39b6b", "Mata Atlântica": "#4f8f6b", "Pampa": "#b7c98b", "Pantanal": "#7da7c7"}
    fig, axs = plt.subplots(1, 2, figsize=(9, 4.5))
    base(axs[0], estados=False)
    for n, c in cb.items():
        bio[bio.name_biome == n].plot(ax=axs[0], color=c, ec="white", lw=.4, zorder=2)
    axs[0].legend([Patch(fc=c) for c in cb.values()], [{"Amazônia": "Amazon", "Mata Atlântica": "Atlantic Forest"}.get(n, n) for n in cb], loc="upper center", bbox_to_anchor=(.5, -.04),
                  ncol=3, fontsize=7, handlelength=1.4)
    axs[0].set_title("a)  Biomes")
    base(axs[1], estados=False)
    cores = ["#8dc3a7", "#e8c468", "#7da7c7", "#d98f70", "#b7a2cf", "#4f8f6b", "#c9b79c", "#5a7fa8", "#c5d47f", "#d9a0b4"]
    grade(axs[1], g.where(g > 0), cmap=ListedColormap(cores), vmin=.5, vmax=10.5)
    axs[1].legend([Patch(fc=c) for c in cores], [f"Cluster {i}" for i in range(1, 11)], loc="upper center",
                  bbox_to_anchor=(.5, -.04), ncol=5, fontsize=7, handlelength=1.4, columnspacing=1)
    axs[1].set_title("b)  k-means of climate normals (k = 10)")
    for ax in axs:
        acabar(ax)
    fig.subplots_adjust(wspace=.08)
    salvar(fig, "map_03_biomes_kmeans")


def normais():
    g = xr.open_dataset(DADOS / "regioes.nc").load()
    ok = g.valido > 0
    e = estacoes().merge(pd.read_csv(DADOS / "eto_media_estacao.csv", dtype={"cod_estacao": str}), on="cod_estacao").query("size >= 365")
    it = [("Tmed_media", 1, "Mean temperature (°C)", SEQ2, 14, 28), ("pr_media", 12, "Annual rainfall (mm)", SEQ, 400, 3000),
          ("Rs_media", 1, "Solar radiation (MJ m⁻² day⁻¹)", SEQ2, 14, 22), ("RH_media", 1, "Relative humidity (%)", SEQ, 55, 90),
          ("u2_media", 1, "Wind speed at 2 m (m s⁻¹)", SEQ, .5, 3.5)]
    fig, axs = plt.subplots(2, 3, figsize=(9.6, 6.1))
    for i, (ax, (v, f, t, cm, a, b)) in enumerate(zip(axs.flat, it)):
        base(ax, False, False)
        im = grade(ax, (g[v] * f).where(ok), cmap=cm, vmin=a, vmax=b)
        barra(fig, im, ax, "", extend="both")
        ax.set_title(f"{'abcde'[i]})  {t}", fontsize=8)
    ax = axs.flat[5]
    base(ax, False, False)
    im = ax.scatter(e.geometry.x, e.geometry.y, c=e["mean"], s=8, cmap=SEQ2, vmin=2, vmax=6, ec="white", lw=.2, zorder=6)
    barra(fig, im, ax, "", extend="both")
    ax.set_title("f)  Mean ETo at stations (mm day⁻¹)", fontsize=8)
    for ax in axs.flat:
        acabar(ax, ax is axs.flat[0])
    fig.subplots_adjust(wspace=.12, hspace=.16)
    salvar(fig, "map_04_normals_eto")


def paineis(nome, valor, cm, norm, rotulo, extend, un=""):
    t = pd.read_csv(DADOS / "erros_estacao.csv", dtype={"cod_estacao": str}).query("n >= 100")
    e = estacoes()[["cod_estacao", "geometry"]]
    fig, axs = plt.subplots(2, 3, figsize=(9.2, 6.3))
    cen = [c for c in CENARIOS if c != "T+RH+u2+Rs"]
    for i, (ax, c) in enumerate(zip(axs.flat, cen)):
        base(ax, False, False)
        q = e.merge(t[t.conjunto == c], on="cod_estacao")
        v = valor(q)
        o = np.argsort(np.abs(v.to_numpy()))
        im = ax.scatter(q.geometry.x.iloc[o], q.geometry.y.iloc[o], c=v.iloc[o], s=9, cmap=cm, norm=norm, ec="#7d8794", lw=.2, zorder=6)
        ax.text(.03, .16, f"median: {num(v.median(), 0 if un else 2)}{un}", transform=ax.transAxes, fontsize=7, zorder=20)
        ax.set_title(f"{'abcde'[i]})  {CENARIOS[c]}", fontsize=8)
    for ax in axs.flat[:5]:
        acabar(ax, True)
    axs.flat[5].axis("off")
    cax = axs.flat[5].inset_axes([.08, .5, .84, .06])
    cb = fig.colorbar(im, cax=cax, orientation="horizontal", extend=extend)
    cb.set_label(rotulo, fontsize=7.5)
    cb.ax.xaxis.set_major_formatter(lambda v, _: f"{v:g}".replace("-", "−"))
    cb.outline.set_visible(False)
    axs.flat[5].text(.5, .18, f"{q.cod_estacao.nunique()} development stations,\nevaluated out of training", transform=axs.flat[5].transAxes,
                     ha="center", fontsize=7.5, color=TINTA2)
    fig.subplots_adjust(wspace=.08, hspace=.16)
    salvar(fig, nome)


def erro():
    paineis("map_05_station_rmse", lambda q: q.RMSE, SEQ, BoundaryNorm(np.arange(.1, 1.01, .1), 256), "XGBoost RMSE (mm day⁻¹)", "both")


def ganho():
    paineis("map_06_gain_over_pm", lambda q: 100 * (1 - q.RMSE / q.RMSE_PM), DIV, BoundaryNorm([-50, -30, -20, -10, 0, 10, 20, 30, 50], 256),
            "RMSE reduction relative to PM with\nestimates (%); red: XGBoost is worse", "both", "%")


TODAS = dict(particoes=particoes, koppen=koppen, regioes=regioes, normais=normais, erro=erro, ganho=ganho)
if __name__ == "__main__":
    for k in sys.argv[1:] or TODAS:
        TODAS[k]()
