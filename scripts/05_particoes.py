"""Etapa 2: regiões de cada estação e separação entre desenvolvimento e teste (seções 6 e 8.1 do plano).

Lê dados/treino/base.parquet, dados/estacoes.csv, dados/koppen_1991-2020.nc e as normais em dados/clim/.
Grava dados/regioes.nc (grade) e dados/estacoes_regioes.csv. Não usa a ETo em nenhuma escolha.
"""
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import xarray as xr
from scipy.spatial import cKDTree
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

RAIZ = Path(__file__).resolve().parents[1] / "dados"
BIOMAS = "https://github.com/ipeaGIT/geobr/releases/download/v1.7.0/biomes_2019_simplified.gpkg"
NORMAIS, KS, BLOCO, SEMENTE, ULTIMO_ANO = ["Tmed", "pr", "Rs", "RH", "u2"], (4, 6, 8, 10), 3, 2026, 2015


def grade():
    """Normais (média anual e amplitude mensal), Köppen e grupos do k-means na grade de 0,1°."""
    mens = {v: xr.open_dataset(RAIZ / "clim" / f"{v}_normal_1991-2020.nc")["media_mensal"].load() for v in NORMAIS}
    g = xr.Dataset()
    for v, a in mens.items():
        g[f"{v}_media"] = a.mean("mes", skipna=False).astype("float32")
        g[f"{v}_ampl"] = (a.max("mes", skipna=False) - a.min("mes", skipna=False)).astype("float32")
    k = xr.open_dataset(RAIZ / "koppen_1991-2020.nc")["koppen"]
    X = g.to_array().values.reshape(2 * len(NORMAIS), -1).T
    ok = np.isfinite(X).all(1) & (k.values.ravel() > 0)
    Z = StandardScaler().fit_transform(X[ok])
    for n in KS:
        c = np.zeros(len(X), "uint8")
        c[ok] = KMeans(n, n_init=10, random_state=SEMENTE).fit_predict(Z) + 1
        g[f"kmeans{n}"] = (k.dims, c.reshape(k.shape))
    g["koppen"] = k
    g["valido"] = (k.dims, ok.reshape(k.shape).astype("uint8"))
    for i in range(12):
        g[f"u2_m{i + 1:02d}"] = mens["u2"].isel(mes=i, drop=True).astype("float32")
    return g


def sortear(contagem, fracoes, rng, n=20000):
    """Atribui blocos a partes com as `fracoes` pedidas, no sorteio que melhor equilibra as colunas."""
    C = contagem / contagem.sum(0)
    peso = np.sqrt(contagem.sum(0) / contagem.sum())
    melhor, nota = None, np.inf
    for _ in range(n):
        p = rng.choice(len(fracoes), len(C), p=fracoes)
        desvio = np.stack([C[p == i].sum(0) for i in range(len(fracoes))]) - np.array(fracoes)[:, None]
        s = (np.abs(desvio) * peso).sum()
        if s < nota:
            melhor, nota = p, s
    return melhor


def main():
    g = grade()
    g.to_netcdf(RAIZ / "regioes.nc", encoding={v: dict(zlib=True, complevel=5) for v in g.data_vars}, engine="h5netcdf")
    e = pd.read_csv(RAIZ / "estacoes.csv", dtype={"cod_estacao": str}).query("n_dias > 0").reset_index(drop=True)

    # célula válida mais próxima (litoral)
    i, j = np.where(g.valido.values)
    dist, viz = cKDTree(np.c_[g.lat.values[i], g.lon.values[j]]).query(e[["lat", "lon"]].to_numpy())
    longe = dist > 0.3  # ilhas oceânicas: sem célula do Xavier que as represente
    print("excluídas por estarem fora da grade:", e.cod_estacao[longe].to_list(), dist[longe].round(2))
    e, viz = e[~longe].reset_index(drop=True), viz[~longe]
    for v in g.data_vars:
        if v != "valido":
            e[v] = g[v].values[i[viz], j[viz]]
    legenda = dict(p.split("=") for p in g.koppen.attrs["legenda"].split("; "))
    e["koppen"] = e.koppen.astype(int).astype(str).map(legenda)
    b = gpd.read_file(BIOMAS)
    b = b[b.code_biome.notna()].to_crs(5880)
    p = gpd.GeoDataFrame(e[["cod_estacao"]], geometry=gpd.points_from_xy(e.lon, e.lat), crs=4674).to_crs(5880)
    p = gpd.sjoin_nearest(p, b[["name_biome", "geometry"]]).drop_duplicates("cod_estacao")
    e["bioma"] = e.cod_estacao.map(p.set_index("cod_estacao").name_biome)

    # partições por bloco de 3°, equilibradas por clima e período
    e["bloco"] = (np.floor(e.lat / BLOCO) * 1000 + np.floor(e.lon / BLOCO)).astype(int)
    d = pd.read_parquet(RAIZ / "treino" / "base.parquet", columns=["cod_estacao", "data"])
    d = pd.DataFrame({"cod_estacao": d.cod_estacao.astype(str), "fim": d.data.dt.year > ULTIMO_ANO})
    n = d.groupby(["cod_estacao", "fim"]).size().unstack(fill_value=0)
    e["n_ate2015"], e["n_apos2015"] = (e.cod_estacao.map(n[c]).to_numpy() for c in (False, True))
    lon = e[["bloco", "koppen", "n_ate2015", "n_apos2015"]].melt(["bloco", "koppen"])
    C = lon.pivot_table(index="bloco", columns=["koppen", "variable"], values="value", aggfunc="sum", fill_value=0)
    C = C.loc[:, C.sum() > 0]
    rng = np.random.default_rng(SEMENTE)
    teste = pd.Series(sortear(C.to_numpy(float), [0.8, 0.2], rng), C.index)
    e["teste"] = e.bloco.map(teste)
    D = C[teste == 0]
    D = D.loc[:, (D.sum() > 0) & np.array([c[1] == "n_ate2015" for c in D.columns])]
    for nome, k in (("dobra5", 5), ("dobra3", 3)):
        s = pd.Series(sortear(D.to_numpy(float), [1 / k] * k, rng), D.index)
        e[nome] = e.bloco.map(s).fillna(-1).astype(int)
    e.to_csv(RAIZ / "estacoes_regioes.csv", index=False, float_format="%.5g")

    assert e.groupby("bloco")[["teste", "dobra5", "dobra3"]].nunique().max().max() == 1
    print("blocos:", len(C), "| no teste:", int(teste.sum()))
    r = e.groupby("teste").agg(estacoes=("cod_estacao", "size"), ate2015=("n_ate2015", "sum"), apos2015=("n_apos2015", "sum"))
    print(r.to_string())
    print(e.pivot_table(index="koppen", columns="teste", values="n_ate2015", aggfunc=["count", "sum"], fill_value=0).to_string())
    print(e[e.teste == 0].groupby("dobra5").n_ate2015.sum().to_dict(), e[e.teste == 0].groupby("dobra3").n_ate2015.sum().to_dict())
    t, dv = e[e.teste == 1], e[e.teste == 0]
    print("distância teste -> estação de desenvolvimento mais próxima (graus), quartis:",
          np.quantile(cKDTree(dv[["lat", "lon"]]).query(t[["lat", "lon"]])[0], [.25, .5, .75]).round(2))
    print(e.bioma.value_counts().to_dict(), {f"k{k}": e[f"kmeans{k}"].value_counts().sort_index().to_list() for k in KS})


if __name__ == "__main__":
    main()
