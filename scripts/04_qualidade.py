"""Etapa 1: controle de qualidade (seção 4.2 do plano) e cálculo da ETo-PM (seção 4.3).

Lê dados/bruto/ e grava dados/treino/base.parquet, dados/estacoes.csv e dados/qualidade.csv.
"""
from pathlib import Path

import ee
import numpy as np
import pandas as pd

from comum import eto_pm, radiacao

RAIZ = Path(__file__).resolve().parents[1] / "dados"
VARS = ["Tmax", "Tmin", "Rs", "RH", "u2"]
DIAS_TRAVADO, MIN_DIAS, MAX_DZ = 7, 365, 100


def travado(est, dia, v):
    """True nas sequências de DIAS_TRAVADO ou mais dias seguidos com o mesmo valor (NaN interrompe)."""
    quebra = np.ones(len(v), bool)
    quebra[1:] = (est[1:] != est[:-1]) | (np.diff(dia) != 1) | (v[1:] != v[:-1])
    grupo = np.cumsum(quebra) - 1
    return (np.bincount(grupo)[grupo] >= DIAS_TRAVADO) & np.isfinite(v)


def altitude_gee(e):
    ee.Initialize(project="mapbiomas-brazil")
    dem = ee.ImageCollection("COPERNICUS/DEM/GLO30").select("DEM").mosaic()
    partes = []
    for i in range(0, len(e), 300):
        fc = ee.FeatureCollection([ee.Feature(ee.Geometry.Point([float(r.lon), float(r.lat)]), {"cod_estacao": r.cod_estacao})
                                   for r in e.iloc[i:i + 300].itertuples()])
        partes.append(ee.data.computeFeatures({"expression": dem.reduceRegions(fc, ee.Reducer.first(), scale=30),
                                               "fileFormat": "PANDAS_DATAFRAME"}))
    return e.merge(pd.concat(partes)[["cod_estacao", "first"]].rename(columns={"first": "alt_glo30"}), how="left")


def main():
    (RAIZ / "treino").mkdir(exist_ok=True)
    e = pd.concat([pd.read_parquet(f) for f in sorted((RAIZ / "bruto").glob("estacoes_*.parquet"))])
    e = altitude_gee(e.drop_duplicates("cod_estacao").sort_values("cod_estacao").reset_index(drop=True))
    codigos = pd.Index(e.cod_estacao)
    d = pd.concat([pd.read_parquet(f).assign(cod_estacao=lambda x: codigos.get_indexer(x.cod_estacao).astype("int16"))
                   for f in sorted((RAIZ / "bruto").glob("obs_*.parquet"))], ignore_index=True)
    d = d.sort_values(["cod_estacao", "data"], ignore_index=True)
    est, dia = d.cod_estacao.to_numpy(), d.data.to_numpy().astype("datetime64[D]").astype(int)
    ruim = {f"sensor travado {v}": travado(est, dia, d[v].to_numpy()) for v in ("Rs", "RH", "u2")}
    completo = d[VARS].notna().all(axis=1).to_numpy()
    d, ruim = d[completo].reset_index(drop=True), {k: m[completo] for k, m in ruim.items()}

    x = {v: d[v].to_numpy("float64") for v in VARS}
    lat, alt, dz = (e[c].to_numpy("float64")[d.cod_estacao] for c in ("lat", "alt", "alt_glo30"))
    Ra, Rso = radiacao(lat, alt, d.data.dt.dayofyear.to_numpy())
    ruim = {
        "Tmin >= Tmax": x["Tmin"] >= x["Tmax"],
        "Tmin < -15 ou Tmax > 47": (x["Tmin"] < -15) | (x["Tmax"] > 47),
        "RH fora de 5-100": (x["RH"] < 5) | (x["RH"] > 100),
        "Rs < 0,03 Ra": x["Rs"] < 0.03 * Ra,
        "Rs > 1,05 Rso": x["Rs"] > 1.05 * Rso,
        "u2 fora de 0-15": (x["u2"] < 0) | (x["u2"] > 15),
        **ruim,
        f"altitude difere mais de {MAX_DZ} m do GLO-30": np.abs(alt - dz) > MAX_DZ,
    }
    todos = np.logical_or.reduce(list(ruim.values()))
    linhas = [("estações-dia completas", len(d))] + [(k, int(m.sum())) for k, m in ruim.items()]
    d["Ra"], d["Rso"] = Ra.astype("float32"), Rso.astype("float32")
    d["ETo"] = eto_pm(*(x[v] for v in VARS), alt, Rso).astype("float32")
    neg = d.ETo.to_numpy() < 0
    linhas.append(("ETo negativa", int((neg & ~todos).sum())))
    d = d[~todos & ~neg]
    n = d.groupby("cod_estacao").size()
    curtas = n.index[n < MIN_DIAS]
    linhas.append((f"estação com menos de {MIN_DIAS} dias", int(n[curtas].sum())))
    d = d[~d.cod_estacao.isin(curtas)].reset_index(drop=True)
    linhas += [("estações-dia mantidas", len(d)), ("estações mantidas", d.cod_estacao.nunique())]
    e["n_dias"] = d.groupby("cod_estacao").size().reindex(range(len(e)), fill_value=0).to_numpy()
    d["cod_estacao"] = pd.Categorical.from_codes(d.cod_estacao, codigos)
    d.to_parquet(RAIZ / "treino" / "base.parquet", index=False)
    e.to_csv(RAIZ / "estacoes.csv", index=False)
    q = pd.DataFrame(linhas, columns=["regra", "registros"])
    q["pct_do_inicial"] = (100 * q.registros / linhas[0][1]).round(2)
    q.to_csv(RAIZ / "qualidade.csv", index=False)
    print(q.to_string(index=False))
    print(d[VARS + ["Ra", "ETo"]].describe().round(2).to_string())
    print(e[(e.alt - e.alt_glo30).abs() > 50].to_string(index=False))


if __name__ == "__main__":
    main()
