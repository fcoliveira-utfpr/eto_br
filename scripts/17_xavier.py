"""Etapa 6: modelos finais e PM com as entradas do Xavier (BR-DWGD, 0,1 grau) no teste final (seção 8.3 do plano).

Repete o teste final (locais novos, 2016 a 07/2020) trocando as medidas da estação por:
xavier: a célula válida mais próxima da grade. A grade usou estas estações, então o resultado é otimista;
vizinhas: média das 5 estações mais próximas com registro no dia, ponderada por 1/distância², sem a própria. Estima
o erro num local sem estação, mas com um interpolador mais simples que o do Xavier.
O alvo é sempre a ETo-PM com as medidas da estação. Só roda depois de 16_teste_final.py; não ajusta nada.

    python scripts/17_xavier.py
"""
import importlib

import numpy as np
import pandas as pd
import xarray as xr
import xgboost as xgb
from scipy.spatial import cKDTree

from comum import RAIZ, VARS, eto_pm, ler, metricas, radiacao

es, tf = importlib.import_module("07_estrutura"), importlib.import_module("16_teste_final")
PASTA, INICIO, FIM, VIZINHAS = RAIZ / "treino" / "xavier", "2015-12-01", "2020-07-31", 5


def completar(x, e):
    """Ra, Rso e variáveis derivadas de uma tabela est, data e as cinco variáveis."""
    Ra, Rso = radiacao(e.lat.to_numpy()[x.est], e.alt.to_numpy()[x.est], x.data.dt.dayofyear.to_numpy())
    x["Ra"], x["Rso"] = Ra.astype("float32"), Rso.astype("float32")
    x["Tmin"] = np.minimum(x.Tmin, x.Tmax - .1)
    x["RH"] = x.RH.clip(5, 100)
    x["Rs"] = np.minimum(x.Rs, 1.05 * x.Rso)
    return tf.preparar(x)


def da_grade(estacoes, e):
    dias, cubo, ij = pd.date_range(INICIO, FIM), {}, None
    for v in VARS:
        partes = []
        for a in range(2015, 2021):
            with xr.open_dataset(PASTA / f"{v}_{a}.nc") as ds:
                q = ds[v]
                if ij is None:
                    i, j = np.where(np.isfinite(q.isel(time=0).values))
                    dist, k = cKDTree(np.c_[q.lat.values[i], q.lon.values[j]]).query(e[["lat", "lon"]].to_numpy()[estacoes])
                    assert dist.max() < .3
                    ij = xr.DataArray(i[k], dims="p"), xr.DataArray(j[k], dims="p")
                q = q.sel(time=slice(INICIO, FIM)).load()
                partes.append(q.isel(lat=ij[0], lon=ij[1]).transpose("time", "p").to_pandas())
        cubo[v] = pd.concat(partes).reindex(dias).to_numpy("float32")
        assert np.isfinite(cubo[v]).all(), v
    return completar(pd.DataFrame({"est": np.tile(estacoes, len(dias)), "data": np.repeat(dias, len(estacoes)),
                                   **{v: c.ravel() for v, c in cubo.items()}}), e)


def das_vizinhas(estacoes, obs, e):
    """obs: registros de todas as estações no período."""
    rad = np.radians(e[["lat", "lon"]].to_numpy())
    xyz = 6371 * np.c_[np.cos(rad[:, 0]) * np.cos(rad[:, 1]), np.cos(rad[:, 0]) * np.sin(rad[:, 1]), np.sin(rad[:, 0])]
    L = []
    for dia, q in obs.groupby("data"):
        fonte = q.est.to_numpy()
        dist, k = cKDTree(xyz[fonte]).query(xyz[estacoes], VIZINHAS + 1)
        w = 1 / np.maximum(dist, 1) ** 2
        w[fonte[k] == estacoes[:, None]] = 0
        w[(w > 0).all(1), -1] = 0  # sem a própria na lista: fica só com as 5 primeiras
        w /= w.sum(1, keepdims=True)
        L.append(pd.DataFrame({"est": estacoes, "data": dia, "km": np.where(w > 0, dist, np.inf).min(1),
                               **{v: (q[v].to_numpy()[k] * w).sum(1).astype("float32") for v in VARS}}))
    return completar(pd.concat(L, ignore_index=True), e)


def main():
    dev, e = ler("desenvolvimento")
    krs = es.krs_por_clima(dev, e)
    obs = pd.concat([dev, *(ler(t)[0] for t in tf.TESTES)], ignore_index=True)
    del dev
    obs = obs[obs.data.between(INICIO, FIM)].reset_index(drop=True)
    reg = pd.read_parquet(tf.PASTA / "registros.parquet")
    m = reg.teste.to_numpy() == tf.TESTES.index("teste_final")
    reg = reg[m].reset_index(drop=True)
    estacoes = np.sort(reg.est.unique())
    y, bloco = reg.ETo.to_numpy("float64"), e.bloco.to_numpy()[reg.est]
    conf, P, G, C, V = tf.configuracoes(), {}, [], [], []
    for c in conf:
        P["estacao", c, "modelo"], P["estacao", c, "pm"] = (np.load(tf.PASTA / f"{c}_{n}.npy")[m].astype("float64") for n in ("final", "pm"))
    medidas = reg[["est", "data"]].merge(obs, on=["est", "data"], how="left", validate="1:1")
    for fonte, x in (("xavier", da_grade(estacoes, e)), ("vizinhas", das_vizinhas(estacoes, obs, e))):
        g = tf.mem.grades(x, ["Tmed", "amplitude", "RH", "u2"])[0]
        x["dia"] = (x.data - x.data.min()).dt.days
        q = reg[["est", "data"]].merge(x, on=["est", "data"], how="left", validate="1:1")
        assert q[VARS].notna().all().all()
        if fonte == "vizinhas":
            print("distância da vizinha mais próxima (km), quartis:", np.quantile(q.groupby("est").km.median(), [.25, .5, .75]).round(0))
        for v in VARS:
            V.append(dict(fonte=fonte, variavel=v, **metricas(medidas[v], q[v])))
        for c in conf:
            pm = es.pm_com_normais(q, e, c, krs)
            X, nomes = tf.matriz(q, e, c, g, pm)
            b = xgb.Booster(model_file=tf.PASTA / f"{c}_final.json")
            P[fonte, c, "modelo"] = b.predict(xgb.DMatrix(X, feature_names=nomes)).astype("float64") + (pm if c in tf.vc.CORRIGE_PM else 0)
            P[fonte, c, "pm"] = pm.astype("float64")
        print(fonte, "pronto", flush=True)
    rng, clima = np.random.default_rng(es.SEMENTE), e.clima.to_numpy()[reg.est]
    n = pd.Series(1, reg.index).groupby(bloco).sum()
    w = rng.multinomial(len(n), np.ones(len(n)) / len(n), 2000)
    am = {k: np.sqrt((w @ pd.Series((p - y) ** 2).groupby(bloco).sum()) / (w @ n)) for k, p in P.items()}
    for (fonte, c, mod), p in P.items():
        r, d = am[fonte, c, mod], am[fonte, c, mod] - am[fonte, c, "pm"]
        G.append(dict(fonte=fonte, conjunto=c, modelo=mod, n=len(y), estacoes=len(estacoes), **metricas(y, p),
                      R2_meta=1 - ((p - y) ** 2).sum() / ((y - y.mean()) ** 2).sum(), RMSE_inf=np.quantile(r, .025), RMSE_sup=np.quantile(r, .975),
                      dif_pm_inf=np.quantile(d, .025), dif_pm_sup=np.quantile(d, .975)))
        t = pd.DataFrame({"clima": clima, "est": reg.est, "se": (p - y) ** 2, "er": p - y}).groupby("clima")
        C.append(pd.DataFrame({"estacoes": t.est.nunique(), "n": t.size(), "RMSE": np.sqrt(t.se.mean()), "vies": t.er.mean()})
                 .reset_index().assign(fonte=fonte, conjunto=c, modelo=mod))
    for t, f in ((pd.DataFrame(G), "xavier.csv"), (pd.concat(C), "xavier_clima.csv"), (pd.DataFrame(V), "xavier_variaveis.csv")):
        t.round(4).to_csv(RAIZ / f, index=False)
    print(pd.DataFrame(V).round(3).to_string(index=False))
    print(pd.DataFrame(G)[["fonte", "conjunto", "modelo", "RMSE", "RMSE_inf", "RMSE_sup", "R2_meta", "vies", "dif_pm_inf", "dif_pm_sup"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
