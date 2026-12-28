"""Funções comuns às etapas: ETo-PM do projeto, leitura das partições e métricas."""
from pathlib import Path

import numpy as np
import pandas as pd
from agrometeorologiapy import en as ag

RAIZ = Path(__file__).resolve().parents[1] / "dados"
VARS = ["Tmax", "Tmin", "Rs", "RH", "u2"]
ULTIMO_ANO = 2015
JUNTAR = {"BWh": "BSh", "Cwb": "Cwa"}  # climas com poucas estações


def radiacao(lat, alt, doy):
    dec = ag.solar_declination(doy)
    Ra = ag.extraterrestrial_radiation(lat, dec, ag.sunset_hour_angle(lat, dec), ag.inverse_relative_distance(doy))
    return Ra, (0.75 + 2e-5 * alt) * Ra


def eto_pm(Tmax, Tmin, Rs, RH, u2, alt, Rso):
    Tm = (Tmax + Tmin) / 2
    es = (ag.saturation_vapour_pressure(Tmax) + ag.saturation_vapour_pressure(Tmin)) / 2
    ea = es * RH / 100
    Rn = ag.net_shortwave_radiation(Rs, 0.23) + ag.net_longwave_radiation(Tmax, Tmin, ea, np.minimum(Rs, Rso), Rso)
    return ag.eto_penman_monteith(Rn, 0, Tm, u2, es, ea, ag.slope_vapour_pressure_curve(Tm),
                                  ag.psychrometric_constant(ag.atmospheric_pressure(alt)))


def ler(parte="desenvolvimento"):
    """(registros, estações). Em registros, `est` é a linha da estação na segunda tabela.

    parte: desenvolvimento, teste_espacial, teste_temporal ou teste_final. As três últimas só devem
    ser abertas na etapa 5 do plano.
    """
    e = pd.read_csv(RAIZ / "estacoes_regioes.csv", dtype={"cod_estacao": str})
    e["clima"] = e.koppen.replace(JUNTAR)
    d = pd.read_parquet(RAIZ / "treino" / "base.parquet")
    cod = pd.Index(e.cod_estacao).get_indexer(d.cod_estacao.cat.categories.astype(str))
    d["est"] = cod[d.cod_estacao.cat.codes].astype("int16")
    d = d.drop(columns="cod_estacao")
    local, tempo = {"desenvolvimento": (0, False), "teste_espacial": (1, False),
                    "teste_temporal": (0, True), "teste_final": (1, True)}[parte]
    ok = (d.est.to_numpy() >= 0) & (e.teste.to_numpy()[d.est] == local) & ((d.data.dt.year > ULTIMO_ANO) == tempo).to_numpy()
    return d[ok].reset_index(drop=True), e


def finais(conj):
    """Hiperparâmetros finais do cenário (scripts/15_hiperparametros_finais.py), nos nomes do XGBRegressor."""
    r = pd.read_csv(RAIZ / "hiperparametros_finais.csv").set_index("conjunto").loc[conj]
    return dict(n_estimators=int(r.arvores), max_depth=int(r.profundidade), learning_rate=r.taxa, subsample=r.linhas, colsample_bytree=r.colunas)


def metricas(obs, est):
    obs, est = np.asarray(obs, "float64"), np.asarray(est, "float64")
    r = np.corrcoef(obs, est)[0, 1]
    kge = 1 - np.sqrt((r - 1) ** 2 + (est.std() / obs.std() - 1) ** 2 + (est.mean() / obs.mean() - 1) ** 2)
    return dict(RMSE=np.sqrt(np.mean((est - obs) ** 2)), MAE=np.mean(np.abs(est - obs)), vies=np.mean(est - obs),
                R2=r ** 2, KGE=kge)
