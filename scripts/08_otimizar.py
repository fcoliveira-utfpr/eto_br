"""Etapa 4: compara os otimizadores de hiperparâmetros do XGBoost (seção 9 do plano).

    python scripts/08_otimizar.py --preparar DESTINO.parquet      # amostra do desenvolvimento (local)
    python scripts/08_otimizar.py --rodar T WOA-CSO 1 --dados X.parquet --saida PASTA [--limite-min 330]
    python scripts/08_otimizar.py --cronometrar T --dados X.parquet
    python scripts/08_otimizar.py --reunir                       # junta os resultados baixados das releases

A função objetivo é a média do RMSE em 3 dobras espaciais. Cada avaliação vai para um CSV; se o trabalho
parar no limite de tempo, repetir o comando refaz o caminho com os valores já calculados e continua.

Com --memoria, usa as entradas dos dias anteriores (T, T+RH e T+RH+u2) e limites mais amplos para taxa, linhas
e colunas, porque vários ótimos da primeira busca caíram na borda. Exige a amostra v2, que traz essas colunas.

Com --por-clima, faz uma busca para cada clima de Köppen (estrutura S1, sem normais nem PM), com os limites da
primeira busca e 3 partes de blocos separadas dentro do clima. Serve para comparar com o modelo nacional.

Com --temporal, a função objetivo usa 3 períodos contíguos de anos em vez de 3 partes espaciais (anos novos nas
mesmas estações). Serve para ver se o tipo de validação usado na busca muda o resultado em locais novos.
"""
import argparse
import importlib
import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from comum import JUNTAR, RAIZ, ler  # noqa: E402
from otimizacao.metaheuristicas import otimizar  # noqa: E402

estrutura, mem = importlib.import_module("07_estrutura"), importlib.import_module("09_memoria")
N_AMOSTRA, SEMENTE = 200_000, 2026
NOMES = ["arvores", "profundidade", "taxa", "linhas", "colunas"]
GRADE = [(100, 200, 400, 700, 1000), (2, 3, 5, 7, 9), (0.02, 0.05, 0.10, 0.20), (0.70, 0.85, 1.00), (0.70, 1.00)]
CORRIGE_PM = {"T+RH+Rs"}  # estrutura N5 (corrige o PM com vento normal); nos outros conjuntos, N4 (etapa 3)
PADRAO = (400, 6, 0.05, 0.85, 0.85)  # o XGBoost sem otimização da etapa 3


LIMITES = dict(taxa=(0.02, 0.2), linhas=(0.7, 1.0), colunas=(0.7, 1.0))
LIMITES_AMPLOS = dict(taxa=(0.005, 0.2), linhas=(0.4, 1.0), colunas=(0.2, 1.0))
VAR_MEMORIA = ["Tmed", "amplitude", "RH", "u2"]


CLIMAS = ["Cwa", "Cfb", "As", "BSh", "Cfa", "Af", "Am", "Aw"]  # do menor para o maior


BUSCAS = {"v1": "otim", "v2": "otim_v2", "clima": "otim_clima", "temporal": "otim_temporal"}  # release -> pasta local


class TempoEsgotado(Exception):
    pass


def decodificar(x):
    """Ponto do cubo [0, 1]^5 -> hiperparâmetros; taxa em escala logarítmica, inteiros arredondados."""
    (a, b), (c, d), (e, f) = LIMITES["taxa"], LIMITES["linhas"], LIMITES["colunas"]
    return (int(round(100 + 900 * x[0])), int(round(2 + 7 * x[1])), round(float(a * (b / a) ** x[2]), 6),
            round(float(c + (d - c) * x[3]), 5), round(float(e + (f - e) * x[4]), 5))


def preparar(destino):
    d, e = ler("desenvolvimento")
    d["amplitude"], d["Tmed"] = d.Tmax - d.Tmin, (d.Tmax + d.Tmin) / 2
    g, dia = mem.grades(d, VAR_MEMORIA)
    i = estrutura.amostra(d, e, N_AMOSTRA, np.random.default_rng(SEMENTE))
    d = d.iloc[i].drop(columns=["amplitude", "Tmed"]).reset_index(drop=True)
    d = d.join(mem.memoria(g, d.est.to_numpy(), dia[i], False).round(3))
    d = d.assign(cod_estacao=e.cod_estacao.to_numpy()[d.est]).drop(columns="est")
    d[["cod_estacao", *d.columns.drop("cod_estacao")]].to_parquet(destino, index=False, compression="zstd")
    print(len(d), "registros,", d.cod_estacao.nunique(), "estações,", d.data.min().date(), "a", d.data.max().date(),
          round(Path(destino).stat().st_size / 1e6, 1), "MB")


class Objetivo:
    """RMSE médio em 3 dobras espaciais, com registro de cada avaliação em CSV."""

    def __init__(self, dados, conj, registro=None, limite_s=np.inf, memoria=False, clima=None, temporal=False):
        e = pd.read_csv(RAIZ / "estacoes_regioes.csv", dtype={"cod_estacao": str})
        d = pd.read_parquet(dados)
        d["est"] = pd.Index(e.cod_estacao).get_indexer(d.cod_estacao)
        assert (d.est >= 0).all() and (e.teste.to_numpy()[d.est] == 0).all() and d.data.dt.year.max() <= 2015
        if clima:
            d = d[e.koppen.replace(JUNTAR).to_numpy()[d.est] == clima].reset_index(drop=True)
        X = estrutura.entradas(d, e, conj)
        if not clima:
            X[estrutura.NORMAIS] = e[estrutura.NORMAIS].to_numpy("float32")[d.est]
            X["u2_normal_mes"] = estrutura.u2_normal(d, e).astype("float32")
        if memoria:
            usa = {"Tmed", "amplitude", *estrutura.CONJUNTOS[conj]}
            cols = [c for c in d.columns if "_" in c and c.rsplit("_", 1)[0] in usa]
            assert len(cols) == 5 * len(usa)
            X[cols] = d[cols].to_numpy("float32")
        y = d.ETo.to_numpy()
        if conj in CORRIGE_PM and not clima:  # o erro da correção é o próprio erro da ETo
            X["PM"] = estrutura.pm_com_normais(d, e, conj, None)
            y = y - X["PM"].to_numpy()
        dobra = e.dobra3.to_numpy()[d.est]
        if clima:  # do bloco com mais registros ao com menos, sempre para a parte menor
            n, soma, parte = d.groupby(e.bloco.to_numpy()[d.est]).size().sort_values(ascending=False, kind="stable"), [0, 0, 0], {}
            for b, v in n.items():
                k = int(np.argmin(soma))
                parte[b], soma[k] = k, soma[k] + v
            dobra = np.array([parte[b] for b in e.bloco.to_numpy()[d.est]])
        if temporal:
            n = np.bincount(d.data.dt.year)
            dobra = np.minimum((np.cumsum(n) - n / 2) / n.sum() * 3, 2.999).astype(int)[d.data.dt.year]
        self.n = len(d)
        self.dobras = []
        for k in range(3):
            tr = xgb.QuantileDMatrix(X[dobra != k], y[dobra != k])
            self.dobras.append((tr, xgb.DMatrix(X[dobra == k]), y[dobra == k]))
        self.registro, self.fim, self.pedidos, self.ajustes = registro, time.time() + limite_s, 0, 0
        self.valores = {}
        if registro and Path(registro).exists():
            r = pd.read_csv(registro)
            self.valores = {(int(a), int(b), float(c), float(l), float(m)): v
                            for a, b, c, l, m, v in r[NOMES + ["rmse"]].itertuples(index=False)}

    def um(self, p):
        self.pedidos += 1
        if p not in self.valores:
            if time.time() > self.fim:
                raise TempoEsgotado
            par = dict(max_depth=p[1], learning_rate=p[2], subsample=p[3], colsample_bytree=p[4], min_child_weight=1,
                       gamma=0, reg_alpha=0, reg_lambda=1, tree_method="hist", objective="reg:squarederror",
                       seed=SEMENTE, verbosity=0)
            erros = [np.sqrt(np.mean((xgb.train(par, tr, p[0]).predict(va) - y) ** 2)) for tr, va, y in self.dobras]
            self.valores[p] = float(np.mean(erros))
            self.ajustes += 1
            if self.registro:
                novo = not Path(self.registro).exists()
                with open(self.registro, "a") as f:
                    if novo:
                        f.write(",".join(NOMES + ["rmse"]) + "\n")
                    f.write(",".join(map(repr, (*p, self.valores[p]))) + "\n")
        return self.valores[p]

    def __call__(self, X):
        return np.array([self.um(decodificar(x)) for x in X])


def rodar(conj, metodo, semente, dados, saida, limite_min, memoria=False, clima=None, temporal=False):
    Path(saida).mkdir(parents=True, exist_ok=True)
    nome = f"{conj}_{metodo}_{semente}".replace("+", "-").replace("ó", "o") + (f"_{clima}" if clima else "")
    if (Path(saida) / f"{nome}.json").exists():
        return True
    if memoria:
        assert metodo != "grade"
        LIMITES.update(LIMITES_AMPLOS)
    t = time.time()
    f = Objetivo(dados, conj, Path(saida) / f"{nome}.csv", limite_min * 60, memoria, clima, temporal)
    try:
        padrao = f.um(PADRAO)
        f.pedidos = 0
        if metodo == "grade":
            v = [f.um(p) for p in itertools.product(*GRADE)]
            r = dict(f=min(v), historico=np.minimum.accumulate(v)[29::30].tolist(), troca=None)
            melhor = list(itertools.product(*GRADE))[int(np.argmin(v))]
        else:
            r = otimizar(metodo, f, len(NOMES), semente)
            melhor = decodificar(r.pop("x"))
    except TempoEsgotado:
        print(f"limite de tempo: {len(f.valores)} avaliações salvas; repita para continuar")
        return False
    assert f.pedidos == 600
    r = dict(conjunto=conj, estrutura="S1" if clima else "N5" if conj in CORRIGE_PM else "N4", clima=clima, busca="temporal" if temporal else "espacial", registros=f.n, memoria=memoria, metodo=metodo, semente=semente, rmse=r["f"], rmse_padrao=padrao, avaliacoes=f.pedidos,
             combinacoes_distintas=len(f.valores), parametros=dict(zip(NOMES, melhor)), troca=r["troca"],
             historico=[float(v) for v in r["historico"]], minutos_ultima_execucao=round((time.time() - t) / 60, 1))
    (Path(saida) / f"{nome}.json").write_text(json.dumps(r, indent=1, ensure_ascii=False))
    print(json.dumps({k: v for k, v in r.items() if k != "historico"}, ensure_ascii=False), flush=True)
    return True


def reunir():
    """Junta os .json baixados das releases: resultado final de cada busca e curva de convergência."""
    finais, curvas = [], []
    for busca, pasta in BUSCAS.items():
        for f in sorted((RAIZ / "treino" / pasta).glob("*.json")):
            q = json.loads(f.read_text())
            assert q["avaliacoes"] == 600 and len(q["historico"]) == 20 and q.get("busca", "espacial") == ("temporal" if busca == "temporal" else "espacial")
            c = dict(busca=busca, conjunto=q["conjunto"], clima=q.get("clima"), metodo=q["metodo"], semente=q["semente"])
            finais.append({**c, "registros": q.get("registros"), "rmse": q["rmse"], "rmse_padrao": q["rmse_padrao"], **q["parametros"]})
            curvas += [{**c, "avaliacoes": 30 * (i + 1), "rmse": v} for i, v in enumerate(q["historico"])]
    a = pd.DataFrame(finais)
    a["registros"] = a.registros.astype("Int64")
    assert not a.duplicated(["busca", "conjunto", "clima", "metodo", "semente"]).any()
    a.round(6).to_csv(RAIZ / "otimizacao_finais.csv", index=False)
    pd.DataFrame(curvas).round(6).to_csv(RAIZ / "otimizacao.csv", index=False)
    print(a.fillna({"clima": "-"}).groupby(["busca", "conjunto", "metodo"]).agg(buscas=("rmse", "size"), climas=("clima", "nunique")).to_string())


def cronometrar(conj, dados):
    f = Objetivo(dados, conj)
    for p in (PADRAO, (100, 2, .2, .7, .7), (550, 5, .06, .85, .85), (1000, 7, .05, .85, .85), (1000, 9, .02, 1.0, 1.0)):
        t = time.time()
        print(p, f"RMSE {f.um(p):.4f}", f"{time.time() - t:.1f} s", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--preparar")
    ap.add_argument("--rodar", nargs=3, metavar=("CONJUNTO", "METODO", "SEMENTE"))
    ap.add_argument("--cronometrar")
    ap.add_argument("--dados")
    ap.add_argument("--saida", default="resultados")
    ap.add_argument("--limite-min", type=float, default=330)
    ap.add_argument("--memoria", action="store_true")
    ap.add_argument("--por-clima", action="store_true")
    ap.add_argument("--temporal", action="store_true")
    ap.add_argument("--reunir", action="store_true")
    a = ap.parse_args()
    if a.preparar:
        preparar(a.preparar)
    elif a.reunir:
        reunir()
    elif a.cronometrar:
        cronometrar(a.cronometrar, a.dados)
    elif a.por_clima:
        fim = time.time() + a.limite_min * 60
        for c in CLIMAS:
            if not rodar(a.rodar[0], a.rodar[1], int(a.rodar[2]), a.dados, a.saida, (fim - time.time()) / 60, clima=c):
                break
    else:
        rodar(a.rodar[0], a.rodar[1], int(a.rodar[2]), a.dados, a.saida, a.limite_min, a.memoria, temporal=a.temporal)
