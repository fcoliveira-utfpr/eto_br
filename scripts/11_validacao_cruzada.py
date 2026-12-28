"""Validação cruzada espacial, temporal e espaço-temporal no desenvolvimento (até 2015).

espacial: 5 partes de blocos de 3 graus, todos os anos (locais novos)
temporal: 5 períodos contíguos com número parecido de registros, todas as estações (anos novos)
espaço-temporal: cada par parte x período; o treino exclui a parte e também o período (locais e anos novos)

Os três avaliam os mesmos registros (um quinto do desenvolvimento, sorteado) com treinos de até 200 mil
registros. Não abre os conjuntos de teste. Pode ser interrompido e repetido.

    python scripts/11_validacao_cruzada.py
    python scripts/11_validacao_cruzada.py --resumo
"""
import importlib
import sys
import time

import numpy as np
import pandas as pd

from comum import RAIZ, ler

es, mem = importlib.import_module("07_estrutura"), importlib.import_module("09_memoria")
SAIDA = RAIZ / "validacao_cruzada_estacoes.csv"
MEMORIA, CORRIGE_PM = {"T", "T+RH", "T+RH+u2"}, {"T+RH+Rs"}
ESQUEMAS = {"espacial": [(k, None) for k in range(5)], "temporal": [(None, j) for j in range(5)],
            "espaço-temporal": [(k, j) for k in range(5) for j in range(5)]}


def periodos(ano):
    """Período (0 a 4) de cada registro: anos inteiros, contíguos, com número parecido de registros."""
    n = np.bincount(ano)
    p = np.minimum((np.cumsum(n) - n / 2) / n.sum() * 5, 4.999).astype(int)
    return p[ano]


def montar(q, e, conj, g):
    x = es.entradas(q, e, conj)
    x[es.NORMAIS] = e[es.NORMAIS].to_numpy("float32")[q.est]
    x["u2_normal_mes"] = es.u2_normal(q, e).astype("float32")
    if conj in MEMORIA:
        x = x.join(mem.memoria({c: g[c] for c in ("Tmed", "amplitude", *es.CONJUNTOS[conj])}, q.est.to_numpy(), q.dia.to_numpy(), False))
    return x


def main():
    d, e = ler("desenvolvimento")
    d["amplitude"], d["Tmed"] = d.Tmax - d.Tmin, (d.Tmax + d.Tmin) / 2
    d["dia"] = (d.data - d.data.min()).dt.days
    ano = d.data.dt.year.to_numpy()
    parte, per = e.dobra5.to_numpy()[d.est], periodos(ano)
    for j in range(5):
        print(f"período {j}: {ano[per == j].min()} a {ano[per == j].max()}, {(per == j).sum()} registros", flush=True)
    g, _ = mem.grades(d, ["Tmed", "amplitude", "RH", "u2"])
    av = np.zeros(len(d), bool)
    av[np.random.default_rng(es.SEMENTE).choice(len(d), len(d) // 5, replace=False)] = True
    te, pa_te, pe_te = d[av].reset_index(drop=True), parte[av], per[av]
    y = te.ETo.to_numpy("float64")
    feitos = set()
    if SAIDA.exists():
        r = pd.read_csv(SAIDA, usecols=["esquema", "conjunto", "parte", "periodo"]).drop_duplicates()
        feitos = set(r.itertuples(index=False, name=None))
    X = {}
    for esq, combos in ESQUEMAS.items():
        for i, (k, j) in enumerate(combos):
            chave = (-1 if k is None else k, -1 if j is None else j)
            falta = [c for c in es.CONJUNTOS if (esq, c, *chave) not in feitos]
            if not falta:
                continue
            fora_treino = np.zeros(len(d), bool)
            alvo = np.ones(len(te), bool)
            if k is not None:
                fora_treino |= parte == k
                alvo &= pa_te == k
            if j is not None:
                fora_treino |= per == j
                alvo &= pe_te == j
            treino = d[~fora_treino]
            krs = es.krs_por_clima(treino, e)
            tr = treino.iloc[es.amostra(treino, e, es.N_TREINO, np.random.default_rng(es.SEMENTE + i))].reset_index(drop=True)
            assert not (k is not None and (e.dobra5.to_numpy()[tr.est] == k).any())
            del treino
            q, yt = te[alvo].reset_index(drop=True), tr.ETo.to_numpy()
            for conj in falta:
                t = time.time()
                a, b = montar(tr, e, conj, g), montar(q, e, conj, g)
                pm = es.pm_com_normais(q, e, conj, krs).astype("float64")
                if conj in CORRIGE_PM:
                    pt = es.pm_com_normais(tr, e, conj, krs)
                    p = pm + es.modelo().fit(a.assign(PM=pt), yt - pt).predict(b.assign(PM=pm.astype("float32")))
                else:
                    p = es.modelo().fit(a, yt).predict(b).astype("float64")
                o = y[alvo]
                r = pd.DataFrame({"est": q.est, "per": pe_te[alvo], "n": 1, "sse": (p - o) ** 2, "sse_pm": (pm - o) ** 2, "dif": p - o,
                                  "sy": o, "syy": o * o}).groupby(["est", "per"], as_index=False).sum()
                r = r.assign(esquema=esq, conjunto=conj, parte=chave[0], periodo=chave[1], bloco=e.bloco.to_numpy()[r.est],
                             cod_estacao=e.cod_estacao.to_numpy()[r.est])
                r = r[["esquema", "conjunto", "parte", "periodo", "cod_estacao", "bloco", "per", "n", "sse", "sse_pm", "dif", "sy", "syy"]].round(4)
                r.to_csv(SAIDA, mode="a", header=not SAIDA.exists(), index=False)
                print(esq, chave, conj, f"{np.sqrt(np.mean((p - o) ** 2)):.3f}", f"{time.time() - t:.0f} s", flush=True)
    resumo()


def resumo():
    r = pd.read_csv(SAIDA)
    rng, L = np.random.default_rng(es.SEMENTE), []
    for (esq, conj), q in r.groupby(["esquema", "conjunto"], sort=False):
        b = q.groupby("bloco")[["n", "sse", "sse_pm", "dif", "sy", "syy"]].sum()
        w = rng.multinomial(len(b), np.ones(len(b)) / len(b), 2000)
        am = np.sqrt((w @ b.sse) / (w @ b.n))
        s = b.sum()
        sst = s.syy - s.sy ** 2 / s.n
        L.append(dict(esquema=esq, conjunto=conj, n=int(s.n), RMSE=np.sqrt(s.sse / s.n), ic_inf=np.quantile(am, .025), ic_sup=np.quantile(am, .975),
                      R2=1 - s.sse / sst, vies=s.dif / s.n, RMSE_PM=np.sqrt(s.sse_pm / s.n), R2_PM=1 - s.sse_pm / sst))
    t = pd.DataFrame(L).round(4)
    t.to_csv(RAIZ / "validacao_cruzada.csv", index=False)
    print(t.to_string(index=False))
    print(t.pivot(index="conjunto", columns="esquema", values="R2").loc[[c for c in es.CONJUNTOS if c in set(t.conjunto)]].to_string())


if __name__ == "__main__":
    resumo() if "--resumo" in sys.argv else main()
