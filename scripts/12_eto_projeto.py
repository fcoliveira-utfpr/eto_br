"""ETo de projeto com 80% de probabilidade (P80): erro de cada cenário, com os modelos finais.

ETo de projeto: maior média decendial (mm/dia) de cada ano e, entre os anos, o percentil 80. A referência usa a
FAO-56 PM com todas as variáveis observadas; os cenários usam os mesmos dias, com modelos que não viram a região da
estação (5 partes espaciais) e a PM com as variáveis ausentes estimadas pelas normais. ETc de projeto = Kc x P80:
com Kc constante, o erro em % não depende da cultura.

Regras: decêndio com 8 dias ou mais, ano com 33 decêndios ou mais, estação com 10 anos ou mais. Até 2015.
A versão corrigida multiplica o P80 pela mediana de obs/est das estações das outras quatro partes.

    python scripts/12_eto_projeto.py
    python scripts/12_eto_projeto.py --resumo
    python scripts/12_eto_projeto.py --teste   # locais reservados, com as previsões de 16_teste_final.py
"""
import importlib
import sys

import numpy as np
import pandas as pd

from comum import RAIZ, finais, ler

es, mem, vc = (importlib.import_module(m) for m in ("07_estrutura", "09_memoria", "11_validacao_cruzada"))
ANUAL = RAIZ / "eto_projeto_anual.csv"
DIAS, DECENDIOS, ANOS, PERCENTIL = 8, 33, 10, .8


def dias_validos(d):
    """Decêndio (0 a 35) de cada registro e máscara dos registros que entram no cálculo."""
    dec = (d.data.dt.month - 1) * 3 + ((d.data.dt.day - 1) // 10).clip(upper=2)
    ano = d.data.dt.year
    ok = d.groupby([d.est, ano.rename("ano"), dec.rename("dec")]).ETo.transform("size") >= DIAS
    c = pd.DataFrame({"est": d.est, "ano": ano, "dec": dec})[ok]
    n = c.drop_duplicates().groupby(["est", "ano"]).size()
    n = n[n >= DECENDIOS].reset_index()[["est", "ano"]]
    n = n[n.groupby("est").ano.transform("size") >= ANOS]
    chave = pd.MultiIndex.from_frame(n)
    return dec.to_numpy(), ok.to_numpy() & pd.MultiIndex.from_arrays([d.est, ano]).isin(chave)


def main():
    d, e = ler("desenvolvimento")
    d["amplitude"], d["Tmed"] = d.Tmax - d.Tmin, (d.Tmax + d.Tmin) / 2
    d["dia"] = (d.data - d.data.min()).dt.days
    dec, usa = dias_validos(d)
    parte = e.dobra5.to_numpy()[d.est]
    g, _ = mem.grades(d, ["Tmed", "amplitude", "RH", "u2"])
    print(usa.sum(), "registros,", d.est[usa].nunique(), "estações", flush=True)
    L = []
    for k in range(5):
        treino = d[parte != k]
        krs = es.krs_por_clima(treino, e)
        tr = treino.iloc[es.amostra(treino, e, es.N_TREINO, np.random.default_rng(es.SEMENTE + k))].reset_index(drop=True)
        del treino
        assert not (e.dobra5.to_numpy()[tr.est] == k).any()
        alvo = usa & (parte == k)
        q = d[alvo].reset_index(drop=True)
        grupo = [q.est.rename("est"), q.data.dt.year.rename("ano"), pd.Series(dec[alvo], name="dec")]
        for conj in es.CONJUNTOS:
            pm = es.pm_com_normais(q, e, conj, krs).astype("float64")
            a, y = vc.montar(tr, e, conj, g), tr.ETo.to_numpy()
            if conj in vc.CORRIGE_PM:
                pt = es.pm_com_normais(tr, e, conj, krs)
                m, base = es.modelo(**finais(conj)).fit(a.assign(PM=pt), y - pt), pm
            else:
                m, base = es.modelo(**finais(conj)).fit(a, y), 0
            p = np.empty(len(q))
            for i in range(0, len(q), 200_000):
                f = q.iloc[i:i + 200_000].reset_index(drop=True)
                x = vc.montar(f, e, conj, g)
                if conj in vc.CORRIGE_PM:
                    x = x.assign(PM=pm[i:i + 200_000].astype("float32"))
                p[i:i + 200_000] = m.predict(x)
            t = pd.DataFrame({"obs": q.ETo.astype("float64"), "xgb": p + base, "pm": pm}).groupby(grupo).mean()
            t = t.groupby(["est", "ano"]).max().reset_index()
            L.append(t.assign(conjunto=conj, parte=k))
            print(k, conj, len(q), flush=True)
    r = pd.concat(L, ignore_index=True)
    r.insert(0, "cod_estacao", e.cod_estacao.to_numpy()[r.est])
    r["bloco"], r["clima"] = e.bloco.to_numpy()[r.est], e.clima.to_numpy()[r.est]
    r.drop(columns="est").round(4).to_csv(ANUAL, index=False)
    resumo()


def por_estacao():
    r = pd.read_csv(ANUAL, dtype={"cod_estacao": str})
    t = r.groupby(["conjunto", "cod_estacao", "parte", "bloco", "clima"], sort=False)[["obs", "xgb", "pm"]].quantile(PERCENTIL)
    t = t.join(r.groupby(["conjunto", "cod_estacao"]).size().rename("anos")).reset_index()
    for c in ("xgb", "pm"):
        razao = t.obs / t[c]
        for (conj, k), i in t.groupby(["conjunto", "parte"]).groups.items():
            t.loc[i, f"{c}_corrigido"] = t.loc[i, c] * razao[(t.conjunto == conj) & (t.parte != k)].median()
    return t


def teste():
    """P80 nas estações reservadas (todos os anos, até 07/2020); fator de correção mediano do desenvolvimento."""
    pasta = RAIZ / "treino" / "teste_final"
    r = pd.read_parquet(pasta / "registros.parquet")
    local = r.teste.to_numpy() != 1
    d, e = r[local].reset_index(drop=True), pd.read_csv(RAIZ / "estacoes_regioes.csv", dtype={"cod_estacao": str})
    dec, usa = dias_validos(d)
    dv, L = por_estacao(), []
    for conj in es.CONJUNTOS:
        p = {k: np.load(pasta / f"{conj}_{n}.npy")[local].astype("float64") for k, n in (("xgb", "final"), ("pm", "pm"))}
        q = pd.DataFrame({"est": d.est, "ano": d.data.dt.year, "dec": dec, "obs": d.ETo.astype("float64"), **p})[usa]
        q = q.groupby(["est", "ano", "dec"]).mean().groupby(["est", "ano"]).max()
        t = q.groupby("est").quantile(PERCENTIL).join(q.groupby("est").size().rename("anos")).reset_index()
        s = dv[dv.conjunto == conj]
        for c in ("xgb", "pm"):
            t[f"{c}_corrigido"] = t[c] * (s.obs / s[c]).median()
        L.append(t.assign(conjunto=conj))
    t = pd.concat(L, ignore_index=True)
    t.insert(0, "cod_estacao", e.cod_estacao.to_numpy()[t.est])
    t["bloco"], t["clima"] = e.bloco.to_numpy()[t.est], e.koppen.replace({"BWh": "BSh", "Cwb": "Cwa"}).to_numpy()[t.est]
    resumo(t.drop(columns="est"), "_teste")


def resumo(t=None, sufixo=""):
    t = por_estacao() if t is None else t
    t.round(4).to_csv(RAIZ / f"eto_projeto_estacoes{sufixo}.csv", index=False)
    rng, L = np.random.default_rng(es.SEMENTE), []
    for conj, q in t.groupby("conjunto", sort=False):
        for c in ("pm", "pm_corrigido", "xgb", "xgb_corrigido"):
            er = (q[c] / q.obs - 1) * 100
            b = pd.DataFrame({"n": 1, "e": er, "a": er.abs()}).groupby(q.bloco).sum()
            w = rng.multinomial(len(b), np.ones(len(b)) / len(b), 2000)
            v, a = (w @ b.e) / (w @ b.n), (w @ b.a) / (w @ b.n)
            L.append(dict(conjunto=conj, metodo=c, estacoes=len(q), vies_pct=er.mean(), vies_inf=np.quantile(v, .025), vies_sup=np.quantile(v, .975),
                          erro_abs_pct=er.abs().mean(), abs_inf=np.quantile(a, .025), abs_sup=np.quantile(a, .975),
                          RMSE=np.sqrt(np.mean((q[c] - q.obs) ** 2)), sub10_pct=(er < -10).mean() * 100, sobre10_pct=(er > 10).mean() * 100))
    s = pd.DataFrame(L).round(2)
    s.to_csv(RAIZ / f"eto_projeto{sufixo}.csv", index=False)
    print(s.to_string(index=False))


if __name__ == "__main__":
    teste() if "--teste" in sys.argv else resumo() if "--resumo" in sys.argv else main()
