"""Teste final por estação e em médias de 10 dias (locais e anos novos), só com as previsões já gravadas.

NSE de cada estação (365 dias ou mais): compara com estudos que publicam a média entre estações. Decêndio com 8 dias ou
mais: escala do manejo da irrigação. Faixas de ETo: viés nos dias de maior demanda. Os intervalos de 95% do decêndio reamostram os blocos espaciais (2.000 vezes). Separa também
as estações automáticas das convencionais. Não ajusta nem escolhe nada.

    python scripts/19_escala_manejo.py
"""
import numpy as np
import pandas as pd

from comum import RAIZ

PASTA = RAIZ / "treino" / "teste_final"
CENARIOS = ["T", "T+RH", "T+RH+u2", "T+Rs", "T+RH+Rs"]


def por_tipo():
    """Erro por origem da Rs: piranômetro nas automáticas (código com letra) e insolação nas convencionais."""
    r = pd.read_parquet(PASTA / "registros.parquet")
    e = pd.read_csv(RAIZ / "estacoes_regioes.csv", dtype={"cod_estacao": str})
    auto, bloco = e.cod_estacao.str.match("^[A-Z]").to_numpy()[r.est], e.bloco.to_numpy()[r.est]
    L = []
    for t, teste in enumerate(("locais novos", "anos novos", "ambos")):
        for tipo, m in (("automática", auto), ("convencional", ~auto)):
            i = (r.teste.to_numpy() == t) & m
            _, b = np.unique(bloco[i], return_inverse=True)
            n = np.bincount(b)
            w = np.random.default_rng(2026).multinomial(len(n), np.ones(len(n)) / len(n), 2000)
            for c in CENARIOS:
                q = [(np.load(PASTA / f"{c}_{k}.npy")[i].astype("float64") - r.ETo.to_numpy("float64")[i]) ** 2 for k in ("final", "pm")]
                f, p = (np.sqrt((w @ np.bincount(b, x)) / (w @ n)) for x in q)
                inf, sup = np.quantile(f - p, [.025, .975])
                L.append(dict(teste=teste, tipo=tipo, conjunto=c, estacoes=r.est[i].nunique(), n=int(i.sum()), RMSE=np.sqrt(q[0].mean()),
                              RMSE_PM=np.sqrt(q[1].mean()), dif_inf=inf, dif_sup=sup))
    t = pd.DataFrame(L).round(4)
    t.to_csv(RAIZ / "teste_final_tipo.csv", index=False)
    print(t.to_string(index=False))


def main():
    r = pd.read_parquet(PASTA / "registros.parquet")
    m = r.teste.to_numpy() == 2
    r = r[m].reset_index(drop=True)
    o = r.ETo.astype("float64")
    bloco = pd.Series(pd.read_csv(RAIZ / "estacoes_regioes.csv").bloco.to_numpy()[r.est])
    nb = bloco.nunique()
    w = np.random.default_rng(2026).multinomial(nb, np.ones(nb) / nb, 2000)
    dec = (r.data.dt.month - 1) * 3 + ((r.data.dt.day - 1) // 10).clip(upper=2)
    chave = [r.est.rename("est"), r.data.dt.year.rename("ano"), dec.rename("dec")]
    L, boot = [], {}
    for c in CENARIOS:
        for nome in ("final", "pm"):
            p = pd.Series(np.load(PASTA / f"{c}_{nome}.npy")[m].astype("float64"))
            q = pd.DataFrame({"est": r.est, "o": o, "e": p - o, "b": bloco})
            g = q.groupby("est")
            n = g.size()
            nse = 1 - g.e.apply(lambda s: (s ** 2).sum()) / (g.o.var(ddof=0) * n)
            rm = g.e.apply(lambda s: np.sqrt((s ** 2).mean()))
            ok = n >= 365
            d = q[["o", "e", "b"]].groupby(chave).agg(o=("o", "mean"), e=("e", "mean"), n=("o", "size"), b=("b", "first"))
            d = d[d.n >= 8]
            s = d.assign(s=d.e ** 2).groupby("b").s.agg(["sum", "size"]).to_numpy()
            boot[c, nome] = np.sqrt((w @ s[:, 0]) / (w @ s[:, 1]))
            inf, sup = np.quantile(boot[c, nome], [.025, .975])
            alto = o >= 6
            L.append(dict(conjunto=c, modelo=nome, estacoes=int(ok.sum()), NSE_media=nse[ok].mean(), NSE_mediana=nse[ok].median(),
                          RMSE_mediana_estacoes=rm[ok].median(), decendios=len(d), RMSE_decendio=np.sqrt((d.e ** 2).mean()),
                          decendio_inf=inf, decendio_sup=sup,
                          RMSE_decendio_pct=100 * np.sqrt((d.e ** 2).mean()) / d.o.mean(), RMSE_dia_pct=100 * np.sqrt((q.e ** 2).mean()) / o.mean(),
                          dias_ETo6=int(alto.sum()), vies_ETo6=q.e[alto].mean()))
    t = pd.DataFrame(L).round(4)
    t.to_csv(RAIZ / "teste_final_manejo.csv", index=False)
    print(t.to_string(index=False))
    for a, b in ((("T+RH+u2", "final"), ("T+RH+Rs", "final")), (("T+RH+u2", "final"), ("T+Rs", "final")), *(((c, "final"), (c, "pm")) for c in CENARIOS)):
        print("diferença no decêndio", a, "-", b, np.quantile(boot[a] - boot[b], [.025, .975]).round(3))


if __name__ == "__main__":
    main()
    por_tipo()
