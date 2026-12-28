"""Gráficos de resultados. Uso: python code/graficos.py [nome ...] (sem nomes, gera todos)."""
import json
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from estilo import (AMARELO, AZUL, CENARIOS, CURTO, DADOS, DIV, EIXO, GRADE, LARANJA, MAGENTA, MESES, SEQ, SEQ2, TINTA,
                    TINTA2, VERDE, num, eixo_num, mapa_calor, salvar)

META = 0.46
CLIMAS = ["Af", "Am", "Aw", "As", "BSh", "Cfa", "Cfb", "Cwa"]


def previsoes():
    return pd.read_parquet(DADOS / "treino" / "previsoes.parquet")


def pm_x_xgb():
    r = previsoes()
    g = r.groupby("conjunto")
    var = r[r.conjunto == "T"].obs.astype(float).var()
    t = pd.DataFrame({c: g.apply(lambda q, c=c: np.sqrt(np.mean((q[c].astype(float) - q.obs) ** 2))) for c in ("pm", "xgb")})
    t = t.loc[list(CENARIOS)][::-1]
    fig, ax = plt.subplots(figsize=(6.6, 3))
    y = np.arange(len(t))
    ax.hlines(y, t.xgb, t.pm, color=EIXO, lw=2, zorder=1)
    ax.scatter(t.pm, y, s=52, color=LARANJA, ec="white", lw=1.2, label="Penman-Monteith with missing variables estimated", zorder=3)
    ax.scatter(t.xgb, y, s=52, color=AZUL, ec="white", lw=1.2, label="XGBoost", zorder=4)
    ax.axvline(META, color=TINTA2, lw=1.2, ls=(0, (5, 3)), zorder=0)
    ax.text(META, len(t) - .42, "R² = 0.90", ha="center", va="bottom", fontsize=7, color=TINTA2)
    for i, (p, x) in enumerate(zip(t.pm, t.xgb)):
        ax.text(1.0, i, f"{num(1 - p * p / var)}", ha="center", va="center", fontsize=7.5)
        ax.text(1.1, i, f"{num(1 - x * x / var)}", ha="center", va="center", fontsize=7.5, fontweight="bold")
    ax.text(1.05, len(t) + .1, "R²", ha="center", fontsize=7.5, color=TINTA2)
    ax.text(1.0, len(t) - .42, "PM", ha="center", fontsize=7, color=TINTA2)
    ax.text(1.1, len(t) - .42, "XGBoost", ha="center", fontsize=7, color=TINTA2)
    ax.set_yticks(y, [CENARIOS[c] for c in t.index])
    ax.set_xlim(-.02, .9)
    ax.set_ylim(-.5, len(t) - .5)
    ax.set_xlabel("RMSE (mm day⁻¹)")
    ax.grid(axis="x")
    eixo_num(ax.xaxis)
    ax.legend(loc="upper left", bbox_to_anchor=(-.02, -.2), ncol=2, handletextpad=.3)
    salvar(fig, "result_01_pm_vs_xgboost")


def estruturas():
    t = pd.read_csv(DADOS / "estrutura.csv").drop_duplicates(["conjunto", "estrutura"])
    p = t.pivot(index="estrutura", columns="conjunto", values="RMSE")
    nomes = {"PM com normais": "PM with climate normals", "N0": "N0  national", "N1 Köppen": "N1  + Köppen", "N2 bioma": "N2  + biome",
             **{f"N3 k-means {k}": f"N3  + k-means {k}" for k in (4, 6, 8, 10)}, "N4 normais": "N4  + climate normals",
             "N5 normais + correção do PM": "N5  normals, corrects PM", "S1 Köppen": "S1  one per Köppen class",
             "S2 bioma": "S2  one per biome", **{f"S3 k-means {k}": f"S3  one per k-means {k}" for k in (4, 6, 8, 10)}}
    p = p.loc[list(nomes), [c for c in CENARIOS if c != "T+RH+u2+Rs"]].rename(index=nomes)
    exc = 100 * (p / p.min() - 1)
    fig, ax = plt.subplots(figsize=(5.8, 5.2))
    im = mapa_calor(ax, p.rename(columns=CURTO), SEQ, 3, 0, 25, exc.rename(columns=CURTO))
    for i, c in enumerate(p.columns):
        j = len(p) - 1 - int(np.argmin(p[c]))
        ax.add_patch(plt.Rectangle((i + .03, j + .04), .94, .92, fill=False, ec=TINTA, lw=1.3))
    ax.axhline(len(p) - 1, color=TINTA2, lw=.8)
    ax.axhline(6, color=TINTA2, lw=.8)
    ax.xaxis.tick_top()
    cb = fig.colorbar(im, ax=ax, shrink=.5, pad=.03, extend="max")
    cb.set_label("RMSE above the best in each scenario (%)")
    cb.outline.set_visible(False)
    ax.text(0, -.35, "Values: RMSE (mm day⁻¹), 5 spatial folds. Outline: best in each scenario.", fontsize=7, color=TINTA2, va="top")
    salvar(fig, "result_02_structure_heatmap")


def intervalos():
    t = pd.read_csv(DADOS / "estrutura.csv").query("base == 'PM com normais'")
    q = {"N0": "National (N0)", "S1 Köppen": "One per climate (S1)", "N3 k-means 10": "National + k-means 10 (N3)",
         "N4 normais": "National + normals (N4)", "N5 normais + correção do PM": "Corrects PM (N5)"}
    cen = [c for c in CENARIOS if c != "T+RH+u2+Rs"]
    fig, axs = plt.subplots(1, len(cen), figsize=(8.4, 2.2), sharey=True, sharex=True)
    for ax, c in zip(axs, cen):
        s = t[t.conjunto == c].set_index("estrutura").loc[list(q)[::-1]]
        y = np.arange(len(s))
        ax.axvline(0, color=TINTA2, lw=1.2, ls=(0, (5, 3)))
        ax.hlines(y, s.ic_inf, s.ic_sup, color=AZUL, lw=2)
        ax.scatter(s.dif, y, s=34, color=AZUL, ec="white", lw=1, zorder=3)
        ax.set_title(CURTO[c])
        ax.set_yticks(y, [q[i] for i in s.index])
        ax.set_ylim(-.6, len(s) - .4)
        ax.grid(axis="x")
        eixo_num(ax.xaxis)
    fig.supxlabel("RMSE difference from PM with normals (mm day⁻¹) and 95% interval; left of zero, the model is better",
                  fontsize=8, color=TINTA2, y=-.06)
    fig.subplots_adjust(wspace=.12)
    salvar(fig, "result_03_structure_intervals")


def otimizadores():
    pasta = DADOS / "treino" / "otim"
    arq = DADOS / "otimizacao.csv"
    if pasta.exists():
        L = [json.loads(f.read_text()) for f in sorted(pasta.glob("*.json"))]
        pd.DataFrame([dict(conjunto=q["conjunto"], metodo=q["metodo"], semente=q["semente"], avaliacoes=30 * (i + 1), rmse=v,
                           rmse_padrao=q["rmse_padrao"], **q["parametros"])
                      for q in L for i, v in enumerate(q["historico"])]).round(6).to_csv(arq, index=False)
    r = pd.read_csv(arq)
    met = {"WOA-CSO": AZUL, "bayesiana": LARANJA, "CSO": VERDE, "WOA": AMARELO, "aleatória": MAGENTA}
    nome = {"bayesiana": "Bayesian", "aleatória": "Random", "grade": "Grid"}
    fig, axs = plt.subplots(2, 2, figsize=(7.4, 5), gridspec_kw=dict(height_ratios=[1.25, 1], hspace=.42, wspace=.24))
    for j, c in enumerate(("T", "T+RH+Rs")):
        s = r[r.conjunto == c]
        ax = axs[0, j]
        for m, cor in met.items():
            g = s[s.metodo == m].groupby("avaliacoes").rmse
            ax.plot(g.mean().index, g.mean(), color=cor, lw=2, label=m if m not in nome else nome[m], zorder=5 if m == "WOA-CSO" else 3)
        fim = s[s.avaliacoes == 600]
        ax.set_title(f"{'ab'[j]})  {CENARIOS[c]}")
        ax.set_xlabel("Evaluations")
        ax.set_xlim(0, 610)
        ax.grid(axis="y")
        ax.locator_params(axis="y", nbins=6, steps=[1, 2, 5, 10])
        eixo_num(ax.yaxis, 4)
        ax2 = axs[1, j]
        ordem = [*met, "grade"][::-1]
        for y, m in enumerate(ordem):
            v = fim[fim.metodo == m].rmse
            cor = met.get(m, TINTA2)
            ax2.scatter(v, np.full(len(v), y), s=26, color=cor, ec="white", lw=.6, alpha=.75, zorder=3)
            ax2.vlines(v.mean(), y - .3, y + .3, color=TINTA, lw=1.6, zorder=4)
        ax2.set_yticks(range(len(ordem)), [nome.get(m, m) for m in ordem])
        ax2.set_title(f"{'cd'[j]})  Final RMSE by seed (bar: mean)")
        ax2.set_xlabel(f"RMSE (mm day⁻¹); not optimized: {num(s.rmse_padrao.iloc[0], 3)}")
        ax2.grid(axis="x")
        ax2.set_ylim(-.6, len(ordem) - .4)
        ax2.locator_params(axis="x", nbins=5)
        eixo_num(ax2.xaxis, 4)
    axs[0, 0].set_ylabel("Best RMSE so far\n(mm day⁻¹, mean of 5 seeds)")
    axs[0, 1].legend(loc="upper right")
    salvar(fig, "result_04_optimizers")


def memoria():
    b = pd.read_csv(DADOS / "memoria_blocos.csv")
    s = b.groupby(["conjunto", "entrada"])[["n", "sse"]].sum()
    rm = np.sqrt(s.sse / s.n).unstack()
    cen, ent = ["T", "T+RH", "T+RH+u2"], ["sem memória", "passado", "passado e futuro"]
    fig, ax = plt.subplots(figsize=(5.6, 2.7))
    for i, (e, cor) in enumerate(zip(ent, (EIXO, AZUL, VERDE))):
        v = rm.loc[cen, e]
        x = np.arange(3) + (i - 1) * .24
        ax.bar(x, v, .21, color=cor, label=["Same day only", "With previous days", "With previous and following days"][i])
        for a, w in zip(x, v):
            ax.text(a, w - .015, num(w, 3), ha="center", va="top", fontsize=6.5, color=TINTA if cor == EIXO else "white", fontweight="bold")
    ax.axhline(META, color=TINTA2, lw=1.2, ls=(0, (5, 3)))
    ax.text(2.42, META + .01, "R² = 0.90", fontsize=7, color=TINTA2, ha="left")
    ax.set_xticks(range(3), [CENARIOS[c].replace(" and", "\nand") for c in cen])
    ax.set_ylabel("RMSE (mm day⁻¹)")
    ax.set_xlim(-.5, 2.75)
    ax.set_ylim(0, .8)
    ax.grid(axis="y")
    eixo_num(ax.yaxis)
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -.18), ncol=3, columnspacing=1.2, handlelength=1)
    salvar(fig, "result_05_previous_days")


def dispersao():
    r = previsoes()
    fig, axs = plt.subplots(2, 3, figsize=(7.6, 4.9), sharex=True, sharey=True, layout="constrained")
    var = r[r.conjunto == "T"].obs.astype(float).var()
    for i, (ax, c) in enumerate(zip(axs.flat, CENARIOS)):
        q = r[r.conjunto == c]
        im = ax.hexbin(q.obs, q.xgb, gridsize=70, extent=(0, 12, 0, 12), bins="log", mincnt=1, cmap=SEQ, vmin=1, vmax=20000,
                       linewidths=0, rasterized=True)
        ax.plot([0, 12], [0, 12], color=TINTA, lw=.8, ls=(0, (5, 3)))
        er = np.sqrt(np.mean((q.xgb.astype(float) - q.obs) ** 2))
        ax.text(.05, .95, f"R² = {num(1 - er * er / var, 3)}\nRMSE = {num(er, 3)}", transform=ax.transAxes, va="top", fontsize=7.5)
        ax.set_title(f"{'abcdef'[i]})  {CENARIOS[c]}", fontsize=7.2)
        ax.set(xlim=(0, 12), ylim=(0, 12), aspect="equal")
        ax.set_xticks(range(0, 13, 3))
        ax.set_yticks(range(0, 13, 3))
    fig.supxlabel("FAO-56 Penman-Monteith ETo (mm day⁻¹)", fontsize=8, color=TINTA2)
    fig.supylabel("XGBoost ETo (mm day⁻¹)", fontsize=8, color=TINTA2)
    cb = fig.colorbar(im, ax=axs, shrink=.6, pad=.02, aspect=28)
    cb.set_label("Records per cell (log scale)")
    cb.outline.set_visible(False)
    salvar(fig, "result_06_scatter")


def erro_clima_mes():
    t = pd.read_csv(DADOS / "erros_grupo.csv")
    cen = [c for c in CENARIOS if c != "T+RH+u2+Rs"]
    fig, axs = plt.subplots(1, 2, figsize=(9.4, 3.9), gridspec_kw=dict(wspace=.3))
    a = t[t.grupo == "clima"].pivot(index="valor", columns="conjunto", values="RMSE").loc[CLIMAS, cen].rename(columns=CURTO)
    b = t[t.grupo == "mes"].pivot(index="valor", columns="conjunto", values="RMSE")[cen].rename(columns=CURTO)
    b = b.loc[sorted(b.index, key=int)].set_axis(MESES)
    for ax, q, tit in zip(axs, (a, b), ("a)  By Köppen climate", "b)  By month")):
        im = mapa_calor(ax, q, SEQ, 2, .2, .9)
        ax.set_title(tit)
    cb = fig.colorbar(im, ax=axs, shrink=.6, pad=.02)
    cb.set_label("RMSE (mm day⁻¹)")
    cb.outline.set_visible(False)
    salvar(fig, "result_07_climate_month_heatmap")


def vento():
    r = pd.read_csv(DADOS / "vento2_blocos.csv")
    s = r.groupby(["conjunto", "modelo", "alvo"])[["n", "sse", "sy", "syy"]].sum()
    r2 = 1 - s.sse / (s.syy - s.sy ** 2 / s.n)
    it = [("XGBoost com vento normal", "ETo real", "Monthly normal wind,\nagainst actual ETo"),
          ("XGBoost corrige PM com u2 = 2", "ETo real", "Corrected PM with 2 m s⁻¹,\nagainst actual ETo"),
          ("XGBoost treinado com u2 = 2", "ETo real", "Trained with 2 m s⁻¹,\nagainst actual ETo"),
          ("XGBoost treinado com u2 = 2", "ETo com u2 = 2", "Trained with 2 m s⁻¹, against\nETo with 2 m s⁻¹ (different target)")][::-1]
    fig, ax = plt.subplots(figsize=(5.6, 2.7))
    y = np.arange(4)
    for c, cor in (("T", LARANJA), ("T+RH", AZUL)):
        v = [r2[(c, m, a)] for m, a, _ in it]
        ax.scatter(v, y, s=52, color=cor, ec="white", lw=1.2, label=CENARIOS[c], zorder=3)
        for a, w in zip(v, y):
            ax.text(a, w + .2, num(a), ha="center", fontsize=7)
    ax.axvline(.9, color=TINTA2, lw=1.2, ls=(0, (5, 3)))
    ax.text(.902, 3.5, "target: 0.90", fontsize=7, color=TINTA2, va="center")
    ax.set_yticks(y, [n for *_, n in it])
    ax.set_xlim(.7, .95)
    ax.set_ylim(-.4, 3.7)
    ax.set_xlabel("R²")
    ax.grid(axis="x")
    eixo_num(ax.xaxis, 2)
    ax.legend(loc="upper center", bbox_to_anchor=(.4, -.2), ncol=2, handletextpad=.3)
    salvar(fig, "result_08_constant_wind")


ROTULOS = {"Tmax": "Tmax", "Tmin": "Tmin", "amplitude": "Temperature range", "Ra": "Ra", "alt": "Elevation", "RH": "RH", "u2": "Wind speed",
           "Rs": "Rs", "DPV": "Vapour pressure deficit", "Rs_Ra": "Rs/Ra", "u2_normal_mes": "Monthly normal wind", "PM": "PM with normal wind",
           "Tmed": "Tmean", "pr": "Rainfall"}


def rotulo(v):
    if v in ROTULOS:
        return ROTULOS[v]
    a, b = v.rsplit("_", 1)
    if b == "media":
        return f"Normal: {ROTULOS[a]}"
    if b == "ampl":
        return f"Normal: {ROTULOS[a]} range"
    if b.startswith("media"):
        return f"{ROTULOS[a]}, {b[5:]}-day mean"
    return f"{ROTULOS[a]}, lag {b[3:]} d"


def importancia():
    t = pd.read_csv(DADOS / "importancia.csv")
    fig, axs = plt.subplots(2, 3, figsize=(9, 4.6))
    for i, (ax, c) in enumerate(zip(axs.flat, CENARIOS)):
        q = t[t.conjunto == c].pivot_table(index="entrada", columns="dobra", values="ganho", fill_value=0)
        q = (100 * q / q.sum()).mean(axis=1).nlargest(7)[::-1]
        ax.barh(range(len(q)), q, .62, color=AZUL)
        for y, v in enumerate(q):
            ax.text(v + 1, y, num(v, 0 if v >= 9.5 else 1), va="center", fontsize=7)
        ax.set_yticks(range(len(q)), [rotulo(v) for v in q.index], fontsize=7)
        ax.set_xlim(0, max(q) * 1.18)
        ax.set_xticks([])
        ax.spines["bottom"].set_visible(False)
        ax.set_title(f"{'abcdef'[i]})  {CENARIOS[c]}", fontsize=8, x=-.35)
    fig.supxlabel("Share of total XGBoost gain (%), top 7 inputs. In e), the model predicts the correction to PM.",
                  fontsize=7.5, color=TINTA2)
    fig.tight_layout()
    salvar(fig, "result_09_importance")


def dados_gerais():
    from comum import ler
    d, e = ler("desenvolvimento")
    v = pd.DataFrame({"Tmax": d.Tmax, "Tmin": d.Tmin, "T range": d.Tmax - d.Tmin, "RH": d.RH, "Wind": d.u2, "Rs": d.Rs, "Ra": d.Ra,
                      "Elevation": e.alt.to_numpy()[d.est], "ETo": d.ETo})
    c = v.corr()
    inf = c.where(np.tril(np.ones(c.shape), -1).astype(bool)).iloc[1:, :-1]
    fig, ax = plt.subplots(figsize=(4.9, 4))
    im = mapa_calor(ax, inf, DIV, 2, -1, 1)
    cb = fig.colorbar(im, ax=ax, shrink=.6, pad=.02)
    cb.set_label("Pearson correlation")
    cb.outline.set_visible(False)
    salvar(fig, "data_01_correlation")

    m = d.ETo.astype(float).groupby([e.clima.to_numpy()[d.est], d.data.dt.month]).mean().unstack().loc[CLIMAS]
    m.columns = MESES
    fig, ax = plt.subplots(figsize=(6.4, 2.9))
    im = mapa_calor(ax, m, SEQ2, 1)
    cb = fig.colorbar(im, ax=ax, shrink=.8, pad=.02)
    cb.set_label("Mean ETo (mm day⁻¹)")
    cb.outline.set_visible(False)
    salvar(fig, "data_02_eto_climate_month")
    d[["est"]].assign(ETo=d.ETo.astype(float)).groupby("est").ETo.agg(["mean", "size"]).round(4).rename(
        index=e.cod_estacao).rename_axis("cod_estacao").to_csv(DADOS / "eto_media_estacao.csv")


def disponibilidade():
    b = pd.read_parquet(DADOS / "treino" / "base.parquet", columns=["cod_estacao", "data"])
    ano = b.data.dt.year
    n = b.groupby(ano).cod_estacao.agg(lambda s: s.nunique())
    fig, ax = plt.subplots(figsize=(6.4, 2.3))
    ax.bar(n.index, n, .78, color=[AZUL if a <= 2015 else LARANJA for a in n.index])
    ax.set_ylabel("Stations with records")
    ax.grid(axis="y")
    ax.set_xlim(1960, 2021)
    ax.legend([plt.Rectangle((0, 0), 1, 1, color=c) for c in (AZUL, LARANJA)], ["Up to 2015", "2016 to 2020 (test only)"],
              loc="upper left", handlelength=1)
    salvar(fig, "data_03_stations_per_year")


TODAS = dict(pm_x_xgb=pm_x_xgb, estruturas=estruturas, intervalos=intervalos, otimizadores=otimizadores, memoria=memoria,
             dispersao=dispersao, erro_clima_mes=erro_clima_mes, vento=vento, importancia=importancia,
             dados_gerais=dados_gerais, disponibilidade=disponibilidade)
if __name__ == "__main__":
    for k in sys.argv[1:] or TODAS:
        TODAS[k]()
