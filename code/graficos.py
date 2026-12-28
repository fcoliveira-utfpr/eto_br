"""Gráficos de resultados. Uso: python code/graficos.py [nome ...] (sem nomes, gera todos)."""
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from estilo import (AGUA, AMARELO, AZUL, CENARIOS, CORES, CURTO, DADOS, DENSIDADE, EIXO, LARANJA, MESES, METODOS, MODELOS, QUENTE,
                    RDBU, TINTA, TINTA2, VERDE, VERMELHO, ZONAS, barra, eixo_num, letra, mapa_calor, num, salvar)
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy.stats import gaussian_kde

META = 0.46
CLIMAS = ["Af", "Am", "Aw", "As", "BSh", "Cfa", "Cfb", "Cwa"]
OTIMIZADOS = ["T", "T+RH+Rs", "T+RH+u2+Rs"]  # cenários com os seis otimizadores
CINCO = [c for c in CENARIOS if c != "T+RH+u2+Rs"]
METRICAS = {"R2": "R²", "RMSE": "RMSE (mm d⁻¹)", "MAPE": "MAPE (%)"}


def previsoes():
    r = pd.read_parquet(DADOS / "treino" / "previsoes.parquet")
    return r.astype({c: "float64" for c in ("obs", "xgb", "pm")})


def clima_estacao():
    e = pd.read_csv(DADOS / "estacoes_regioes.csv", dtype={"cod_estacao": str})
    return e.koppen.replace({"BWh": "BSh", "Cwb": "Cwa"})


def por_estacao():
    """R², RMSE e MAPE de cada estação (100 registros ou mais), cenário e modelo."""
    r = previsoes()
    L = []
    for m in MODELOS:
        q = pd.DataFrame({"conjunto": r.conjunto, "est": r.est, "n": 1, "se": (r[m] - r.obs) ** 2, "ap": (r[m] - r.obs).abs() / r.obs,
                          "y": r.obs, "yy": r.obs ** 2}).groupby(["conjunto", "est"], sort=False).sum().query("n >= 100")
        L.append(pd.DataFrame({"R2": 1 - q.se / (q.yy - q.y ** 2 / q.n), "RMSE": np.sqrt(q.se / q.n), "MAPE": 100 * q.ap / q.n}).assign(modelo=m))
    t = pd.concat(L).reset_index()
    t["clima"] = clima_estacao().to_numpy()[t.est]
    return t


def violino(ax, x, v, cor, rng, lim):
    """Meio-violino à esquerda, caixa no centro, estações à direita, média (quadrado) e mediana (número)."""
    v = np.asarray(v)
    d = v[(v >= lim[0]) & (v <= lim[1])]
    g = np.linspace(d.min(), d.max(), 200)
    k = gaussian_kde(d)(g)
    ax.fill_betweenx(g, x - .1 - .32 * k / k.max(), x - .1, color=cor, ec=TINTA, lw=.5, zorder=3)
    q1, q2, q3 = np.quantile(v, [.25, .5, .75])
    ax.vlines(x, max(q1 - 1.5 * (q3 - q1), v.min()), min(q3 + 1.5 * (q3 - q1), v.max()), color=TINTA, lw=.7, zorder=3)
    ax.bar(x, q3 - q1, .11, q1, color=cor, ec=TINTA, lw=.6, zorder=4)
    ax.hlines(q2, x - .055, x + .055, color=TINTA, lw=1, zorder=5)
    ax.plot(x, v.mean(), "s", ms=2.8, mfc="white", mec=TINTA, mew=.6, zorder=6)
    ax.scatter(x + .1 + .27 * rng.random(len(d)), d, s=1.6, color=cor, alpha=.55, lw=0, zorder=2, rasterized=True)
    return q2


def distribuicoes(t, colunas, grupos, nome, rotulos_col, legenda, larg):
    """Grade métrica x coluna; cada painel compara os `grupos` {chave: (rótulo, cor, filtro)}."""
    rng = np.random.default_rng(1)
    fig, axs = plt.subplots(3, len(colunas), figsize=(larg, 6.6), sharex=True, sharey="row", gridspec_kw=dict(wspace=0, hspace=0))
    n, fora, total = 0, 0, 0
    poucos = len(grupos) < 4
    topo = 1.22 if poucos else 1.36
    for i, (m, rm) in enumerate(METRICAS.items()):
        lim = {"R2": (0, 1), "RMSE": (0, 1.3), "MAPE": (0, 45)}[m]
        for j, (c, fc) in enumerate(colunas.items()):
            ax, q = axs[i, j], t[fc(t)]
            for x, (rot, cor, fg) in enumerate(grupos.values()):
                v = q[fg(q)][m]
                med = violino(ax, x, v, cor, rng, lim)
                fora, total = fora + int(((v < lim[0]) | (v > lim[1])).sum()), total + len(v)
                ax.text(x, lim[1] * (1.12 if poucos else 1.25), num(med, 1 if m == "MAPE" else 2), ha="center", va="center", fontsize=8, fontweight="bold",
                        rotation=0 if len(grupos) < 4 else 90)
            ax.set_ylim(lim[0], lim[1] * topo)
            ax.set_xlim(-.6, len(grupos) - .4)
            ax.set_xticks(range(len(grupos)), [g[0] for g in grupos.values()], rotation=0 if len(grupos) < 4 else 90)
            ax.grid(axis="y")
            letra(ax, n, y=.88 if poucos else .835)
            n += 1
            if i == 0:
                ax.set_title(rotulos_col[c])
        axs[i, 0].set_ylabel(rm)
        axs[i, 0].set_yticks({"R2": [0, .2, .4, .6, .8, 1], "RMSE": [0, .3, .6, .9, 1.2], "MAPE": [0, 10, 20, 30, 40]}[m])
    h = [Patch(fc="#bbbbbb", ec=TINTA, lw=.5), Patch(fc="white", ec=TINTA, lw=.6), Line2D([], [], ls="", marker="s", ms=4, mfc="white", mec=TINTA),
         Line2D([], [], ls="", marker="o", ms=3, color="#888888")]
    fig.legend(h, ["Density", "Interquartile range", "Mean", "Station"], loc="upper center", bbox_to_anchor=(.5, legenda), ncol=4,
               title=f"Bold number: median. Values outside the axis limits: {100 * fora / total:.1f}%", title_fontsize=8.5)
    salvar(fig, nome)


def pm_x_xgb():
    t = por_estacao()
    distribuicoes(t, {c: (lambda q, c=c: q.conjunto == c) for c in CINCO},
                  {m: (r, cor, lambda q, m=m: q.modelo == m) for m, (r, cor) in MODELOS.items()},
                  "result_01_pm_vs_xgboost", {c: CURTO[c] for c in CINCO}, .06, 8)


def climas():
    t = por_estacao().query("modelo == 'xgb'")
    distribuicoes(t, {z: (lambda q, k=k: q.clima.isin(k)) for z, k in ZONAS.items()},
                  {c: (CURTO[c], CORES[c], lambda q, c=c: q.conjunto == c) for c in CINCO},
                  "result_02_climate_distributions", {z: z for z in ZONAS}, -.02, 8)


NOMES = {"PM com normais": "PM with normals", "N0": "National", "N1 Köppen": "National + Köppen", "N2 bioma": "National + biome",
         **{f"N3 k-means {k}": f"National + k-means {k}" for k in (4, 6, 8, 10)}, "N4 normais": "National + normals",
         "N5 normais + correção do PM": "National, corrects PM", "S1 Köppen": "One per Köppen", "S2 bioma": "One per biome",
         **{f"S3 k-means {k}": f"One per k-means {k}" for k in (4, 6, 8, 10)}}


def postos():
    b = pd.read_csv(DADOS / "estrutura_blocos.csv")
    s = b.groupby(["conjunto", "dobra", "estrutura"])[["n", "sse"]].sum()
    p = np.sqrt(s.sse / s.n).unstack("estrutura")[list(NOMES)].rank(axis=1).T
    p = p[[(c, k) for c in CINCO for k in range(5)]].rename(index=NOMES)
    fig, ax = plt.subplots(figsize=(8.4, 5))
    q = p.copy()
    q.columns = [str(k + 1) for _, k in p.columns]
    im = mapa_calor(ax, q, RDBU, 0, 1, 16, fs=7.5)
    for i in range(6):
        ax.axvline(5 * i, color=TINTA, lw=1.4)
    for y in (0, 6, 15, 16):
        ax.axhline(y, color=TINTA, lw=1.4)
    for i, c in enumerate(CINCO):
        ax.plot([5 * i + .3, 5 * i + 4.7], [-.95, -.95], color=TINTA, lw=1, clip_on=False)
        ax.text(5 * i + 2.5, -1.1, CURTO[c], ha="center", va="top", fontweight="bold", fontsize=9.5)
    ax.set_ylim(0, 16)
    ax.set_xlabel("Input scenario and spatial fold", labelpad=20)
    ax.set_ylabel("Model structure")
    cb = barra(fig, im, ax, "Rank (1 = lowest RMSE)", shrink=1, aspect=35)
    cb.ax.invert_yaxis()
    cb.set_ticks([1, 4, 7, 10, 13, 16])
    salvar(fig, "result_03_structure_rank")


def estruturas():
    t = pd.read_csv(DADOS / "estrutura.csv").drop_duplicates(["conjunto", "estrutura"])
    p = t.pivot(index="estrutura", columns="conjunto", values="RMSE").loc[list(NOMES), CINCO].rename(index=NOMES, columns=CURTO)
    fig, ax = plt.subplots(figsize=(5.8, 4.8))
    im = mapa_calor(ax, p, RDBU, 3, -25, 25, 100 * (p / p.loc["PM with normals"] - 1), fs=8.5)
    for i, c in enumerate(p.columns):
        ax.add_patch(plt.Rectangle((i + .04, len(p) - 1 - int(np.argmin(p[c])) + .06), .92, .88, fill=False, ec=TINTA, lw=1.5))
    for y in (6, 15):
        ax.axhline(y, color=TINTA, lw=1.2)
    ax.xaxis.tick_top()
    barra(fig, im, ax, "RMSE difference from PM (%)", shrink=1, aspect=35)
    ax.text(0, -.3, "Values: RMSE (mm d⁻¹), five spatial folds. Outline: lowest RMSE.", fontsize=8.5, color=TINTA2, va="top")
    salvar(fig, "result_04_structure_rmse")


def otimizadores():
    r = pd.read_csv(DADOS / "otimizacao.csv").query("busca == 'v1'")
    padrao = pd.read_csv(DADOS / "otimizacao_finais.csv").query("busca == 'v1'").groupby("conjunto").rmse_padrao.first()
    fig, axs = plt.subplots(2, 3, figsize=(11, 5.6), gridspec_kw=dict(hspace=.42, wspace=.3))
    for j, c in enumerate(OTIMIZADOS):
        s, ax, ax2 = r[r.conjunto == c], axs[0, j], axs[1, j]
        for m, (rot, cor) in METODOS.items():
            if m == "grade":  # a ordem da grade não é uma busca
                continue
            g = s[s.metodo == m].groupby("avaliacoes").rmse.mean()
            ax.plot(g.index, g, color=cor, lw=2, label=rot, zorder=5 if m == "WOA-CSO" else 3)
        fim = s[s.avaliacoes == 600]
        for x, (m, (_, cor)) in enumerate(METODOS.items()):
            v = fim[fim.metodo == m].rmse
            if len(v) > 1:
                q1, q2, q3 = v.quantile([.25, .5, .75])
                ax2.vlines(x, v.min(), v.max(), color=TINTA, lw=.7)
                ax2.bar(x, q3 - q1, .42, q1, color=cor, ec=TINTA, lw=.7, alpha=.85)
                ax2.hlines(q2, x - .21, x + .21, color=TINTA, lw=1.2)
            ax2.scatter(np.full(len(v), x), v, s=13, color=cor, ec=TINTA, lw=.4, zorder=4)
            ax2.plot(x, v.mean(), "s", ms=4.5, mfc="white", mec=TINTA, mew=.8, zorder=5)
        ax.set_title(CENARIOS[c])
        ax.set(xlabel="Evaluations", ylabel="Best RMSE so far (mm d⁻¹)", xlim=(0, 610))
        ax2.set_xticks(range(len(METODOS)), [a for a, _ in METODOS.values()], rotation=30, ha="right")
        ax2.set_ylabel("Final RMSE (mm d⁻¹)")
        ax2.text(.97, .95, f"Default XGBoost: {num(padrao[c], 4)}", transform=ax2.transAxes, ha="right", va="top", fontsize=8.5)
        lo, hi = fim.rmse.min(), fim.rmse.max()
        ax2.set_ylim(lo - .08 * (hi - lo), hi + .22 * (hi - lo))
        for k, a in enumerate((ax, ax2)):
            a.grid(axis="y")
            a.locator_params(axis="y", nbins=6, steps=[1, 2, 5, 10])
            eixo_num(a.yaxis, 4)
            letra(a, 3 * k + j, x=.03 if k else .12)
    axs[0, 2].legend(loc="upper right", fontsize=8, labelspacing=.25)
    salvar(fig, "result_05_optimizers")


def transferencia_otimizadores():
    """Ganho de cada otimizador sobre o XGBoost sem ajuste nas três validações (buscas v1), com IC de 95%."""
    t = pd.read_csv(DADOS / "transferencia.csv")
    t = t[~t.memoria.astype(bool)]
    q = {"espacial": ("New sites", AZUL), "temporal": ("New years", AMARELO), "espaço-temporal": ("New sites and years", VERDE)}
    fig, axs = plt.subplots(1, 3, figsize=(11, 3.2), gridspec_kw=dict(wspace=.2))
    for i, (ax, c) in enumerate(zip(axs, OTIMIZADOS)):
        ax.axhline(0, color=TINTA, lw=.9, ls=(0, (5, 3)))
        for j, (k, (_, cor)) in enumerate(q.items()):
            s = t[(t.conjunto == c) & (t.esquema == k)].set_index("metodo").loc[list(METODOS)]
            ax.errorbar(np.arange(len(METODOS)) + (j - 1) * .24, s.ganho_pct, yerr=[s.ganho_pct - s.ic_inf, s.ic_sup - s.ganho_pct], fmt="osD"[j],
                        ms=5, color=cor, mec=TINTA, mew=.5, ecolor=cor, elinewidth=1.6, capsize=2.5, zorder=3)
        ax.set_title(CENARIOS[c])
        ax.set_xticks(range(len(METODOS)), [a for a, _ in METODOS.values()], rotation=30, ha="right")
        ax.grid(axis="y")
        ax.margins(y=.12)
        eixo_num(ax.yaxis, 1 if i == 0 else 0)
        letra(ax, i)
    axs[0].set_ylabel("RMSE reduction (%)")
    fig.legend([Line2D([], [], marker="osD"[j], ls="", color=c, mec=TINTA, mew=.5) for j, (_, c) in enumerate(q.values())], [n for n, _ in q.values()],
               loc="upper center", ncol=3, bbox_to_anchor=(.5, 1.08))
    salvar(fig, "result_16_optimizer_transfer")


def taylor():
    r = previsoes()
    r["clima"] = clima_estacao().to_numpy()[r.est]
    fig = plt.figure(figsize=(8, 7.6))
    for i, (z, k) in enumerate(ZONAS.items()):
        ax = fig.add_subplot(2, 2, i + 1, projection="polar")
        ax.set_thetamax(90)
        ax.set_rlim(0, 1.25)
        ax.set_rgrids([.25, .5, .75, 1, 1.25], ["", "0.5", "", "1.0", ""], fontsize=8.5)
        cc = [0, .2, .4, .6, .7, .8, .9, .95, .99, 1]
        ax.set_thetagrids(np.degrees(np.arccos(cc)), [f"{c:g}" for c in cc], color="#2a50a5", fontsize=8.5)
        ax.grid(color="#d5d5d5", lw=.5, ls=(0, (1, 2)))
        a = np.linspace(0, np.pi, 300)
        for e in (.25, .5, .75, 1):
            x, y = 1 + e * np.cos(a), e * np.sin(a)
            ok = (x >= 0) & (np.hypot(x, y) <= 1.25)
            ax.plot(np.arctan2(y, x)[ok], np.hypot(x, y)[ok], color="#c04fc0", lw=.7, ls=(0, (4, 3)))
            t = np.radians(125)
            px, py = 1 + e * np.cos(t), e * np.sin(t)
            if np.hypot(px, py) < 1.2:
                ax.text(np.arctan2(py, px), np.hypot(px, py), f"{e:g}", color="#c04fc0", fontsize=8, ha="center", va="center",
                        bbox=dict(fc="white", ec="none", pad=.6))
        q = r[r.clima.isin(k)]
        for c in CENARIOS:
            s = q[q.conjunto == c]
            for m, mk, tam in (("pm", "^", 46), ("xgb", "*", 105)):
                if c == "T+RH+u2+Rs" and m == "pm":
                    continue
                ax.scatter(np.arccos(np.corrcoef(s.obs, s[m])[0, 1]), s[m].std() / s.obs.std(), marker=mk, s=tam, color=CORES[c], ec=TINTA, lw=.5,
                           zorder=5, clip_on=False)
        ax.plot(0, 1, "o", ms=7, color=TINTA, clip_on=False, zorder=4)
        ax.set_title(f"({'abcd'[i]}) {z}", y=1.07)
        ax.text(np.pi / 4, 1.42, "Correlation", rotation=-45, color="#2a50a5", ha="center", va="center", fontweight="bold")
        ax.set_xlabel("Normalized standard deviation", labelpad=8)
    h = [Line2D([], [], ls="", marker="s", ms=7, color=CORES[c], mec=TINTA, mew=.4) for c in CENARIOS]
    h += [Line2D([], [], ls="", marker=k, ms=s, color="#999999", mec=TINTA, mew=.5) for k, s in (("^", 7), ("*", 10))]
    h += [Line2D([], [], ls="", marker="o", ms=6, color=TINTA), Line2D([], [], color="#c04fc0", lw=.9, ls=(0, (4, 3)))]
    fig.legend(h, [*CURTO.values(), "PM", "XGBoost", "Reference (FAO-56 PM)", "Normalized centred RMSE"], loc="lower center", ncol=5, bbox_to_anchor=(.5, -.03))
    fig.subplots_adjust(hspace=.3, wspace=.16)
    salvar(fig, "result_06_taylor")


def dispersao():
    r = previsoes()
    fig, axs = plt.subplots(2, 3, figsize=(8, 5.3), sharex=True, sharey=True, layout="constrained")
    for i, (ax, c) in enumerate(zip(axs.flat, CENARIOS)):
        q = r[r.conjunto == c]
        h, x, y = np.histogram2d(q.obs, q.xgb, bins=130, range=((0, 12), (0, 12)))
        im = ax.pcolormesh(x, y, np.ma.masked_equal(h.T / h.max(), 0), cmap=DENSIDADE, norm="log", rasterized=True)
        im.set_clim(1e-3, 1)
        a, b = np.polyfit(q.obs, q.xgb, 1)
        ax.plot([0, 12], [0, 12], color=TINTA, lw=1, ls=(0, (5, 3)))
        ax.plot([0, 12], [b, b + 12 * a], color=VERMELHO, lw=1.2)
        e = q.xgb - q.obs
        kge = 1 - np.sqrt((np.corrcoef(q.obs, q.xgb)[0, 1] - 1) ** 2 + (q.xgb.std() / q.obs.std() - 1) ** 2 + (q.xgb.mean() / q.obs.mean() - 1) ** 2)
        ax.text(.04, .96, f"R² = {num(1 - (e ** 2).sum() / ((q.obs - q.obs.mean()) ** 2).sum(), 3)}\nRMSE = {num(np.sqrt((e ** 2).mean()), 3)} mm d⁻¹\n"
                f"PBias = {num(100 * e.sum() / q.obs.sum(), 2)}%\nKGE = {num(kge, 3)}\nn = {len(q):,}", transform=ax.transAxes, va="top", fontsize=8, linespacing=1.15)
        ax.set_title(f"({'abcdef'[i]}) {CURTO[c]}")
        ax.set(xlim=(0, 12), ylim=(0, 12), aspect="equal", xticks=range(0, 13, 3), yticks=range(0, 13, 3))
    fig.supxlabel("FAO-56 Penman-Monteith ETo (mm d⁻¹)", fontsize=9.5, fontweight="bold")
    fig.supylabel("XGBoost ETo (mm d⁻¹)", fontsize=9.5, fontweight="bold")
    barra(fig, im, axs, "Relative density (log scale)", shrink=.9, aspect=35)
    salvar(fig, "result_07_density_scatter")


def series():
    s = pd.read_parquet(DADOS / "treino" / "series.parquet")
    n = pd.read_csv(DADOS / "estacoes_regioes.csv", dtype={"cod_estacao": str}).set_index("cod_estacao").uf
    fig, axs = plt.subplots(6, 1, figsize=(8, 8.6), sharex=True, gridspec_kw=dict(hspace=.12))
    for i, (ax, (cod, q)) in enumerate(zip(axs, sorted(s.groupby("cod_estacao"), key=lambda g: CLIMAS.index(g[1].clima.iloc[0])))):
        q = q.set_index("data").sort_index()
        g = q[["obs", "pm", "xgb"]].astype(float).reindex(pd.date_range("2012-01-01", "2014-12-31"))
        ax.plot(g.index, g.obs, "o", ms=2.2, mfc="none", mec="#8a8a8a", mew=.45, zorder=2)
        ax.plot(g.index, g.pm, color="#3b5bd0", lw=.7, zorder=3, alpha=.85)
        ax.plot(g.index, g.xgb, color=VERMELHO, lw=.8, zorder=4)
        ax.text(.006, .94, f"({'abcdef'[i]}) {q.clima.iloc[0]}, station {cod} ({n[cod]})", transform=ax.transAxes, va="top", fontweight="bold", fontsize=8.5)
        for m, cor, y in (("xgb", VERMELHO, .95), ("pm", "#3b5bd0", .8)):
            e = g[m] - g.obs
            ax.text(.995, y, f"R² = {num(1 - (e ** 2).sum() / ((g.obs - g.obs.mean()) ** 2).sum(), 3)};  RMSE = {num(np.sqrt((e ** 2).mean()), 3)}",
                    transform=ax.transAxes, ha="right", va="top", color=cor, fontweight="bold", fontsize=8.5)
        ax.set_ylim(0, 1.42 * g.max().max())
        ax.set_xlim(pd.Timestamp("2011-12-25"), pd.Timestamp("2015-01-06"))
        ax.locator_params(axis="y", nbins=5)
    fig.supylabel("ETo (mm d⁻¹)", fontsize=9.5, fontweight="bold", x=.065)
    h = [Line2D([], [], ls="", marker="o", ms=4, mfc="none", mec="#8a8a8a"), Line2D([], [], color="#3b5bd0", lw=1.5), Line2D([], [], color=VERMELHO, lw=1.5)]
    fig.legend(h, ["FAO-56 PM, all variables", "PM, T + RH only", "XGBoost, T + RH only"], loc="upper center", ncol=3, bbox_to_anchor=(.5, .915))
    salvar(fig, "result_08_daily_series")


ROTULOS = {"amplitude": "T range", "alt": "Elevation", "u2": "u₂", "DPV": "VPD", "Rs_Ra": "Rs/Ra", "u2_normal_mes": "u₂ normal (month)",
           "PM": "PM estimate", "Tmed": "Tmean", "pr": "Rainfall"}


def rotulo(v):
    if v in ROTULOS or "_" not in v:
        return ROTULOS.get(v, v)
    a, b = v.rsplit("_", 1)
    a = ROTULOS.get(a, a)
    return {"media": f"{a} normal", "ampl": f"{a} normal range"}.get(b) or (f"{a}, {b[5:]}-day mean" if b.startswith("media") else f"{a}, lag {b[3:]} d")


def shap():
    t = pd.read_parquet(DADOS / "treino" / "shap.parquet")
    fig, axs = plt.subplots(2, 3, figsize=(11, 6.6), gridspec_kw=dict(wspace=.85, hspace=.26))
    for i, (ax, c) in enumerate(zip(axs.flat, CENARIOS)):
        q = t[t.conjunto == c]
        m = q["shap"].abs().groupby(q.entrada).mean()
        top = m.nlargest(10).index[::-1]
        lim = 1.05 * q[q.entrada.isin(top)]["shap"].abs().quantile(.9995)
        for y, v in enumerate(top):
            ax.barh(y, 2 * lim * .62 * m[v] / m.max(), .78, -lim, color="#dcdcdc", zorder=1)
            s = q[q.entrada == v]
            b = np.digitize(s["shap"], np.linspace(-lim, lim, 90))
            n = s.groupby(b)["shap"].transform("size")
            k = s.groupby(b).cumcount()
            ax.scatter(s["shap"], y + .36 * (k - (n - 1) / 2) / n.max(), c=s.valor, cmap="viridis", s=2.2, lw=0, zorder=3, rasterized=True, vmin=0, vmax=1)
            p = 100 * m[v] / m.sum()
            ax.text(lim * 1.04, y, f"{p:.0f}%" if p >= .5 else "<1%", va="center", fontsize=7.5)
        ax.axvline(0, color=TINTA2, lw=.7, zorder=2)
        ax.set_yticks(range(len(top)), [rotulo(v) for v in top], fontsize=8)
        ax.set(xlim=(-lim, lim), ylim=(-.6, len(top) - .4))
        ax.set_title(f"({'abcdef'[i]}) {CURTO[c]}")
    fig.supxlabel("SHAP value (mm d⁻¹). Grey bars and percentages: share of mean absolute SHAP. In (e), the output is the correction to PM.",
                  fontsize=9, y=.035)
    im = plt.cm.ScalarMappable(cmap="viridis")
    cb = barra(fig, im, axs, "Input value", shrink=.8, aspect=40, pad=.05)
    cb.set_ticks([0, 1], labels=["Low", "High"])
    salvar(fig, "result_09_shap")


def memoria():
    b = pd.read_csv(DADOS / "memoria_blocos.csv")
    s = b.groupby(["conjunto", "entrada"])[["n", "sse"]].sum()
    rm = np.sqrt(s.sse / s.n).unstack()
    cen = CINCO[:3]
    fig, ax = plt.subplots(figsize=(5.6, 3.1))
    for i, (e, cor, rot) in enumerate((("sem memória", "#b9b9b9", "Same day only"), ("passado", AZUL, "+ previous days"),
                                       ("passado e futuro", VERDE, "+ previous and following days"))):
        v = rm.loc[cen, e]
        x = np.arange(3) + (i - 1) * .25
        ax.bar(x, v, .23, color=cor, ec=TINTA, lw=.6, label=rot)
        for a, w in zip(x, v):
            ax.text(a, w - .015, num(w, 3), ha="center", va="top", fontsize=8, fontweight="bold")
    ax.axhline(META, color=VERMELHO, lw=1.2, ls=(0, (5, 3)))
    ax.text(2.43, META + .01, "R² = 0.90", fontsize=8.5, color=VERMELHO, fontweight="bold")
    ax.set_xticks(range(3), [CURTO[c] for c in cen])
    ax.set(ylabel="RMSE (mm d⁻¹)", xlim=(-.5, 2.85), ylim=(0, .8))
    eixo_num(ax.yaxis)
    ax.legend(loc="upper right", ncol=1)
    salvar(fig, "result_10_previous_days")


def erro_clima_mes():
    t = pd.read_csv(DADOS / "erros_grupo.csv")
    fig, axs = plt.subplots(1, 2, figsize=(9, 4), gridspec_kw=dict(wspace=.2))
    a = t[t.grupo == "clima"].pivot(index="valor", columns="conjunto", values="RMSE").loc[CLIMAS, CINCO].rename(columns=CURTO)
    b = t[t.grupo == "mes"].pivot(index="valor", columns="conjunto", values="RMSE")[CINCO].rename(columns=CURTO)
    b = b.loc[sorted(b.index, key=int)].set_axis(MESES)
    for i, (ax, q, tit) in enumerate(zip(axs, (a, b), ("Köppen climate", "Month"))):
        im = mapa_calor(ax, q, RDBU, 2, .15, .85, fs=8.5)
        ax.set_title(f"({'ab'[i]}) {tit}")
    barra(fig, im, axs, "RMSE (mm d⁻¹)", shrink=1, aspect=35)
    salvar(fig, "result_11_climate_month_heatmap")


def vento():
    r = pd.read_csv(DADOS / "vento2_blocos.csv")
    s = r.groupby(["conjunto", "modelo", "alvo"])[["n", "sse", "sy", "syy"]].sum()
    r2 = 1 - s.sse / (s.syy - s.sy ** 2 / s.n)
    it = [("XGBoost com vento normal", "ETo real", "Monthly normal wind"), ("XGBoost corrige PM com u2 = 2", "ETo real", "PM at 2 m s⁻¹,\ncorrected"),
          ("XGBoost treinado com u2 = 2", "ETo real", "Trained at\n2 m s⁻¹"), ("XGBoost treinado com u2 = 2", "ETo com u2 = 2", "Trained at\n2 m s⁻¹")]
    fig, ax = plt.subplots(figsize=(6, 3.1))
    ax.axvspan(2.5, 3.5, color="#fff1df", zorder=0)
    for i, c in enumerate(("T", "T+RH")):
        for x, (m, a, _) in enumerate(it):
            v = r2[(c, m, a)]
            ax.bar(x + (i - .5) * .34, v, .32, color=CORES[c], ec=TINTA, lw=.6, label=CENARIOS[c] if x == 0 else None)
            ax.text(x + (i - .5) * .34, v - .05, num(v, 3), ha="center", va="top", fontsize=8, fontweight="bold")
    ax.axhline(.9, color=TINTA, lw=1, ls=(0, (5, 3)))
    ax.set_xticks(range(4), [n for *_, n in it])
    ax.text(1, 1.1, "Against actual ETo", ha="center", va="center", fontweight="bold")
    ax.text(3, 1.1, "Against ETo\nat 2 m s⁻¹", ha="center", va="center", fontweight="bold")
    ax.set(ylabel="R²", yticks=[0, .2, .4, .6, .8, 1], ylim=(0, 1.22), xlim=(-.5, 3.5))
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -.2), ncol=2)
    salvar(fig, "result_12_constant_wind")


def intervalos():
    t = pd.read_csv(DADOS / "estrutura.csv").query("base == 'PM com normais'")
    q = {"N0": "#b9b9b9", "S1 Köppen": VERMELHO, "N3 k-means 10": AMARELO, "N4 normais": VERDE, "N5 normais + correção do PM": AZUL}
    fig, axs = plt.subplots(1, 5, figsize=(8.8, 2.3), sharey=True, sharex=True, gridspec_kw=dict(wspace=0))
    for i, (ax, c) in enumerate(zip(axs, CINCO)):
        s = t[t.conjunto == c].set_index("estrutura").loc[list(q)[::-1]]
        y = np.arange(len(s))
        ax.axvline(0, color=TINTA, lw=1, ls=(0, (5, 3)))
        ax.errorbar(s.dif, y, xerr=[s.dif - s.ic_inf, s.ic_sup - s.dif], fmt="none", ecolor=TINTA, elinewidth=1, capsize=2.5)
        ax.scatter(s.dif, y, s=36, color=list(q.values())[::-1], ec=TINTA, lw=.6, zorder=3)
        ax.set_title(f"({'abcde'[i]}) {CURTO[c]}")
        ax.set_yticks(y, [NOMES[k] for k in s.index])
        ax.set(ylim=(-.6, len(s) - .4), xlim=(-.145, .095), xticks=(-.1, -.05, 0, .05))
        ax.set_xticklabels(["−0.10", "", "0", "0.05"])
        ax.grid(axis="x")
    fig.supxlabel("RMSE difference from PM with normals (mm d⁻¹), 95% interval; negative: better than PM", fontsize=9.5, fontweight="bold", y=-.08)
    salvar(fig, "result_13_structure_intervals")


def validacao():
    """Compara as validações espacial, temporal e espaço-temporal, com a PM como referência."""
    t = pd.read_csv(DADOS / "validacao_cruzada.csv")
    q = {"espacial": ("Spatial (new sites)", AZUL), "temporal": ("Temporal (new years)", AMARELO), "espaço-temporal": ("Spatiotemporal (both)", VERDE)}
    fig, axs = plt.subplots(1, 2, figsize=(8.6, 3.1), gridspec_kw=dict(wspace=.2))
    x = np.arange(len(CENARIOS))
    for i, (k, (_, cor)) in enumerate(q.items()):
        s, xi = t[t.esquema == k].set_index("conjunto").loc[list(CENARIOS)], x + (i - 1) * .27
        axs[0].bar(xi, s.RMSE, .25, color=cor, ec=TINTA, lw=.5, yerr=[s.RMSE - s.ic_inf, s.ic_sup - s.RMSE], error_kw=dict(lw=.9, capsize=2))
        axs[1].bar(xi, s.R2, .25, color=cor, ec=TINTA, lw=.5)
        for ax, v in zip(axs, (s.RMSE_PM, s.R2_PM)):
            ax.hlines(v, xi - .125, xi + .125, color=VERMELHO, lw=2, zorder=4)
    axs[1].axhline(.9, color=TINTA, lw=.9, ls=(0, (5, 3)))
    axs[0].set(ylabel=METRICAS["RMSE"], ylim=(0, .95))
    axs[1].set(ylabel=METRICAS["R2"], ylim=(0, 1.08))
    for i, ax in enumerate(axs):
        ax.set_xticks(x, [CURTO[c].replace(" + RH + ", " + RH\n+ ") for c in CENARIOS])
        ax.grid(axis="y")
        letra(ax, i, x=.015)
    h = [Patch(fc=c, ec=TINTA, lw=.5) for _, c in q.values()] + [Line2D([], [], color=VERMELHO, lw=2), Line2D([], [], color=TINTA, lw=.9, ls=(0, (5, 3)))]
    fig.legend(h, [n for n, _ in q.values()] + ["PM with normals", "Goal: R² = 0.90"], loc="upper center", ncol=5, bbox_to_anchor=(.5, 1.0), handlelength=1.4, columnspacing=1.4)
    salvar(fig, "result_14_cross_validation")


def teste_final():
    """Erro nos testes reservados: modelo final, XGBoost sem ajuste e PM com normais."""
    t = pd.read_csv(DADOS / "teste_final.csv")
    q = {"pm": ("PM with normals", AZUL), "padrao": ("Untuned XGBoost", AMARELO), "final": ("Final XGBoost", VERMELHO)}
    nomes = {"teste_espacial": "New sites, up to 2015", "teste_temporal": "New years, 2016–2020", "teste_final": "New sites and years"}
    fig, axs = plt.subplots(1, 3, figsize=(11, 3.1), sharey=True, gridspec_kw=dict(wspace=.06))
    for i, (ax, (k, nome)) in enumerate(zip(axs, nomes.items())):
        for j, (m, (_, cor)) in enumerate(q.items()):
            s = t[(t.teste == k) & (t.modelo == m)].set_index("conjunto").loc[CINCO]
            ax.bar(np.arange(5) + (j - 1) * .27, s.RMSE, .25, color=cor, ec=TINTA, lw=.5, yerr=[s.RMSE - s.RMSE_inf, s.RMSE_sup - s.RMSE], error_kw=dict(lw=.9, capsize=2))
            if m == "final":
                for x, (v, r2) in enumerate(zip(s.RMSE_sup, s.R2_meta)):
                    ax.text(x + .27, v + .015, num(r2), ha="center", va="bottom", fontsize=7.5)
        ax.set_title(nome)
        ax.set_xticks(range(5), [CURTO[c].replace(" + RH + ", " + RH\n+ ") for c in CINCO])
        ax.set_ylim(0, 1.02)
        ax.grid(axis="y")
        letra(ax, i)
    axs[0].set_ylabel(METRICAS["RMSE"])
    fig.legend([Patch(fc=c, ec=TINTA, lw=.5) for _, c in q.values()], [n for n, _ in q.values()], loc="upper center", ncol=3, bbox_to_anchor=(.5, 1.09), handlelength=1.4)
    salvar(fig, "result_17_final_test")


def eto_projeto():
    """Erro da ETo de projeto (P80 da maior média decendial do ano) nas estações."""
    t = pd.read_csv(DADOS / "eto_projeto_estacoes.csv")
    q = {"pm": ("PM with normals", AZUL), "xgb": ("XGBoost", VERMELHO), "xgb_corrigido": ("XGBoost with peak correction", VERDE)}
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(8.8, 3.3), gridspec_kw=dict(width_ratios=(2, 1), wspace=.2))
    ax.axhspan(-10, 10, color="#f0f0f0", zorder=0)
    ax.axhline(0, color=TINTA, lw=.9, ls=(0, (5, 3)))
    for i, (k, (_, cor)) in enumerate(q.items()):
        v = [((s[k] / s.obs - 1) * 100).to_numpy() for s in (t[t.conjunto == c] for c in CINCO)]
        b = ax.boxplot(v, positions=np.arange(5) + (i - 1) * .27, widths=.22, whis=(5, 95), showfliers=False, patch_artist=True,
                       showmeans=True, medianprops=dict(color=TINTA, lw=1), meanprops=dict(marker="D", ms=3.5, mfc="white", mec=TINTA, mew=.7))
        for c in b["boxes"]:
            c.set(facecolor=cor, edgecolor=TINTA, lw=.6)
        for c in b["whiskers"] + b["caps"]:
            c.set(color=TINTA, lw=.7)
    ax.set_xticks(range(5), [CURTO[c] for c in CINCO])
    ax.set(ylabel="Error in P80 design ETo (%)", xlabel="Input scenario", xlim=(-.5, 4.5))
    eixo_num(ax.yaxis, 0)
    s = t[t.conjunto == "T"]
    for k in ("xgb", "xgb_corrigido"):
        bx.scatter(s.obs, s[k], s=11, color=q[k][1], ec="white", lw=.3, alpha=.85, zorder=3)
    lim = (3.8, 9.3)
    bx.plot(lim, lim, color=TINTA, lw=.9, ls=(0, (5, 3)))
    bx.set(xlim=lim, ylim=lim, xlabel="Reference P80 (mm d⁻¹)", ylabel="Estimated P80 (mm d⁻¹)")
    bx.set_aspect("equal")
    letra(ax, 0, x=.015)
    letra(bx, 1, y=.97)
    bx.text(.97, .04, "Scenario T", transform=bx.transAxes, ha="right", va="bottom")
    fig.legend([Patch(fc=c, ec=TINTA, lw=.5) for _, c in q.values()], [n for n, _ in q.values()], loc="upper center", ncol=3, bbox_to_anchor=(.5, 1.0), handlelength=1.4)
    salvar(fig, "result_15_design_eto")


def dados_gerais():
    from comum import ler
    d, e = ler("desenvolvimento")
    v = pd.DataFrame({"Tmax": d.Tmax, "Tmin": d.Tmin, "T range": d.Tmax - d.Tmin, "RH": d.RH, "u₂": d.u2, "Rs": d.Rs, "Ra": d.Ra,
                      "Elevation": e.alt.to_numpy()[d.est], "ETo": d.ETo})
    c = v.corr()
    fig, ax = plt.subplots(figsize=(5, 4))
    im = mapa_calor(ax, c.where(np.tril(np.ones(c.shape), -1).astype(bool)).iloc[1:, :-1], RDBU, 2, -1, 1, fs=8.5)
    barra(fig, im, ax, "Pearson correlation", shrink=1, aspect=30)
    salvar(fig, "data_01_correlation")
    m = d.ETo.astype(float).groupby([e.clima.to_numpy()[d.est], d.data.dt.month]).mean().unstack().loc[CLIMAS]
    m.columns = MESES
    fig, ax = plt.subplots(figsize=(6.8, 3))
    im = mapa_calor(ax, m, QUENTE, 1, 1, 6.5, fs=8.5)
    barra(fig, im, ax, "Mean ETo (mm d⁻¹)", shrink=1, aspect=25)
    salvar(fig, "data_02_eto_climate_month")
    d[["est"]].assign(ETo=d.ETo.astype(float)).groupby("est").ETo.agg(["mean", "size"]).round(4).rename(
        index=e.cod_estacao).rename_axis("cod_estacao").to_csv(DADOS / "eto_media_estacao.csv")


def disponibilidade():
    b = pd.read_parquet(DADOS / "treino" / "base.parquet", columns=["cod_estacao", "data"])
    n = b.groupby(b.data.dt.year).cod_estacao.nunique()
    fig, ax = plt.subplots(figsize=(6.4, 2.6))
    ax.bar(n.index, n, .8, color=["#a3a3a3" if a <= 2015 else VERMELHO for a in n.index], ec=TINTA, lw=.4)
    ax.set(xlabel="Year", ylabel="Number of stations", xlim=(1960, 2021), ylim=(0, 740))
    ax.legend([Patch(fc="#a3a3a3", ec=TINTA, lw=.4), Patch(fc=VERMELHO, ec=TINTA, lw=.4)], ["Up to 2015", "2016 to 2020 (test only)"], loc="upper left", handlelength=1)
    salvar(fig, "data_03_stations_per_year")


TODAS = dict(pm_x_xgb=pm_x_xgb, climas=climas, postos=postos, estruturas=estruturas, otimizadores=otimizadores, transferencia_otimizadores=transferencia_otimizadores, taylor=taylor,
             dispersao=dispersao, series=series, shap=shap, memoria=memoria, erro_clima_mes=erro_clima_mes, vento=vento,
             intervalos=intervalos, validacao=validacao, teste_final=teste_final, eto_projeto=eto_projeto, dados_gerais=dados_gerais, disponibilidade=disponibilidade)
if __name__ == "__main__":
    for k in sys.argv[1:] or TODAS:
        TODAS[k]()
