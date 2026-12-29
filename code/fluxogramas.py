"""Fluxogramas da metodologia. Uso: python code/fluxogramas.py"""
import matplotlib.pyplot as plt
from estilo import MARINHO, OLIVA, PETROLEO, TINTA, salvar
from matplotlib.patches import FancyBboxPatch, Polygon, Rectangle

LAR, ROXO = "#d9560b", "#6d56a5"
CLARO = {MARINHO: "#e9f1fb", PETROLEO: "#e4f3f3", LAR: "#fdeadd", OLIVA: "#eef3e2", ROXO: "#efebf8"}


class Quadro:
    def __init__(self, larg, alt):
        self.fig, self.ax = plt.subplots(figsize=(larg, alt))
        self.ax.set(xlim=(0, larg), ylim=(0, alt))
        self.ax.axis("off")
        self.fig.subplots_adjust(0, 0, 1, 1)

    def _ret(self, x0, y0, l, a, r=.05, **k):
        self.ax.add_patch(FancyBboxPatch((x0, y0), l, a, boxstyle=f"round,pad=0,rounding_size={r}", **k))

    def secao(self, y0, y1, titulo, cor, larg):
        """Painel numerado com faixa de título."""
        self._ret(.08, y0, larg - .16, y1 - y0, fc="white", ec=cor, lw=1.2, zorder=0)
        self._ret(.08, y1 - .3, larg - .16, .3, fc=cor, ec=cor, lw=1.2, zorder=1)
        self.ax.text(.22, y1 - .155, titulo, color="white", fontweight="bold", fontsize=11, va="center", zorder=2)

    def caixa(self, x, y, l, a, titulo, texto="", cor=MARINHO, cheia=False):
        self._ret(x - l / 2, y - a / 2, l, a, fc=cor if cheia else CLARO[cor], ec=cor, lw=.9, zorder=3)
        n = texto.count("\n") + 1 if texto else 0
        dy = .067 * n
        self.ax.text(x, y + dy, titulo, ha="center", va="center", fontsize=9, fontweight="bold", color="white" if cheia else cor, zorder=4)
        if texto:
            self.ax.text(x, y + dy - .085, texto, ha="center", va="top", fontsize=8, color=TINTA, linespacing=1.15, zorder=4)

    def decisao(self, x, y, l, a, texto, cor=MARINHO):
        self.ax.add_patch(Polygon([(x, y + a / 2), (x + l / 2, y), (x, y - a / 2), (x - l / 2, y)], closed=True, fc="white", ec=cor, lw=1, zorder=3))
        self.ax.text(x, y, texto, ha="center", va="center", fontsize=8, zorder=4, linespacing=1.1)

    def seta(self, *p, cor=TINTA, rotulo="", pos=None):
        if len(p) > 2:
            self.ax.plot(*zip(*p[:-1]), color=cor, lw=1, zorder=2)
        self.ax.annotate("", p[-1], p[-2], arrowprops=dict(arrowstyle="-|>", color=cor, lw=1, shrinkA=0, shrinkB=0, mutation_scale=9), zorder=2)
        if rotulo:
            self.ax.text(*pos, rotulo, fontsize=8, color=cor, ha="center", va="center", zorder=5, fontweight="bold")


def coluna(q, x, titulo, cor, passos, decisao, final):
    """Coluna de um otimizador, com retorno ao segundo passo enquanto não parar."""
    q.ax.add_patch(Rectangle((x - 1.23, 3.0), 2.46, 3.5, fc="none", ec=cor, lw=1, ls=(0, (4, 2)), zorder=1))
    q.ax.text(x, 6.34, titulo, ha="center", va="center", color=cor, fontweight="bold", fontsize=9.5)
    y = 6.14
    ys = []
    for t in passos:
        a = .26 if "\n" not in t else .4
        y -= a / 2
        q._ret(x - .97, y - a / 2, 1.94, a, fc=CLARO[cor], ec=cor, lw=.8, zorder=3)
        q.ax.text(x, y, t, ha="center", va="center", fontsize=8, zorder=4, linespacing=1.05)
        ys.append((y, a))
        y -= a / 2 + .19
    for (a, h), (b, k) in zip(ys, ys[1:]):
        q.seta((x, a - h / 2), (x, b + k / 2), cor=cor)
    yd = 3.78
    q.seta((x, ys[-1][0] - ys[-1][1] / 2), (x, yd + .24), cor=cor)
    q.decisao(x, yd, 1.5, .48, decisao, cor)
    q.seta((x - .75, yd), (x - 1.13, yd), (x - 1.13, ys[1][0]), (x - .97, ys[1][0]), cor=cor, rotulo="No", pos=(x - .92, yd + .1))
    q.caixa(x, 3.22, 1.94, .28, final, cor=cor, cheia=True)
    q.seta((x, yd - .24), (x, 3.36), cor=cor, rotulo="Yes", pos=(x + .2, yd - .31))


def metodologia():
    q = Quadro(8, 11.2)
    q.secao(9.02, 11.12, "1. Data and preparation", MARINHO, 8)
    q.caixa(1.4, 10.32, 2.3, .82, "INMET stations (1961–2020)", "Tmax, Tmin, RH, Rs, u₂\nonly fully observed days")
    q.caixa(4.0, 10.32, 2.3, .82, "Climate normals (1991–2020)", "BR-DWGD: T, rainfall, Rs, RH, u₂\nused as model inputs")
    q.caixa(6.6, 10.32, 2.3, .82, "Elevation", "Copernicus GLO-30 (about 30 m)\ncheck of station elevation")
    q.caixa(1.4, 9.43, 2.3, .62, "Quality control", "5,058,479 records, 965 stations", OLIVA)
    q.caixa(4.0, 9.43, 2.3, .62, "Reference ETo", "FAO-56 Penman-Monteith", OLIVA)
    q.caixa(6.6, 9.43, 2.3, .62, "Split into 3° × 3° blocks", "772 development, 192 test stations", OLIVA)
    q.seta((1.4, 9.91), (1.4, 9.74))
    q.seta((2.55, 9.43), (2.85, 9.43))
    q.seta((5.15, 9.43), (5.45, 9.43))
    q.secao(6.98, 8.9, "2. Scenarios, benchmarks and model structures", MARINHO, 8)
    q.caixa(1.4, 7.8, 2.3, 1.38, "Input scenarios", "T\nT + RH\nT + RH + u₂\nT + Rs\nT + RH + Rs\nall variables")
    q.caixa(4.0, 7.8, 2.3, 1.38, "XGBoost structures", "national\nnational + region\nnational + climate normals\ncorrection of PM\none model per region")
    q.caixa(6.6, 7.8, 2.3, 1.38, "Benchmarks", "Hargreaves-Samani\nPriestley-Taylor\nPM with missing\nvariables estimated", LAR)
    q.seta((2.55, 7.8), (2.85, 7.8))
    q.seta((5.45, 7.8), (5.15, 7.8))
    q.secao(2.0, 6.88, "3. Hyperparameter search (600 evaluations, 5 seeds; WOA-CSO repeated with previous days)", PETROLEO, 8)
    coluna(q, 1.42, "Whale optimization (WOA)", MARINHO,
           ["Initialize 30 solutions", "Update a, A, C and p", "Encircling, spiral or\nrandom search", "Evaluate and keep best"], "Stop?", "Best parameters (WOA)")
    coluna(q, 4.0, "Chicken swarm (CSO)", PETROLEO,
           ["Initialize 30 solutions", "Rank: 6 roosters,\n18 hens and 6 chicks", "Move by role", "Evaluate and keep best"], "Stop?", "Best parameters (CSO)")
    coluna(q, 6.58, "Stage-wise WOA-CSO", LAR,
           ["Initialize 30 solutions", "WOA exploration", "Switch when stagnated\n(updates 5 to 14)", "CSO exploitation"], "Stop?", "Best parameters (WOA-CSO)")
    q._ret(.2, 2.12, 7.6, .74, fc=CLARO[ROXO], ec=ROXO, lw=1, zorder=2)
    q.ax.text(.32, 2.73, "Shared objective function, also used by grid, random and Bayesian search", color=ROXO, fontweight="bold", fontsize=9, va="center", zorder=4)
    for i, t in enumerate(("Development data only", "Decode parameters", "Three spatial folds", "Mean RMSE")):
        x = 1.2 + i * 1.87
        q._ret(x - .75, 2.2, 1.5, .3, fc="white", ec=ROXO, lw=.8, zorder=3)
        q.ax.text(x, 2.35, t, ha="center", va="center", fontsize=8.5, zorder=4)
        if i:
            q.seta((x - 1.12, 2.35), (x - .75, 2.35), cor=ROXO)
    q.secao(.08, 1.88, "4. Final evaluation and use", OLIVA, 8)
    for i, (t, s, c) in enumerate((("Cross-validation", "new sites,\nnew years and both\n(development data)", MARINHO),
                                   ("Final fit", "all development data;\nprevious days used\nwithout radiation", MARINHO),
                                   ("Single test", "new sites, new years\n(2016–2020)\nand both", LAR),
                                   ("Gridded inputs", "error expected with\nBR-DWGD data", OLIVA),
                                   ("Irrigation use", "10-day means, peak\ndemand and design\nETo (P80)", PETROLEO))):
        x = .94 + i * 1.53
        q.caixa(x, .82, 1.36, 1.08, t, s, c)
        if i:
            q.seta((x - .85, .82), (x - .68, .82))
    salvar(q.fig, "flowchart_01_framework")


def uso():
    q = Quadro(7.2, 3.5)
    q.caixa(1.05, 1.75, 1.7, .8, "User data", "table, point\nor area")
    q.decisao(3.1, 1.75, 1.6, 1.0, "Which\nvariables?")
    q.seta((1.9, 1.75), (2.3, 1.75))
    for y, t, s, c in ((2.95, "All variables", "Penman-Monteith equation", LAR), (1.75, "With radiation", "XGBoost: T + Rs or T + RH + Rs", PETROLEO),
                       (.55, "Without radiation", "XGBoost: T, T + RH or T + RH + u₂,\nwith previous days", MARINHO)):
        q.caixa(5.6, y, 2.9, .8, t, s, c)
        q.seta(*([(3.9, y), (4.15, y)] if y == 1.75 else [(3.1, 1.75 + (.5 if y > 2 else -.5)), (3.1, y), (4.15, y)]))
    salvar(q.fig, "flowchart_02_method_choice")


def esquema_validacao():
    """Partes do espaço (linhas) e do tempo (colunas) usadas em uma rodada de cada tipo de validação."""
    anos = ["1961–77", "1978–95", "1996–06", "2007–11", "2012–15"]
    cores = {"treino": "#a9c4e4", "teste": "#e0282b", "fora": "#ececec"}
    fig, axs = plt.subplots(1, 3, figsize=(8.8, 2.9), sharey=True, gridspec_kw=dict(wspace=.08))
    regra = (("Spatial: new sites", "5 rounds", lambda i, j: "teste" if i == 1 else "treino"),
             ("Temporal: new years", "5 rounds", lambda i, j: "teste" if j == 3 else "treino"),
             ("Spatiotemporal: both", "25 rounds", lambda i, j: "teste" if (i, j) == (1, 3) else "fora" if i == 1 or j == 3 else "treino"))
    for k, (ax, (titulo, n, f)) in enumerate(zip(axs, regra)):
        for i in range(5):
            for j in range(5):
                ax.add_patch(Rectangle((j, i), 1, 1, fc=cores[f(i, j)], ec="white", lw=2))
        ax.set(xlim=(0, 5), ylim=(5, 0), title=f"({'abc'[k]}) {titulo} ({n})")
        ax.set_xticks([j + .5 for j in range(5)], anos, fontsize=7.5)
        ax.set_yticks([i + .5 for i in range(5)], [f"Fold {i + 1}" for i in range(5)])
        ax.tick_params(length=0)
        ax.spines[:].set_visible(False)
    axs[0].set_ylabel("Station blocks (3° × 3°)")
    axs[1].set_xlabel("Period")
    fig.legend([Rectangle((0, 0), 1, 1, fc=c) for c in cores.values()], ["Training", "Validation", "Not used in this round"], loc="lower center",
               ncol=3, bbox_to_anchor=(.5, -.13), handlelength=1.2)
    salvar(fig, "flowchart_03_cross_validation")


if __name__ == "__main__":
    metodologia()
    uso()
    esquema_validacao()
