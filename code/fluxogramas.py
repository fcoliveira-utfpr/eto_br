"""Fluxogramas da metodologia. Uso: python code/fluxogramas.py"""
import matplotlib.pyplot as plt
from estilo import AZUL, LARANJA, TINTA, TINTA2, VERDE, salvar
from matplotlib.patches import FancyBboxPatch, Polygon

CLARO = {AZUL: "#eaf3fd", LARANJA: "#fef0e8", VERDE: "#e5f8f4", TINTA2: "#f3f3f2"}


class Quadro:
    def __init__(self, larg, alt):
        self.fig, self.ax = plt.subplots(figsize=(larg, alt))
        self.ax.set(xlim=(0, larg), ylim=(0, alt))
        self.ax.axis("off")
        self.fig.subplots_adjust(0, 0, 1, 1)

    def caixa(self, x, y, l, a, titulo, texto="", cor=AZUL):
        """Caixa com centro em (x, y)."""
        self.ax.add_patch(FancyBboxPatch((x - l / 2, y - a / 2), l, a, boxstyle="round,pad=0,rounding_size=.07",
                                         fc=CLARO[cor], ec=cor, lw=1.1, zorder=3))
        n = texto.count("\n") + 1 if texto else 0
        self.ax.text(x, y + (.077 * n if n else 0), titulo, ha="center", va="center", fontsize=8, fontweight="bold", zorder=4)
        if texto:
            self.ax.text(x, y - .09, texto, ha="center", va="center", fontsize=7, color=TINTA, linespacing=1.3, zorder=4)

    def decisao(self, x, y, l, a, texto):
        self.ax.add_patch(Polygon([(x, y + a / 2), (x + l / 2, y), (x, y - a / 2), (x - l / 2, y)], closed=True, fc="white",
                                  ec=TINTA2, lw=1.1, zorder=3))
        self.ax.text(x, y, texto, ha="center", va="center", fontsize=7, zorder=4, linespacing=1.25)

    def seta(self, *p, rotulo="", pos=None, tracejada=False):
        """Linha pelos pontos `p`, com ponta no último."""
        ls = (0, (4, 3)) if tracejada else "-"
        if len(p) > 2:
            self.ax.plot(*zip(*p[:-1]), color=TINTA2, lw=1, ls=ls, zorder=2, solid_joinstyle="round")
        self.ax.annotate("", p[-1], p[-2], arrowprops=dict(arrowstyle="-|>", color=TINTA2, lw=1, ls=ls, shrinkA=0, shrinkB=0,
                                                           mutation_scale=9), zorder=2)
        if rotulo:
            self.ax.text(*pos, rotulo, fontsize=7, color=TINTA2, ha="center", va="center", zorder=5,
                         bbox=dict(fc="white", ec="none", pad=1))

    def faixa(self, y0, y1, texto, larg):
        self.ax.axhspan(y0, y1, color="#fafafa", zorder=0)
        self.ax.text(.14, (y0 + y1) / 2, texto, rotation=90, ha="center", va="center", fontsize=7.5, color=TINTA2, fontweight="bold")


def metodologia():
    q = Quadro(7.4, 8.5)
    for a, b, t in ((6.95, 8.4, "DATA"), (4.95, 6.85, "PREPARATION"), (2.5, 4.85, "MODELLING"), (.1, 2.4, "EVALUATION AND USE")):
        q.faixa(a, b, t, 7.4)
    q.caixa(1.55, 7.68, 2.05, 1.05, "INMET stations", "Tmax, Tmin, RH, Rs and wind\n1961 to 2020; only days with\nall 5 variables observed", TINTA2)
    q.caixa(3.95, 7.68, 2.05, 1.05, "1991–2020 normals", "BR-DWGD (Xavier et al., 2022)\ntemperature, rainfall, Rs,\nRH and wind", TINTA2)
    q.caixa(6.25, 7.68, 1.9, 1.05, "Elevation", "Copernicus GLO-30\n~30 m, 816 tiles", TINTA2)
    q.caixa(1.55, 6.3, 2.05, .85, "Quality control", "5,058,479 records\n965 stations")
    q.caixa(3.95, 6.3, 2.05, .85, "Regions", "Köppen, biomes and k-means\n(4, 6, 8 and 10 clusters)")
    q.caixa(1.55, 5.35, 2.05, .62, "Reference ETo", "FAO-56 Penman-Monteith")
    q.caixa(4.95, 5.35, 3.9, .62, "Dataset and split into 3° × 3° blocks", "development: 772 stations; test: 192 stations")
    q.caixa(2.0, 4.3, 3.0, .85, "Input scenarios", "T; T+RH; T+Rs; T+RH+u₂;\nT+RH+Rs; all")
    q.caixa(5.55, 4.3, 2.9, .85, "Benchmarks", "Hargreaves-Samani, Priestley-Taylor\nand PM with estimated variables", LARANJA)
    q.caixa(2.0, 3.08, 3.0, .95, "XGBoost structure", "national, national + region, national +\nnormals or one model per region\n(5 spatial folds)")
    q.caixa(5.55, 3.08, 2.9, .95, "Hyperparameters", "WOA-CSO against WOA, CSO, Bayesian,\nrandom and grid search\n(600 evaluations, 3 spatial folds)")
    q.caixa(2.0, 1.85, 3.0, .85, "Final fit", "all development data; previous days\nas inputs in scenarios without radiation")
    q.caixa(5.55, 1.85, 2.9, .85, "Single test", "new sites, new years (2016–2020)\nand both", VERDE)
    q.caixa(2.0, .7, 3.0, .85, "Validation with BR-DWGD", "expected error with gridded inputs", VERDE)
    q.caixa(5.55, .7, 2.9, .85, "agrometeorologiapy library", "point, series and on-demand\nmaps at 30 m", VERDE)
    q.seta((1.55, 7.155), (1.55, 6.725))
    q.seta((3.95, 7.155), (3.95, 6.725))
    q.seta((1.55, 5.875), (1.55, 5.66))
    q.seta((3.95, 5.875), (3.95, 5.66))
    q.seta((6.25, 7.155), (6.25, 5.66))
    q.seta((2.575, 5.35), (3.0, 5.35))
    q.seta((3.3, 5.04), (3.3, 4.725))
    q.seta((5.55, 5.04), (5.55, 4.725))
    q.seta((2.0, 3.875), (2.0, 3.555))
    q.seta((4.1, 4.3), (3.8, 4.3), (3.8, 3.2), (3.5, 3.2))
    q.seta((3.5, 2.95), (4.1, 2.95))
    q.seta((5.55, 2.605), (5.55, 2.45), (2.0, 2.45), (2.0, 2.275))
    q.seta((3.5, 1.85), (4.1, 1.85))
    q.seta((5.55, 1.425), (5.55, 1.27), (2.0, 1.27), (2.0, 1.125))
    q.seta((3.5, .7), (4.1, .7))
    salvar(q.fig, "flowchart_01_methodology")


def woa_cso():
    q = Quadro(6.6, 8.3)
    x = 2.4
    q.caixa(x, 7.85, 3.4, .62, "Initial population", "30 random combinations of 5 hyperparameters", TINTA2)
    q.caixa(x, 6.95, 3.4, .68, "Objective function", "mean XGBoost RMSE over 3 spatial folds", LARANJA)
    q.caixa(x, 5.95, 3.4, .82, "WOA (whales)", "encircling the best solution, spiral\nor random search")
    q.decisao(x, 4.65, 3.3, 1.2, "Stagnated (gain < 10⁻⁴ over\n3 updates, after the 5th)\nor reached the 14th?")
    q.caixa(x, 3.35, 3.4, .82, "CSO (chicken swarm)", "6 roosters, 18 hens and 6 chicks;\nhierarchy rebuilt every 10 generations")
    q.decisao(x, 2.05, 2.6, 1.0, "600\nevaluations?")
    q.caixa(x, .85, 3.4, .72, "Best hyperparameters", "final model fit", VERDE)
    q.caixa(5.4, 7.0, 2.1, 1.35, "Search space", "trees: 100 to 1000\ndepth: 2 to 9\nlearning rate: 0.02 to 0.20\nrow sampling: 0.70 to 1.00\ncolumn sampling: 0.70 to 1.00", TINTA2)
    q.seta((x, 7.54), (x, 7.29))
    q.seta((x, 6.61), (x, 6.36))
    q.seta((x, 5.54), (x, 5.25))
    q.seta((x, 4.05), (x, 3.76), rotulo="yes", pos=(x + .25, 3.93))
    q.seta((x - 1.65, 4.65), (.3, 4.65), (.3, 5.95), (x - 1.7, 5.95), rotulo="no", pos=(.55, 4.8))
    q.seta((x, 2.94), (x, 2.55))
    q.seta((x, 1.55), (x, 1.21), rotulo="yes", pos=(x + .25, 1.4))
    q.seta((x - 1.3, 2.05), (.3, 2.05), (.3, 3.35), (x - 1.7, 3.35), rotulo="no", pos=(.75, 2.2))
    q.seta((4.35, 7.6), (4.225, 7.6), (4.225, 7.85), (4.1, 7.85), tracejada=True)
    q.ax.text(5.4, 4.65, "At each update, the 30\nsolutions are evaluated by\nthe objective function and\nthe best one is kept.", ha="center",
              va="center", fontsize=7, color=TINTA2, linespacing=1.35)
    salvar(q.fig, "flowchart_02_woa_cso")


def uso():
    q = Quadro(7.2, 3.9)
    q.caixa(1.15, 2.0, 1.8, .95, "User data", "table, point\nor area", TINTA2)
    q.decisao(3.25, 2.0, 1.75, 1.25, "Which\nvariables?")
    op = [("All variables", "Penman-Monteith equation", LARANJA), ("With radiation", "XGBoost T+Rs or T+RH+Rs", AZUL),
          ("Without radiation", "XGBoost T, T+RH or T+RH+u₂,\nwith previous days", AZUL)]
    for (t, s, c), y in zip(op, (3.3, 2.0, .7)):
        q.caixa(5.75, y, 2.5, .85, t, s, c)
        q.seta((3.25, 2.625), (3.25, y), (4.5, y)) if y > 2 else q.seta((3.25, 1.375), (3.25, y), (4.5, y)) if y < 2 else q.seta((4.125, y), (4.5, y))
    q.seta((2.05, 2.0), (2.375, 2.0))
    salvar(q.fig, "flowchart_03_method_choice")


if __name__ == "__main__":
    metodologia()
    woa_cso()
    uso()
