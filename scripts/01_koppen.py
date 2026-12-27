"""Classificação de Köppen do Brasil (0,1°) com as normais 1991–2020 do BR-DWGD.

Uso: python scripts/01_koppen.py PASTA_CLIM
PASTA_CLIM contém pr_normal_1991-2020.nc e Tmed_normal_1991-2020.nc (release clim-v1 de
fcoliveira-utfpr/dados_met). Requer agrometeorologiapy. Grava dados/koppen_1991-2020.nc.
"""
import sys
from pathlib import Path

import numpy as np
import xarray as xr
from agrometeorologiapy.en import koppen_classification_grid

clim = Path(sys.argv[1])
saida = Path(__file__).resolve().parents[1] / "dados" / "koppen_1991-2020.nc"
P = xr.open_dataset(clim / "pr_normal_1991-2020.nc")["media_mensal"]
T = xr.open_dataset(clim / "Tmed_normal_1991-2020.nc")["media_mensal"]
lat2d = np.broadcast_to(P.lat.values[:, None], P.shape[1:])
k = koppen_classification_grid(T.values, P.values, lat2d)
ids = k["id"]
nomes = {int(i): str(k["class"][ids == i][0]) for i in np.unique(ids) if i > 0}
da = xr.DataArray(ids, coords={"lat": P.lat, "lon": P.lon}, dims=("lat", "lon"), name="koppen",
                  attrs={"legenda": "; ".join(f"{i}={n}" for i, n in nomes.items()),
                         "sem_dado": 0, "periodo": "1991-2020",
                         "metodo": "agrometeorologiapy.koppen_classification_grid (Alvares et al., 2013)"})
da.to_netcdf(saida)
w = np.cos(np.deg2rad(lat2d))
for i, n in nomes.items():
    print(f"{n}: {(ids == i).sum()} células, {100 * w[ids == i].sum() / w[ids > 0].sum():.1f}% da área")
