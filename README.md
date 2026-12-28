# eto_br

Estimativa da evapotranspiração de referência (ETo) diária no Brasil. Projeto em desenvolvimento.

## Dados

| Arquivo | Conteúdo |
|---|---|
| `dados/koppen_1991-2020.nc` | classificação de Köppen a 0,1°, com as normais 1991–2020 do BR-DWGD (Xavier et al., 2022) e o pacote `agrometeorologiapy` |
| `dados/altitude_estacoes_amostra.csv` | altitude cadastrada e altitude do GLO-30 em 815 estações |
| release `dem30-v1` | altitude a ~30 m em blocos de 1° × 1° (GeoTIFF, int16, metros, EPSG:4326) |

O nome do bloco traz o canto sudoeste: `dem30_S26_W052.tif` cobre de 26° S a 25° S e de 52° W a 51° W.
É um modelo de superfície: inclui a copa das árvores e as construções.

## Pastas

- `scripts/`: etapas do projeto, na ordem dos números.
- `otimizacao/`: WOA-CSO e os outros otimizadores.
- `code/`: código das figuras. `python code/mapas.py`, `code/graficos.py` e `code/fluxogramas.py`; `code/prever_desenvolvimento.py` gera antes as previsões fora do treino.
- `figures/`: figuras em PNG (300 dpi), com texto em inglês. `map_*`, `flowchart_*`, `data_*` (dados) e `result_*` (validação espacial no desenvolvimento; o teste final ainda não foi aberto).

## Scripts

- `scripts/01_koppen.py`: gera o mapa de Köppen.
- `scripts/altitude.py`: lê a altitude de uma área ou de pontos, sem baixar blocos inteiros.
- `scripts/02_publicar_dem.py`: publica os blocos na release (roda no GitHub Actions).

## Créditos

Estações: Instituto Nacional de Meteorologia (INMET). Limites dos mapas: Natural Earth (domínio público). Biomas: IBGE, pelo pacote geobr.

Altitude: produzida com Copernicus WorldDEM-30 © DLR e.V. 2010–2014 e © Airbus Defence and Space GmbH
2014–2018, fornecida no âmbito do COPERNICUS pela União Europeia e pela ESA; todos os direitos reservados.
Os valores originais foram arredondados para metros inteiros.

Xavier, A. C., Scanlon, B. R., King, C. W., & Alves, A. I. (2022). New improved Brazilian daily weather
gridded data (1961–2020). *International Journal of Climatology*, 42(16), 8390–8404.
https://doi.org/10.1002/joc.7731
