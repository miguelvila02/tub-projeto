"""Estilo comum dos gráficos do projeto (notebooks, relatório e apresentação).

    import estilo
    estilo.aplicar()                 # uma vez, no início
    cor = estilo.CORES["azul"]       # cores por papel
    cmap = estilo.CMAP_ATRASO        # divergente: adiantado (azul) | a tempo (cinzento) | atrasado (vermelho)

Regras seguidas:
  - cores categóricas por ordem fixa (a mesma entidade tem sempre a mesma cor);
  - magnitude = um só tom, do claro para o escuro;
  - sinal (adiantado/atrasado) = dois tons com o cinzento ao meio;
  - um só eixo vertical por gráfico (medidas diferentes -> painéis diferentes);
  - marcas finas, grelha discreta, legenda sempre que há mais de uma série.
"""
from __future__ import annotations

import matplotlib as mpl
from matplotlib.colors import LinearSegmentedColormap

# Paleta categórica (ordem fixa)
CATEGORICAS = ["#257de0", "#f47230", "#00b894", "#f2a600",
               "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
CORES = dict(zip(["azul", "laranja", "aqua", "amarelo",
                  "magenta", "verde", "violeta", "vermelho"], CATEGORICAS))

# Tintas da interface
TEXTO = "#191919"
TEXTO_2 = "#666666"
GRELHA = "#e7e7e7"
EIXO = "#c2c2c2"
NEUTRO = "#efefef"

# Rampa sequencial (azul, claro -> escuro)
AZUL = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
CMAP_SEQ = LinearSegmentedColormap.from_list("seq_azul", AZUL)

# Divergente para o atraso: azul (adiantado) - cinzento (a tempo) - vermelho (atrasado)
CMAP_ATRASO = LinearSegmentedColormap.from_list(
    "atraso", ["#1757ac", "#6aabf1", NEUTRO, "#f18a59", "#dc3c3d"])

# Cores fixas por tipo de dia (usadas em todos os gráficos)
COR_TIPO_DIA = {"util": CORES["azul"], "sabado": CORES["laranja"], "domingo_feriado": CORES["aqua"]}
NOME_TIPO_DIA = {"util": "dia útil", "sabado": "sábado", "domingo_feriado": "domingo/feriado"}


def aplicar() -> None:
    mpl.rcParams.update({
        "figure.dpi": 110,
        "savefig.dpi": 150,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.edgecolor": EIXO,
        "axes.labelcolor": TEXTO_2,
        "axes.titlecolor": TEXTO,
        "axes.titlesize": 12,
        "axes.titleweight": "regular",
        "axes.titlelocation": "left",
        "axes.labelsize": 10,
        "axes.grid": True,
        "axes.axisbelow": True,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.prop_cycle": mpl.cycler(color=CATEGORICAS),
        "grid.color": GRELHA,
        "grid.linewidth": 0.8,
        "xtick.color": TEXTO_2,
        "ytick.color": TEXTO_2,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "lines.linewidth": 2,
        "lines.markersize": 6,
        "legend.frameon": False,
        "legend.fontsize": 9,
        "text.color": TEXTO,
        "font.size": 10,
    })