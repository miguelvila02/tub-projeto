"""Experiências da Fase 4: comparação dos algoritmos de procura na rede real.

Para vários pares origem -> destino e horas de saída, corre cada algoritmo e
regista custo, nós expandidos, nós gerados, fronteira máxima, tempo e o fator
de ramificação efetivo b*. Testa também duas heurísticas:
  - h_vmax : distância / v_max da rede      (admissível)
  - h_p99  : distância / percentil 99 das velocidades (mais informada, NÃO admissível)

Saídas:
    resultados/comparacao_algoritmos.csv   uma linha por (caso, algoritmo)
    resultados/resumo_algoritmos.csv       médias por algoritmo
    figuras/eixo_w.png                     nós expandidos vs. custo (o "eixo W")

Uso:
    python src/experiencias_procura.py
    python src/experiencias_procura.py --data 2026-12-02 --raio 4
"""
from __future__ import annotations

import argparse
import sys
from datetime import date
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gtfs import UCP, carregar_gtfs, filtrar, haversine_km, procurar_paragem  # noqa: E402
from grafo import Rede, paragens_perto  # noqa: E402
import estilo  # noqa: E402
from procura import (RAIZ, ProblemaTUB, a_estrela, a_estrela_pesado,  # noqa: E402
                     custo_uniforme, fator_ramificacao_efetivo, feixe, guloso)

# Destinos: nome -> (lat, lon) do sítio; o objetivo são as paragens a menos de 300 m
DESTINOS = {
    "UCP (Camões)": UCP,
    "UMinho (Gualtar)": (41.5603, -8.3963),
    "Infias": (41.5580, -8.4173),
}
# Origens: parte do nome da paragem no GTFS
ORIGENS = ["Nova Estação", "Central I", "Gualtar", "Maximinos", "Fujacal", "Lamaçães",
           "Ponte Pedrinha", "Sete Fontes", "Hospital", "Feira (Variante)", "Areal Cima I",
           "Rodovia", "Bom Jesus", "Caires", "Ferreiros"]
HORAS = [7 * 60 + 30, 8 * 60, 8 * 60 + 30]


def velocidade_p99(rede: Rede) -> float:
    vs = []
    for seq in rede.percurso.values():
        for (p1, _, dep), (p2, arr, _) in zip(seq, seq[1:]):
            if arr - dep > 0:
                (_, a, b), (_, c, d) = rede.paragens[p1][:3], rede.paragens[p2][:3]
                vs.append(haversine_km(a, b, c, d) / ((arr - dep) / 60))
    return float(np.percentile(vs, 99))


def casos(rede: Rede):
    """Pares (origem, destino, hora) válidos na rede filtrada."""
    for nome_o in ORIGENS:
        enc = procurar_paragem(rede.stops_df, nome_o)
        if enc.empty:
            continue
        origem = enc.iloc[0]["stop_id"]
        for nome_d, (la, lo) in DESTINOS.items():
            destinos = paragens_perto(rede, la, lo, 0.3)
            if not destinos or origem in destinos:
                continue
            for h in HORAS:
                yield rede.nome(origem), origem, nome_d, destinos, h


def figura_eixo_w(resumo: pd.DataFrame, ordem=None):
    """Três painéis, cada um com uma só escala: nós vs W, excesso vs W, e todos os algoritmos."""
    estilo.aplicar()
    ordem = list(ordem if ordem is not None else resumo.index)
    familia = [n for n in ["custo uniforme", "A*", "A* pesado W=1.5", "A* pesado W=2",
                           "A* pesado W=3", "A* pesado W=5", "A* pesado W=10"] if n in resumo.index]
    rotulos = ["0\n(CU)", "1\n(A*)"] + [n.split("=")[1] for n in familia[2:]]
    x = range(len(familia))
    fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(14, 4.2))

    a1.plot(x, resumo.loc[familia, "expandidos_medio"], "o-", color=estilo.CORES["azul"])
    a1.set_xticks(list(x), rotulos)
    a1.set_xlabel("peso W da heurística")
    a1.set_ylabel("nós expandidos (média)")
    a1.set_ylim(bottom=0)
    a1.set_title("Quanto mais W, menos nós expandidos")

    a2.plot(x, resumo.loc[familia, "excesso_medio_pct"], "o-", color=estilo.CORES["laranja"])
    a2.set_xticks(list(x), rotulos)
    a2.set_xlabel("peso W da heurística")
    a2.set_ylabel("custo acima do ótimo (%, média)")
    a2.set_ylim(-0.2, max(3, resumo.loc[familia, "excesso_medio_pct"].max() * 1.3))
    a2.set_title("…e só com W=10 se perde qualidade")

    grupos = {"custo uniforme": ("azul", "o"), "A*": ("laranja", "o"), "guloso": ("magenta", "^"),
              "A* (h p99, não admissível)": ("violeta", "*")}
    for nome in ordem:
        sres = resumo.loc[nome]
        if nome.startswith("A* pesado"):
            cor, m = estilo.CORES["aqua"], "o"
        elif nome.startswith("feixe"):
            cor, m = estilo.CORES["amarelo"], "D"
        else:
            cor, m = (estilo.CORES[grupos[nome][0]], grupos[nome][1]) if nome in grupos else (estilo.TEXTO_2, "o")
        a3.scatter(sres["expandidos_medio"], sres["excesso_medio_pct"], s=180 if m == "*" else 55,
                   color=cor, marker=m,
                   edgecolor="white", linewidth=1.5, zorder=3)
    for nome, dx, dy in (("guloso", 6, -4), ("feixe k=5", 6, -4), ("feixe k=20", 6, -4),
                         ("custo uniforme", -10, 8), ("A* pesado W=10", 0, 8)):
        if nome in resumo.index:
            a3.annotate(nome, (resumo.loc[nome, "expandidos_medio"], resumo.loc[nome, "excesso_medio_pct"]),
                        textcoords="offset points", xytext=(dx, dy), fontsize=8, color=estilo.TEXTO_2)
    from matplotlib.lines import Line2D
    leg = [Line2D([], [], ls="", marker=m, color=estilo.CORES[c], label=l, markersize=11 if m == "*" else 7)
           for c, m, l in (("azul", "o", "custo uniforme"), ("laranja", "o", "A*"),
                           ("aqua", "o", "A* pesado (W=1,5…10)"), ("violeta", "*", "A* com h p99"),
                           ("magenta", "^", "guloso"), ("amarelo", "D", "feixe (k=5, 20)"))]
    a3.legend(handles=leg, loc="center right")
    a3.set_xlabel("nós expandidos (média)")
    a3.set_ylabel("custo acima do ótimo (%, média)")
    a3.set_title("Rapidez vs. qualidade")
    fig.tight_layout()
    return fig


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="2026-12-02", help="dia útil do horário (AAAA-MM-DD)")
    ap.add_argument("--raio", type=float, default=4.0, help="raio da zona à volta da UCP (km)")
    args = ap.parse_args()

    rede = Rede(filtrar(carregar_gtfs(), date.fromisoformat(args.data), "07:00", "10:30",
                        raio_km=args.raio))
    v99 = velocidade_p99(rede)
    print(f"Rede: {len(rede.paragens)} paragens | v_max = {rede.v_max_kmh:.1f} km/h | p99 = {v99:.1f} km/h")

    linhas = []
    for nome_o, origem, nome_d, destinos, hora in casos(rede):
        p = ProblemaTUB(rede, origem, hora, destinos)                     # h admissível
        p99 = ProblemaTUB(rede, origem, hora, destinos, v_heuristica_kmh=v99)
        corridas = [
            ("custo uniforme", 0.0, custo_uniforme(p)),
            ("A*", 1.0, a_estrela(p)),
            ("A* pesado W=1.5", 1.5, a_estrela_pesado(p, 1.5)),
            ("A* pesado W=2", 2.0, a_estrela_pesado(p, 2)),
            ("A* pesado W=3", 3.0, a_estrela_pesado(p, 3)),
            ("A* pesado W=5", 5.0, a_estrela_pesado(p, 5)),
            ("A* pesado W=10", 10.0, a_estrela_pesado(p, 10)),
            ("guloso", np.inf, guloso(p)),
            ("feixe k=5", None, feixe(p, 5)),
            ("feixe k=20", None, feixe(p, 20)),
            ("A* (h p99, não admissível)", 1.0, a_estrela(p99)),
        ]
        otimo = corridas[0][2].custo
        if otimo is None:
            continue
        for nome, w, r in corridas:
            linhas.append({
                "origem": nome_o, "destino": nome_d, "hora": f"{hora // 60:02d}:{hora % 60:02d}",
                "algoritmo": nome, "W": w,
                "custo_min": None if r.custo is None else round(r.custo, 2),
                "otimo_min": round(otimo, 2),
                "excesso_pct": None if r.custo is None else round(100 * (r.custo - otimo) / otimo, 1),
                "encontrou": r.custo is not None,
                "expandidos": r.expandidos, "gerados": r.gerados,
                "fronteira_max": r.fronteira_max, "tempo_ms": round(r.tempo_ms, 1),
                "profundidade": r.profundidade, "embarques": r.embarques,
                "b_efetivo": fator_ramificacao_efetivo(r.expandidos, r.profundidade),
            })

    df = pd.DataFrame(linhas)
    (RAIZ / "resultados").mkdir(exist_ok=True)
    (RAIZ / "figuras").mkdir(exist_ok=True)
    df.to_csv(RAIZ / "resultados" / "comparacao_algoritmos.csv", index=False)

    ordem = [n for n in df["algoritmo"].unique()]
    resumo = (df.groupby("algoritmo", sort=False)
                .agg(casos=("custo_min", "size"),
                     encontrou_pct=("encontrou", lambda s: round(100 * s.mean(), 1)),
                     otimo_pct=("excesso_pct", lambda s: round(100 * (s.fillna(np.inf) <= 1e-9).mean(), 1)),
                     excesso_medio_pct=("excesso_pct", "mean"),
                     excesso_max_pct=("excesso_pct", "max"),
                     expandidos_medio=("expandidos", "mean"),
                     gerados_medio=("gerados", "mean"),
                     fronteira_max_media=("fronteira_max", "mean"),
                     tempo_ms_medio=("tempo_ms", "mean"),
                     b_efetivo_medio=("b_efetivo", "mean"))
                .reindex(ordem).round(2))
    resumo.to_csv(RAIZ / "resultados" / "resumo_algoritmos.csv")
    print(f"\n{df[['origem', 'destino', 'hora']].drop_duplicates().shape[0]} casos\n")
    print(resumo.to_string())

    figura_eixo_w(resumo, ordem).savefig(RAIZ / "figuras" / "eixo_w.png", bbox_inches="tight")
    print(f"\nResultados em resultados/ e figura em figuras/eixo_w.png")
    return 0


if __name__ == "__main__":
    sys.exit(main())