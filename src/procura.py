"""Formulação do problema de procura e algoritmos (Fase 4).

FORMULAÇÃO (seis componentes)
    Estados ............ (paragem, hora em minutos)
    Estado inicial ..... (paragem de origem, hora de saída)
    Objetivo ........... estar numa das paragens de destino (a qualquer hora)
    Ações .............. Autocarro(viagem, paragem de saída) | Pe(paragem vizinha)
    Modelo de transição  horários do GTFS (autocarro) e velocidade a pé
    Custo .............. minutos decorridos (+ penalização opcional por cada embarque)

A classe ProblemaTUB é uma subclasse do Problem do aima-python, por isso
funciona com as funções do livro (aima.search.astar_search, etc.). Para as
experiências usa-se `procurar`, uma implementação da mesma procura
melhor-primeiro em grafo (Fig. 3.7/3.14 do AIMA) mas com a fronteira num
dicionário + heap, porque a do aima-python verifica "child in frontier"
percorrendo a fronteira toda (O(n)) e fica muito lenta nesta rede.

ALGORITMOS (todos via `procurar` com f diferentes)
    custo uniforme .. f = g
    A* .............. f = g + h
    A* pesado ....... f = g + W·h      (custo <= W · ótimo, se h admissível)
    guloso .......... f = h
    feixe ........... A* que, em cada iteração, só mantém os k melhores nós da fronteira

PODA POR DOMINÂNCIA (opcional, ligada por omissão)
    Chegar à mesma paragem mais tarde nunca é melhor, porque se pode sempre
    esperar. Com custo uniforme ou A* com h consistente (h só depende da
    paragem), a primeira vez que uma paragem é expandida é a melhor; as
    chegadas seguintes à mesma paragem podem ser ignoradas.

Uso:
    python src/procura.py                     # exemplo: Estação -> UCP às 08:00
"""
from __future__ import annotations

import heapq
import itertools
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ / "lib" / "aima-python"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from aima.search import Node, Problem  # noqa: E402

from gtfs import haversine_km, minutos_para_hora  # noqa: E402
from grafo import Autocarro, Pe, Rede  # noqa: E402


# ---------------------------------------------------------------------------
#  Formulação
# ---------------------------------------------------------------------------
class ProblemaTUB(Problem):
    """Ir de uma paragem a um conjunto de paragens de destino, a partir de uma hora."""

    def __init__(self, rede: Rede, origem: str, hora_saida: float, destinos,
                 v_heuristica_kmh: float | None = None, penalizacao_embarque: float = 0.0):
        super().__init__(initial=(origem, float(hora_saida)), goal=set(destinos))
        self.rede = rede
        self.penalizacao = penalizacao_embarque
        # Velocidade usada na heurística (por omissão, o v_max da rede: admissível)
        self.v_h = v_heuristica_kmh or rede.v_max_kmh
        # Pré-calcula h por paragem: distância ao destino mais próximo / velocidade
        coords = [rede.paragens[d][1:] for d in self.goal]
        self._h = {}
        for p, (_, la, lo) in rede.paragens.items():
            d = min(haversine_km(la, lo, la2, lo2) for la2, lo2 in coords)
            self._h[p] = d / self.v_h * 60

    def actions(self, state):
        return self.rede.acoes(state)

    def result(self, state, action):
        return self.rede.resultado(state, action)

    def goal_test(self, state):
        return state[0] in self.goal

    def path_cost(self, c, state1, action, state2):
        extra = self.penalizacao if isinstance(action, Autocarro) else 0.0
        return c + (state2[1] - state1[1]) + extra

    def h(self, node):
        return self._h[node.state[0]]


# ---------------------------------------------------------------------------
#  Procura melhor-primeiro em grafo
# ---------------------------------------------------------------------------
@dataclass
class Resultado:
    algoritmo: str
    no: Node | None
    expandidos: int
    gerados: int
    fronteira_max: int
    tempo_ms: float
    custo: float | None = field(init=False)

    def __post_init__(self):
        self.custo = self.no.path_cost if self.no else None

    @property
    def chegada(self):
        return self.no.state[1] if self.no else None

    @property
    def acoes(self):
        return self.no.solution() if self.no else []

    @property
    def embarques(self):
        return sum(isinstance(a, Autocarro) for a in self.acoes)

    @property
    def profundidade(self):
        return len(self.acoes)


def procurar(problema: ProblemaTUB, f, nome: str = "", feixe: int | None = None,
             podar_dominados: bool = True, max_expansoes: int = 500_000) -> Resultado:
    """Procura melhor-primeiro em grafo, com f(nó) a minimizar.

    feixe=k: depois de cada expansão, a fronteira é cortada aos k melhores nós.
    """
    t0 = time.perf_counter()
    contador = itertools.count()
    raiz = Node(problema.initial)
    fronteira = [(f(raiz), next(contador), raiz)]
    melhor_f = {raiz.state: f(raiz)}        # estado -> melhor f na fronteira
    explorados = set()                      # estados expandidos
    paragens_expandidas = set()             # para a poda por dominância
    expandidos = gerados = 0
    fronteira_max = 1

    while fronteira:
        fv, _, no = heapq.heappop(fronteira)
        if no.state in explorados or melhor_f.get(no.state, fv) < fv:
            continue                        # entrada desatualizada
        if problema.goal_test(no.state):
            return Resultado(nome, no, expandidos, gerados, fronteira_max,
                             (time.perf_counter() - t0) * 1000)
        paragem = no.state[0]
        if podar_dominados and paragem in paragens_expandidas:
            continue
        explorados.add(no.state)
        paragens_expandidas.add(paragem)
        expandidos += 1
        if expandidos > max_expansoes:
            break

        for filho in no.expand(problema):
            gerados += 1
            s = filho.state
            if s in explorados or (podar_dominados and s[0] in paragens_expandidas):
                continue
            fv_filho = f(filho)
            if fv_filho < melhor_f.get(s, float("inf")):
                melhor_f[s] = fv_filho
                heapq.heappush(fronteira, (fv_filho, next(contador), filho))

        if feixe is not None and len(fronteira) > feixe:
            fronteira = heapq.nsmallest(feixe, fronteira)
            heapq.heapify(fronteira)
            melhor_f = {n.state: v for v, _, n in fronteira}
        fronteira_max = max(fronteira_max, len(fronteira))

    return Resultado(nome, None, expandidos, gerados, fronteira_max,
                     (time.perf_counter() - t0) * 1000)


def custo_uniforme(p, **kw):
    return procurar(p, lambda n: n.path_cost, "custo uniforme", **kw)


def a_estrela(p, **kw):
    return procurar(p, lambda n: n.path_cost + p.h(n), "A*", **kw)


def a_estrela_pesado(p, w: float, **kw):
    return procurar(p, lambda n: n.path_cost + w * p.h(n), f"A* pesado (W={w:g})", **kw)


def guloso(p, **kw):
    return procurar(p, lambda n: p.h(n), "guloso", **kw)


def feixe(p, k: int, **kw):
    return procurar(p, lambda n: n.path_cost + p.h(n), f"feixe (k={k})", feixe=k, **kw)


def fator_ramificacao_efetivo(n_expandidos: int, d: int) -> float | None:
    """b* tal que N + 1 = 1 + b* + b*^2 + ... + b*^d (AIMA, 3.6.1)."""
    if d <= 0 or n_expandidos <= 0:
        return None
    alvo = n_expandidos + 1
    lo, hi = 1.0, float(max(2, n_expandidos))
    for _ in range(100):
        b = (lo + hi) / 2
        soma = d + 1 if abs(b - 1) < 1e-12 else (b ** (d + 1) - 1) / (b - 1)
        lo, hi = (b, hi) if soma < alvo else (lo, b)
    return round((lo + hi) / 2, 3)


# ---------------------------------------------------------------------------
#  Apresentação
# ---------------------------------------------------------------------------
def descrever(rede: Rede, problema: ProblemaTUB, r: Resultado) -> str:
    if r.no is None:
        return f"{r.algoritmo}: sem solução ({r.expandidos} nós expandidos)"
    linhas = [f"{r.algoritmo}: chegada {minutos_para_hora(r.chegada)}, "
              f"{r.custo:.1f} min, {r.embarques} autocarro(s), {r.expandidos} nós expandidos"]
    for no in r.no.path()[1:]:
        (p0, t0), (p1, t1) = no.parent.state, no.state
        if isinstance(no.action, Autocarro):
            partida = rede.hora_partida(no.action.trip_id, p0, t0)
            linhas.append(f"   {minutos_para_hora(partida)}  linha {no.action.linha:<4} "
                          f"{rede.nome(p0)} -> {rede.nome(p1)} (chega {minutos_para_hora(t1)})")
        else:
            linhas.append(f"   {minutos_para_hora(t0)}  a pé       "
                          f"{rede.nome(p0)} -> {rede.nome(p1)} ({t1 - t0:.0f} min)")
    return "\n".join(linhas)


if __name__ == "__main__":
    from datetime import date
    from gtfs import UCP, carregar_gtfs, filtrar, procurar_paragem
    from grafo import paragens_perto

    rede = Rede(filtrar(carregar_gtfs(), date(2026, 12, 2), "07:00", "10:00", raio_km=4))
    origem = procurar_paragem(rede.stops_df, "Nova Estação").iloc[0]["stop_id"]
    destinos = paragens_perto(rede, *UCP, raio_km=0.25)
    p = ProblemaTUB(rede, origem, 8 * 60, destinos)
    print(f"{rede.nome(origem)} -> UCP ({len(destinos)} paragens de destino), saída 08:00\n")
    for r in (custo_uniforme(p), a_estrela(p), a_estrela_pesado(p, 2), guloso(p)):
        print(descrever(rede, p, r), "\n")