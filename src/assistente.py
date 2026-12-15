"""
Assistente ao passageiro (base da dashboard): "estou à espera deste autocarro — compensa?"

Dado: paragem onde a pessoa está, destino, hora, a linha de que está à espera (e, se souber,
o atraso anunciado desse autocarro) e, opcionalmente, um prazo.

1. Gera as OPÇÕES realistas:
     - a opção atual: o melhor caminho que COMEÇA pela linha de que está à espera;
     - uma opção por cada outra linha que parte desta paragem nos próximos minutos
       (o melhor caminho que começa por ela, com transbordo se compensar);
     - o melhor caminho sem restrições (pode começar a pé até outra paragem).
   Cada caminho vem do A* sobre o horário (notebook 03), com a primeira ação fixada.
2. Avalia cada opção por SIMULAÇÃO DE MONTE CARLO com os atrasos aprendidos (notebook 10):
   chegada mediana, intervalo a 80 %, P(chegar até ao prazo) e P(chegar antes da opção atual).
   O atraso anunciado do autocarro de que está à espera entra na simulação.
3. Dá um VEREDITO: "já está no melhor caminho" ou "compensa apanhar A e depois B".

Uso:
    ops = opcoes(rede, sim, origem, destinos, t, linha_atual="2", atraso_atual=4)
    v = veredito(ops, prazo=540)
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from grafo import Autocarro, Pe
from procura import ProblemaTUB, a_estrela
from simulacao import plano_de, Perna

HORIZONTE_MIN = 40           # linhas que partem da paragem nos próximos 40 min
N_SIM = 3000


def hm(m: float) -> str:
    if m is None or not np.isfinite(m):
        return "—"
    m = int(round(m))
    return f"{m // 60}h{m % 60:02d}"


# ---------------------------------------------------------------------------
# A* com a primeira ação fixada
# ---------------------------------------------------------------------------
class ProblemaPrimeiraAcao(ProblemaTUB):
    """Igual ao ProblemaTUB, mas no estado inicial só aceita apanhar a linha `linha`
    (ou, com `so_a_pe=True`, só andar a pé). Nos estados seguintes não há restrições."""

    def __init__(self, rede, origem, hora, destinos, linha=None, so_a_pe=False):
        super().__init__(rede, origem, hora, destinos)
        self.linha, self.so_a_pe = linha, so_a_pe

    def actions(self, state):
        acoes = super().actions(state)
        if state != self.initial:
            return acoes
        if self.so_a_pe:
            return [a for a in acoes if isinstance(a, Pe)]
        return [a for a in acoes if isinstance(a, Autocarro) and a.linha == self.linha]


def linhas_na_paragem(rede, origem: str, t: float, horizonte: float = HORIZONTE_MIN,
                      est=None, stop_seq: dict | None = None) -> pd.DataFrame:
    """
    Próximo autocarro de cada linha (e sentido) na paragem, nos próximos `horizonte` minutos.
    Com o estado do feed em tempo real (`est`): ignora os que já passaram, inclui os que estavam
    marcados para antes de t mas vêm atrasados, e junta a hora prevista.
    """
    from tempo_real import atraso_em, PASSOU
    vistos, linhas = set(), []
    for dep, trip, i in rede.partidas.get(origem, []):
        if dep > t + horizonte or dep < t - 35:
            continue
        info = None
        if est is not None and stop_seq is not None:
            seq = stop_seq.get((trip, origem))
            info = atraso_em(est, trip, seq) if seq is not None else None
        if info == PASSOU:
            continue
        if dep < t and not (isinstance(info, float) and dep + info >= t - 0.5):
            continue                                   # marcado para antes e sem sinal de que ainda vem
        linha = rede.linha_da_viagem[trip]
        fim = rede.percurso[trip][-1][0]
        if (linha, fim) in vistos:
            continue
        vistos.add((linha, fim))
        linhas.append({"linha": linha, "partida": dep, "trip": trip, "destino_final": rede.nome(fim),
                       "atraso_vivo": info if isinstance(info, float) else None})
    df = pd.DataFrame(linhas, columns=["linha", "partida", "trip", "destino_final", "atraso_vivo"])
    df["previsto"] = df["partida"] + df["atraso_vivo"].fillna(0)
    return df.sort_values("previsto").reset_index(drop=True)


# ---------------------------------------------------------------------------
@dataclass
class Opcao:
    nome: str
    plano: list[Perna]
    chegada_horario: float
    chegadas: np.ndarray = field(repr=False)
    atual: bool = False

    @property
    def autocarros(self):
        return [p for p in self.plano if p.tipo == "autocarro"]

    @property
    def linhas(self):
        return [p.linha for p in self.autocarros]

    @property
    def mediana(self):
        return float(np.median(self.chegadas))

    def quantil(self, q):
        return float(np.quantile(self.chegadas, q))

    def p_ate(self, prazo):
        return float(np.mean(self.chegadas <= prazo))

    @property
    def assinatura(self):
        return tuple((p.tipo, p.linha, p.de, p.para) for p in self.plano)


def descrever(rede, plano: list[Perna]) -> list[str]:
    passos = []
    for p in plano:
        if p.tipo == "pe":
            passos.append(f"A pé até {rede.nome(p.para)} ({p.minutos:.0f} min)")
        else:
            passos.append(f"Linha {p.linha} às {hm(p.hora_planeada)} em {rede.nome(p.de)} → sair em {rede.nome(p.para)}")
    return passos


def _simular(sim, plano, t, n, grupo, seed):
    return sim.simular(plano, t, n, grupo=grupo, seed=seed, flexivel=False)


def opcoes(rede, sim, origem: str, destinos, t: float, linha_atual: str | None = None,
           atraso_atual: float | None = None, grupo: str = "util", n: int = N_SIM, seed: int = 0,
           max_linhas: int = 8, est=None, trip_atual: str | None = None) -> list[Opcao]:
    """
    Gera e avalia as opções a partir de (origem, t). A primeira da lista é a atual (se houver).
    est: estado do feed em tempo real (tempo_real.estado); fixa o atraso dos autocarros a caminho.
    atraso_atual: atraso anunciado do autocarro de que a pessoa está à espera (sobrepõe-se ao feed).
    """
    from tempo_real import atrasos_fixos
    destinos = set(destinos)
    fixo = atrasos_fixos(est) if est is not None else {}
    lin = linhas_na_paragem(rede, origem, t, est=est, stop_seq=getattr(sim, "seq", None))
    if linha_atual is not None and atraso_atual is not None:
        prox = lin[lin["linha"] == str(linha_atual)]
        trip = trip_atual or (prox.iloc[0]["trip"] if len(prox) else None)
        if trip is not None:
            fixo[trip] = float(atraso_atual)
    if hasattr(sim, "atraso_fixo"):
        sim.atraso_fixo = fixo

    candidatos = []
    linhas = list(dict.fromkeys(([str(linha_atual)] if linha_atual else []) + lin["linha"].tolist()))[:max_linhas + 1]
    for L in linhas:
        r = a_estrela(ProblemaPrimeiraAcao(rede, origem, t, destinos, linha=L))
        if r.no is not None:
            candidatos.append((f"Começar pela linha {L}", r, L == str(linha_atual)))
    r = a_estrela(ProblemaTUB(rede, origem, t, destinos))
    if r.no is not None:
        candidatos.append(("Melhor caminho segundo o horário", r, False))
    r = a_estrela(ProblemaPrimeiraAcao(rede, origem, t, destinos, so_a_pe=True))
    if r.no is not None:
        candidatos.append(("Ir a pé até outra paragem", r, False))

    out, vistos = [], {}
    for nome, r, atual in candidatos:
        pl = plano_de(rede, r)
        if not any(p.tipo == "autocarro" for p in pl) and not atual:
            nome = "Ir a pé até ao destino"
        assin = tuple((p.tipo, p.linha, p.de, p.para) for p in pl)
        if assin in vistos:                 # o mesmo caminho por duas vias: fica uma vez
            if atual:
                out[vistos[assin]].atual = True
            continue
        ch = _simular(sim, pl, t, n, grupo, seed)
        vistos[assin] = len(out)
        out.append(Opcao(nome, pl, r.chegada, ch, atual))
    if hasattr(sim, "atraso_fixo"):
        sim.atraso_fixo = {}
    out.sort(key=lambda o: (not o.atual,))
    return out


def rotulo(o: Opcao) -> str:
    if not o.autocarros:
        return "a pé"
    a = o.autocarros
    txt = f"linha {a[0].linha} às {hm(a[0].hora_planeada)}"
    for b in a[1:]:
        txt += f" → linha {b.linha}"
    if o.plano[0].tipo == "pe":
        txt = "a pé + " + txt
    return txt


def tabela(rede, ops: list[Opcao], prazo: float | None = None) -> pd.DataFrame:
    atual = next((o for o in ops if o.atual), None)
    linhas = []
    for o in ops:
        d = {"opção": ("➜ " if o.atual else "") + rotulo(o),
             "chega segundo o horário": hm(o.chegada_horario),
             "chegada realista (mediana)": hm(o.mediana),
             "80 % das vezes entre": f"{hm(o.quantil(0.1))} e {hm(o.quantil(0.9))}",
             "transbordos": max(len(o.autocarros) - 1, 0)}
        if prazo is not None:
            d[f"P(chegar até às {hm(prazo)})"] = f"{100 * o.p_ate(prazo):.0f} %"
        if atual is not None and not o.atual:
            c = comparar(o, atual, [1, 5])
            d["P(chegar antes da opção atual)"] = f"{100 * np.mean(o.chegadas < atual.chegadas):.0f} %"
            d["P(≥ 5 min antes da atual)"] = f"{100 * c.iloc[1, 1]:.0f} %"
        elif atual is not None:
            d["P(chegar antes da opção atual)"] = "—"
            d["P(≥ 5 min antes da atual)"] = "—"
        linhas.append(d)
    return pd.DataFrame(linhas)


def veredito(ops: list[Opcao], prazo: float | None = None, ganho_min: float = 2.0, ganho_p: float = 0.05) -> dict:
    """
    Compara a opção atual com a melhor alternativa.
    Com prazo: a melhor é a de maior P(chegar até ao prazo) (desempate: chegada mediana).
    Sem prazo: a de menor chegada mediana.
    Só recomenda mudar se o ganho for claro (≥ 2 min na mediana ou ≥ 5 pontos de probabilidade)
    e a alternativa chegar antes em mais de metade das simulações.
    """
    atual = next((o for o in ops if o.atual), None)
    if prazo is not None:
        # a mais provável de chegar a horas; entre as que ficam a menos de 5 pontos dela, a que chega mais cedo
        p_max = max(o.p_ate(prazo) for o in ops)
        melhor = min((o for o in ops if o.p_ate(prazo) >= p_max - ganho_p), key=lambda o: o.mediana)
    else:
        melhor = min(ops, key=lambda o: o.mediana)
    if atual is None:
        return {"tipo": "sem_atual", "melhor": melhor, "atual": None}
    if melhor is atual:
        return {"tipo": "melhor", "melhor": atual, "atual": atual}
    p_antes = float(np.mean(melhor.chegadas < atual.chegadas))
    ganho_med = atual.mediana - melhor.mediana
    ganho_prob = (melhor.p_ate(prazo) - atual.p_ate(prazo)) if prazo is not None else 0.0
    claro = (ganho_med >= ganho_min or ganho_prob >= ganho_p) and p_antes > 0.5
    return {"tipo": "mudar" if claro else "melhor", "melhor": melhor if claro else atual, "atual": atual,
            "alternativa": melhor, "ganho_min": ganho_med, "ganho_p": ganho_prob, "p_antes": p_antes}


def comparar(a: Opcao, b: Opcao, minutos=range(0, 31)) -> pd.DataFrame:
    """
    P(a chega pelo menos x minutos antes de b), para cada x, comparando as simulações aos pares
    (a réplica i de a com a réplica i de b). Sem ligação (inf) conta como chegar muito tarde.
    """
    n = min(len(a.chegadas), len(b.chegadas))
    ca, cb = a.chegadas[:n], b.chegadas[:n]
    dif = np.where(np.isfinite(cb), cb, 1e6) - np.where(np.isfinite(ca), ca, 1e6)   # > 0: a chega antes
    return pd.DataFrame({"minutos": list(minutos),
                         "P(a chega pelo menos x min antes)": [float(np.mean(dif >= x)) for x in minutos],
                         "P(b chega pelo menos x min antes)": [float(np.mean(-dif >= x)) for x in minutos]})


def ganho_mediano(a: Opcao, b: Opcao) -> float:
    """Diferença mediana (b − a) em minutos: positiva se a costuma chegar antes."""
    n = min(len(a.chegadas), len(b.chegadas))
    d = np.where(np.isfinite(b.chegadas[:n]), b.chegadas[:n], 1e6) - np.where(np.isfinite(a.chegadas[:n]), a.chegadas[:n], 1e6)
    return float(np.median(d))