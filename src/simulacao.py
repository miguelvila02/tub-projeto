"""
Simulação de Monte Carlo de uma rota (Fase 6).

O A* devolve um PLANO feito com o horário: "anda até X, apanha a linha L até Y,
muda para a linha M até Z". A simulação pergunta: se os autocarros se atrasarem
como a cadeia de Markov diz, com que probabilidade chego antes do prazo?

Em cada réplica:
  1. a pé: o tempo de caminhada é fixo;
  2. de autocarro: para cada autocarro da mesma linha e sentido que pode passar
     na paragem (incluindo autocarros ANTERIORES que venham atrasados), sorteia-se
       - o estado de atraso na paragem de embarque (distribuição observada para
         aquela franja e posição na viagem),
       - o estado na paragem de saída, n paragens depois: linha s de P^n,
       - os atrasos em minutos, por quantil dentro de cada estado (o mesmo
         quantil u nas duas paragens: um autocarro "mau" dentro do estado
         continua mau);
     o passageiro apanha o PRIMEIRO autocarro que passa depois de ele chegar à
     paragem. Se o planeado vier adiantado e já tiver passado, apanha o seguinte;
     num transbordo, se o 1.º autocarro atrasar, pode perder o 2.º.

Tudo é vetorizado sobre as N réplicas.

Uso:
    sim = Simulador(rede, modelo, stop_seq)
    plano = plano_de(rede, resultado_astar)
    chegadas = sim.simular(plano, hora_saida, n=5000, grupo="util")
    p = np.mean(chegadas <= prazo)
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from grafo import Autocarro, Pe
from markov import K, franja_de

JANELA_ANTES = 35.0    # um autocarro programado até 35 min antes ainda pode passar (atrasado)
JANELA_DEPOIS = 90.0   # procura alternativas até 90 min depois


# ---------------------------------------------------------------------------
# Plano: a sequência de "pernas" de uma solução do A*
# ---------------------------------------------------------------------------
@dataclass
class Perna:
    tipo: str                 # "pe" ou "autocarro"
    minutos: float = 0.0      # a pé
    linha: str = ""
    de: str = ""
    para: str = ""
    trip_planeada: str = ""
    hora_planeada: float = 0.0


def plano_de(rede, resultado) -> list[Perna]:
    """Converte o caminho de um Resultado do A* numa lista de pernas."""
    pernas = []
    for no in resultado.no.path()[1:]:
        (p0, t0), (p1, t1) = no.parent.state, no.state
        a = no.action
        if isinstance(a, Pe):
            pernas.append(Perna("pe", minutos=a.minutos, de=p0, para=p1))
        else:
            pernas.append(Perna("autocarro", linha=a.linha, de=p0, para=a.paragem_saida,
                                trip_planeada=a.trip_id,
                                hora_planeada=rede.hora_partida(a.trip_id, p0, t0)))
    return pernas


def descrever_plano(rede, plano) -> str:
    partes = []
    for p in plano:
        if p.tipo == "pe":
            partes.append(f"a pé {p.minutos:.0f} min")
        else:
            h = p.hora_planeada
            partes.append(f"linha {p.linha} ({int(h)//60}h{int(h)%60:02d}) {rede.nome(p.de)} → {rede.nome(p.para)}")
    return " · ".join(partes)


# ---------------------------------------------------------------------------
# Simulador
# ---------------------------------------------------------------------------
class Simulador:
    def __init__(self, rede, modelo, stop_seq: dict, homogenea: bool = False):
        """
        rede      : grafo.Rede (horário)
        modelo    : markov.Modelo ajustado nos dias de treino
        stop_seq  : {(trip_id, stop_id): stop_sequence} do GTFS completo
        homogenea : True usa uma só matriz P (para comparar com a não homogénea)
        """
        self.rede, self.m, self.seq, self.hom = rede, modelo, stop_seq, homogenea
        self._Pn = {}
        self._cands = {}

    # -- candidatos: viagens que passam em `de` e depois em `para`
    #    (só da linha planeada, ou de qualquer linha se linha=None: política flexível)
    def candidatos(self, linha, de, para):
        chave = (linha, de, para)
        if chave not in self._cands:
            out = []
            for dep, trip, i in self.rede.partidas.get(de, []):
                if linha is not None and self.rede.linha_da_viagem[trip] != linha:
                    continue
                resto = self.rede.percurso[trip][i + 1:]
                for p, chegada, _ in resto:
                    if p == para:
                        sb, sa = self.seq.get((trip, de)), self.seq.get((trip, para))
                        if sb is not None and sa is not None and sa > sb:
                            out.append((dep, chegada, trip, sb, sa))
                        break
            out.sort()
            self._cands[chave] = (np.array([c[0] for c in out]), out)
        return self._cands[chave]

    def _P_n(self, g, f, n):
        chave = (g, f, n, self.hom)
        if chave not in self._Pn:
            self._Pn[chave] = np.cumsum(np.linalg.matrix_power(self.m.P_de(g, f, self.hom), n), axis=1)
        return self._Pn[chave]

    def _valores(self, g, f, estados, u):
        """Atraso (min) por quantil u dentro de cada estado (vetorizado)."""
        out = np.empty(len(estados))
        for e in range(K):
            sel = estados == e
            if sel.any():
                out[sel] = self._quantis(g, f, e, u[sel])
        return out

    def _quantis(self, g, f, e, u):
        v = self.m.valores.get((g, f, e))
        if v is None or len(v) < 20:
            v = np.sort(np.concatenate([x for (gg, ff, ee), x in self.m.valores.items() if ee == e]))
        return v[np.minimum((u * len(v)).astype(int), len(v) - 1)]

    def _atrasos_viagem(self, g, hora_dep, sb, sa, n, rng, trip=None):
        """Sorteia (atraso no embarque, atraso na saída) de um autocarro, para n réplicas."""
        f = franja_de(hora_dep / 60)
        ini = self.m.inicial.get((g, f, int(min(sb // 10, 4))))
        if ini is None:
            ini = np.full(K, 1 / K)
        e_b = np.searchsorted(np.cumsum(ini), rng.random(n) * 0.999999)
        cum = self._P_n(g, f, int(sa - sb))
        e_a = (rng.random(n)[:, None] * 0.999999 > cum[e_b]).sum(axis=1)
        u = rng.random(n)
        return self._valores(g, f, e_b, u), self._valores(g, f, e_a, u)

    # -- uma rota completa
    def simular(self, plano: list[Perna], hora_saida: float, n: int = 5000,
                grupo: str = "util", seed: int | None = None, detalhe: bool = False,
                flexivel: bool = False):
        """
        Devolve a hora de chegada (min desde a meia-noite) em cada réplica (np.inf se
        não houver autocarro). Política rígida (por omissão): só serve a linha
        planeada. Flexível: serve qualquer linha que vá da mesma paragem à mesma
        paragem de saída. Com detalhe=True devolve também, por perna de
        autocarro, a espera e se o autocarro apanhado foi o planeado.
        """
        rng = np.random.default_rng(seed)
        t = np.full(n, float(hora_saida))
        info = []
        for p in plano:
            if p.tipo == "pe":
                t = t + p.minutos
                continue
            horas, cands = self.candidatos(None if flexivel else p.linha, p.de, p.para)
            lo = np.searchsorted(horas, np.nanmin(t[np.isfinite(t)]) - JANELA_ANTES) if np.isfinite(t).any() else 0
            hi = np.searchsorted(horas, np.nanmax(t[np.isfinite(t)]) + JANELA_DEPOIS) if np.isfinite(t).any() else 0
            sel = cands[lo:hi]
            if not sel:
                t = np.full(n, np.inf)
                continue
            dep = np.empty((n, len(sel)))
            arr = np.empty((n, len(sel)))
            for c, (h_dep, h_arr, trip, sb, sa) in enumerate(sel):
                d_b, d_a = self._atrasos_viagem(grupo, h_dep, sb, sa, n, rng, trip=trip)
                dep[:, c] = h_dep + d_b
                # o percurso dentro do autocarro nunca demora menos de metade do programado
                arr[:, c] = np.maximum(h_arr + d_a, dep[:, c] + 0.5 * (h_arr - h_dep))
            dep_ok = np.where(dep >= t[:, None], dep, np.inf)
            esc = dep_ok.argmin(axis=1)
            linha_idx = np.arange(n)
            apanhou = np.isfinite(dep_ok[linha_idx, esc])
            if detalhe:
                planeada = np.array([s[2] == p.trip_planeada for s in sel])
                info.append({"espera": np.where(apanhou, dep_ok[linha_idx, esc] - t, np.nan),
                             "planeado": np.where(apanhou, planeada[esc], False),
                             "linha": p.linha})
            t = np.where(apanhou & np.isfinite(t), arr[linha_idx, esc], np.inf)
        return (t, info) if detalhe else t


def prob_a_horas(chegadas: np.ndarray, prazo: float) -> float:
    return float(np.mean(chegadas <= prazo))


def stop_seq_de(stop_times) -> dict:
    """{(trip_id, stop_id): stop_sequence} (1.ª ocorrência da paragem na viagem)."""
    d = {}
    for trip, stop, seq in zip(stop_times["trip_id"], stop_times["stop_id"].astype(str), stop_times["stop_sequence"]):
        d.setdefault((trip, stop), seq)
    return d


# ---------------------------------------------------------------------------
# Repetição com dados reais (validação): o que teria acontecido num dia concreto
# ---------------------------------------------------------------------------
def atrasos_do_dia(passagens_dia) -> dict:
    """{trip_id: (stop_sequences ordenadas, atrasos em min)} das passagens boas de um dia."""
    d = {}
    for trip, g in passagens_dia.dropna(subset=["atraso_min"]).groupby("trip_id"):
        g = g.sort_values("stop_sequence")
        d[trip] = (g["stop_sequence"].to_numpy(), g["atraso_min"].to_numpy())
    return d


def _atraso_obs(atrasos, trip, seq, max_dist=5):
    """Atraso observado da viagem na paragem `seq` (ou na paragem observada mais próxima, até 5)."""
    if trip not in atrasos:
        return None
    s, a = atrasos[trip]
    k = np.argmin(np.abs(s - seq))
    return a[k] if abs(s[k] - seq) <= max_dist else None


def replay_real(sim: Simulador, plano: list[Perna], hora_saida: float, atrasos: dict,
                flexivel: bool = False):
    """
    Aplica as mesmas regras do simulador, mas com os atrasos REAIS observados num dia
    (`atrasos` = atrasos_do_dia(...)). Quando falta uma paragem, usa o atraso da mesma
    viagem na paragem observada mais próxima. Devolve a hora de chegada, ou None
    quando um autocarro que podia ser decisivo não foi observado nesse dia.
    """
    t = float(hora_saida)
    for p in plano:
        if p.tipo == "pe":
            t += p.minutos
            continue
        horas, cands = sim.candidatos(None if flexivel else p.linha, p.de, p.para)
        lo, hi = np.searchsorted(horas, t - JANELA_ANTES), np.searchsorted(horas, t + JANELA_DEPOIS)
        obs, falta = [], []
        for h_dep, h_arr, trip, sb, sa in cands[lo:hi]:
            db, da = _atraso_obs(atrasos, trip, sb), _atraso_obs(atrasos, trip, sa)
            if db is None or da is None:
                falta.append(h_dep)
            else:
                obs.append((h_dep + db, max(h_arr + da, h_dep + db + 0.5 * (h_arr - h_dep))))
        validos = [x for x in obs if x[0] >= t]
        if not validos:
            return None
        dep, arr = min(validos)
        # um autocarro não observado, programado perto, podia ter passado antes: indecidível
        if any(t - 5 <= h <= dep + 2 for h in falta):
            return None
        t = arr
    return t