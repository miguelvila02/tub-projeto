"""
Extensão MDP (Fase 7): decidir em cada paragem em vez de seguir um plano fixo.

O A* devolve um PLANO feito com o horário. Um passageiro real decide pelo caminho:
se o autocarro já passou, apanha outro; se está em cima da hora, talvez vá a pé.
Aqui isso formaliza-se como um processo de decisão de Markov de horizonte finito:

  estado      s = (p, t, c): paragem p, minuto t (de t0 até ao prazo) e, com orçamento
              de caminhada, c = minutos já andados desde o último autocarro
  ações       esperar 1 min                         -> (p, t+1, c)
              andar até uma paragem vizinha q (w min) -> (q, t+w, c+w)   [se c+w <= W]
              apanhar o PRIMEIRO autocarro, de qualquer linha, que vá de p a s
                                                    -> (s, t', 0), t' aleatório
  transições  hora de passagem em p e de chegada a s sorteadas com a cadeia de Markov
              (as mesmas regras do simulador: autocarros adiantados que já passaram não
              servem, um anterior atrasado serve), K amostras por par (p, s)
  recompensa  1 se estiver numa paragem de destino até ao prazo, 0 caso contrário

V(p, t, c) = P(chegar a horas) sob a política ótima. Como todas as ações fazem o tempo
avançar, o grafo de estados é acíclico e resolve-se EXATAMENTE por backward induction
(do último minuto para o primeiro), sem iterar até convergir.

Uso:
    par = corredor(rede, [origem], destinos)
    M = MDP(rede, sim, destinos, prazo=540, t0=460, paragens=par, caminhada=10)
    M.preparar(); M.resolver()
    M.valor(origem, 8 * 60 + 30), M.descrever(origem, 8 * 60 + 30)
    ok = M.simular_politica(origem, 8 * 60 + 30, n=2000)        # avaliação com amostras novas
    M.replay_politica(origem, 8 * 60 + 30, atrasos_do_dia(...))  # com os atrasos reais
"""
from __future__ import annotations

import math

import numpy as np

from gtfs import haversine_km
from simulacao import JANELA_ANTES, _atraso_obs


# ---------------------------------------------------------------------------
# Corredor: as paragens que vale a pena considerar entre origens e destinos
# ---------------------------------------------------------------------------
def corredor(rede, origens, destinos, folga_km: float = 1.5) -> set:
    """
    Paragens p dentro de uma "elipse" origem–destino para alguma origem o:
        d(o, p) + d(p, D) <= d(o, D) + folga_km
    (D = destino mais próximo). Reduz o MDP a centenas de paragens.
    """
    out = set(destinos) | set(origens)
    coord = {p: v[1:3] for p, v in rede.paragens.items()}
    dist_D = {p: min(haversine_km(*coord[p], *coord[d]) for d in destinos) for p in coord}
    for o in origens:
        base = dist_D[o] + folga_km
        for p in coord:
            if haversine_km(*coord[o], *coord[p]) + dist_D[p] <= base:
                out.add(p)
    return out


# ---------------------------------------------------------------------------
class MDP:
    def __init__(self, rede, sim, destinos, prazo: int, t0: int, paragens, k: int = 64,
                 grupo: str = "util", max_paragens_bus: int = 30, seed: int = 0,
                 caminhada="livre"):
        """
        rede, sim  : grafo.Rede e simulacao.Simulador (modelo de atrasos já ajustado)
        destinos   : paragens de destino;  prazo, t0: minutos desde a meia-noite
        paragens   : conjunto de paragens do MDP (ex.: corredor(...))
        k          : amostras da cadeia de Markov por ação de autocarro
        caminhada  : "livre"  — pode encadear caminhadas sem limite (até fazer tudo a pé);
                     W (int)  — no máximo W minutos a pé entre dois autocarros. Implementa-se
                                com camadas c = 0..W (minutos já andados desde o último
                                autocarro); apanhar um autocarro repõe c = 0.
        """
        assert caminhada == "livre" or (isinstance(caminhada, int) and caminhada >= 1)
        self.rede, self.sim = rede, sim
        self.destinos = set(destinos)
        self.prazo, self.t0 = int(prazo), int(t0)
        self.T = self.prazo - self.t0 + 1                   # minutos t0..prazo
        self.P = sorted(paragens)                           # ordenado: resultados reprodutíveis
        self.idx = {p: i for i, p in enumerate(self.P)}
        self.k, self.grupo, self.max_paragens_bus = k, grupo, max_paragens_bus
        self.rng = np.random.default_rng(seed)
        self.caminhada = caminhada
        self.L = 1 if caminhada == "livre" else caminhada + 1
        self.acoes_bus: dict = {}
        self.V = self.E = self.politica = None

    # -------------------------------------------------------------------------
    def _destinos_bus(self, p):
        """Paragens s (dentro do conjunto) servidas por algum autocarro que passa em p."""
        out = set()
        for _, trip, i in self.rede.partidas.get(p, []):
            for q, _, _ in self.rede.percurso[trip][i + 1: i + 1 + self.max_paragens_bus]:
                if q in self.idx and q != p:
                    out.add(q)
        return out

    def _amostras_chegada(self, p, s):
        """(T, K): minuto de chegada a s se o passageiro estiver em p no minuto t e apanhar
        o 1.º autocarro p→s (-1 = nenhum)."""
        horas, cands = self.sim.candidatos(None, p, s)
        t_grid = np.arange(self.t0, self.prazo + 1)
        lo = np.searchsorted(horas, self.t0 - JANELA_ANTES)
        hi = np.searchsorted(horas, self.prazo)
        sel = cands[lo:hi]
        if not sel:
            return None
        dep = np.empty((self.k, len(sel)))
        arr = np.empty((self.k, len(sel)))
        for c, (h_dep, h_arr, trip, sb, sa) in enumerate(sel):
            d_b, d_a = self.sim._atrasos_viagem(self.grupo, h_dep, sb, sa, self.k, self.rng, trip=trip)
            dep[:, c] = h_dep + d_b
            arr[:, c] = np.maximum(h_arr + d_a, dep[:, c] + 0.5 * (h_arr - h_dep))
        # para cada t, o primeiro autocarro com partida >= t
        valido = dep[None, :, :] >= t_grid[:, None, None]                # (T, K, C)
        dep_v = np.where(valido, dep[None, :, :], np.inf)
        esc = dep_v.argmin(axis=2)                                         # (T, K)
        ok = np.isfinite(np.take_along_axis(dep_v, esc[..., None], axis=2)[..., 0])
        chegada = np.take_along_axis(np.broadcast_to(arr, dep_v.shape), esc[..., None], axis=2)[..., 0]
        minuto = np.ceil(chegada).astype(np.int32)
        minuto = np.maximum(minuto, t_grid[:, None] + 1)                   # o tempo avança sempre
        return np.where(ok, minuto, -1)

    def preparar(self, verbose: bool = True):
        """Sorteia as K amostras de chegada de cada ação de autocarro (p → s)."""
        n = 0
        for p in self.P:
            if p in self.destinos:
                continue
            lst = []
            for s in sorted(self._destinos_bus(p)):
                a = self._amostras_chegada(p, s)
                if a is not None:
                    lst.append((s, a))
            self.acoes_bus[p] = lst
            n += len(lst)
        if verbose:
            f = lambda x: f"{x:,}".replace(",", " ")
            print(f"MDP: {f(len(self.P))} paragens × {self.T} minutos = {f(len(self.P) * self.T)} estados"
                  f"{f' × {self.L} camadas' if self.L > 1 else ''}; {f(n)} ações de autocarro "
                  f"(pares p→s) · {self.k} amostras cada")
        return self

    # -------------------------------------------------------------------------
    def resolver(self, tol: float = 0.005, penal_falha: int = 15):
        """
        Backward induction. V[c, i, j] = P(chegar a horas) na paragem P[i], minuto t0 + j,
        com c minutos já andados desde o último autocarro.
        Desempate: entre ações com P a menos de `tol` da melhor, escolhe a de menor hora
        esperada de chegada E (falhar conta como prazo + penal_falha).
        """
        if not self.acoes_bus:
            self.preparar(verbose=False)
        nP, T, L = len(self.P), self.T, self.L
        livre = self.caminhada == "livre"
        V = np.zeros((L, nP, T + 1))                 # coluna T = depois do prazo (valor 0)
        E = np.full((L, nP, T + 1), float(self.prazo + penal_falha))
        pol = np.empty((L, nP, T), dtype=object)
        dest_idx = [self.idx[d] for d in sorted(self.destinos) if d in self.idx]
        V[:, dest_idx, :T] = 1.0
        E[:, dest_idx, :T] = self.t0 + np.arange(T)
        pe = {p: [(self.idx[q], int(math.ceil(w))) for q, w in self.rede.vizinhos_pe.get(p, []) if q in self.idx]
              for p in self.P}
        bus = {p: [(self.idx[s], a) for s, a in lst] for p, lst in self.acoes_bus.items()}
        for j in range(T - 1, -1, -1):
            for p in self.P:
                i = self.idx[p]
                if i in dest_idx:
                    for c in range(L):
                        pol[c, i, j] = ("chegou",)
                    continue
                # ações de autocarro: não dependem da camada (levam sempre à camada 0)
                cand_bus = []
                for s, a in bus.get(p, []):
                    m = a[j]
                    jj = np.where((m >= 0) & (m - self.t0 < T), m - self.t0, T)
                    cand_bus.append((V[0, s, jj].mean(), E[0, s, jj].mean(), ("bus", self.P[s])))
                for c in range(L):
                    cand = [(V[c, i, j + 1], E[c, i, j + 1], ("esperar",))] + cand_bus
                    for q, w in pe[p]:
                        cn = 0 if livre else c + w
                        if cn >= L:
                            continue                         # excede o orçamento de caminhada
                        jj = min(j + w, T)
                        cand.append((V[cn, q, jj], E[cn, q, jj], ("pe", self.P[q], w)))
                    vmax = max(x[0] for x in cand)
                    v, e, acao = min((x for x in cand if x[0] >= vmax - tol), key=lambda x: (x[1], -x[0]))
                    V[c, i, j], E[c, i, j], pol[c, i, j] = v, e, acao
        self.V, self.E, self.politica = V, E, pol
        return V

    # -------------------------------------------------------------------------
    def _j(self, t):
        return int(math.ceil(t)) - self.t0

    def valor(self, p, t, camada: int = 0) -> float:
        j = self._j(t)
        if j < 0:
            j = 0
        return 0.0 if j >= self.T else float(self.V[camada, self.idx[p], j])

    def chegada_esperada(self, p, t, camada: int = 0) -> float:
        j = max(self._j(t), 0)
        return float(self.prazo + 15) if j >= self.T else float(self.E[camada, self.idx[p], j])

    def acao(self, p, t, camada: int = 0):
        j = max(self._j(t), 0)
        return ("tarde",) if j >= self.T else self.politica[camada, self.idx[p], j]

    def descrever(self, p, t, camada: int = 0) -> str:
        a = self.acao(p, t, camada)
        if a[0] == "esperar":
            return "esperar 1 min"
        if a[0] == "pe":
            return f"ir a pé até {self.rede.nome(a[1])} ({a[2]} min)"
        if a[0] == "bus":
            return f"apanhar o 1.º autocarro para {self.rede.nome(a[1])}"
        return {"chegou": "chegou", "tarde": "já não chega a horas"}[a[0]]

    # -------------------------------------------------------------------------
    def simular_politica(self, origem, t_saida, n: int = 2000, seed: int = 0,
                         max_passos: int = 300, detalhe: bool = False):
        """
        Segue a política com AMOSTRAS NOVAS da cadeia de Markov (não as usadas para a
        resolver, para a avaliação não ser otimista). Devolve um vetor booleano
        "chegou a horas" por réplica; com detalhe=True também minutos a pé, nº de
        autocarros e o trajeto de cada réplica.
        """
        rng = np.random.default_rng(seed)
        p = np.array([origem] * n, dtype=object)
        t = np.full(n, float(math.ceil(t_saida)))
        camada = np.zeros(n, dtype=int)
        ativo = np.ones(n, dtype=bool)
        ok = np.zeros(n, dtype=bool)
        pe_min = np.zeros(n)
        autocarros = np.zeros(n, dtype=int)
        trajeto = [[] for _ in range(n)] if detalhe else None
        for _ in range(max_passos):
            if not ativo.any():
                break
            # chegou / já não chega
            for r in np.flatnonzero(ativo):
                if p[r] in self.destinos and t[r] <= self.prazo:
                    ok[r], ativo[r] = True, False
                elif t[r] > self.prazo:
                    ativo[r] = False
            grupos = {}
            for r in np.flatnonzero(ativo):
                grupos.setdefault((p[r], int(t[r]), camada[r]), []).append(r)
            # mesma ação para réplicas no mesmo estado; autocarros agrupados por (p, s)
            por_bus = {}
            for (pp, tt, cc), rs in grupos.items():
                a = self.acao(pp, tt, cc)
                rs = np.array(rs)
                if a[0] == "esperar":
                    t[rs] += 1
                elif a[0] == "pe":
                    t[rs] += a[2]
                    pe_min[rs] += a[2]
                    p[rs] = a[1]
                    camada[rs] = 0 if self.caminhada == "livre" else camada[rs] + a[2]
                    if detalhe:
                        for r in rs:
                            trajeto[r].append(f"a pé → {self.rede.nome(a[1])}")
                elif a[0] == "bus":
                    por_bus.setdefault((pp, a[1]), []).extend(rs.tolist())
                else:
                    ativo[rs] = False
            for (p0, s) in sorted(por_bus):
                sub = np.array(sorted(por_bus[(p0, s)]))
                horas, cands = self.sim.candidatos(None, p0, s)
                lo = np.searchsorted(horas, t[sub].min() - JANELA_ANTES)
                hi = np.searchsorted(horas, self.prazo + 30)
                sel = cands[lo:hi]
                if not sel:
                    ativo[sub] = False
                    continue
                dep = np.empty((len(sub), len(sel)))
                arr = np.empty((len(sub), len(sel)))
                for c, (h_dep, h_arr, trip, sb, sa) in enumerate(sel):
                    d_b, d_a = self.sim._atrasos_viagem(self.grupo, h_dep, sb, sa, len(sub), rng, trip=trip)
                    dep[:, c] = h_dep + d_b
                    arr[:, c] = np.maximum(h_arr + d_a, dep[:, c] + 0.5 * (h_arr - h_dep))
                dv = np.where(dep >= t[sub][:, None], dep, np.inf)
                e = dv.argmin(axis=1)
                rr = np.arange(len(sub))
                apanhou = np.isfinite(dv[rr, e])
                chegada = np.maximum(np.ceil(arr[rr, e]), t[sub] + 1)
                t[sub] = np.where(apanhou, chegada, np.inf)
                ativo[sub[~apanhou]] = False
                p[sub] = s
                camada[sub] = 0
                autocarros[sub] += 1
                if detalhe:
                    nome = self.rede.nome(s)
                    for r, ee, ap in zip(sub, e, apanhou):
                        if ap:
                            trajeto[r].append(f"linha {self.rede.linha_da_viagem[sel[ee][2]]} → {nome}")
        if detalhe:
            return ok, {"pe_min": pe_min, "autocarros": autocarros, "trajeto": trajeto}
        return ok

    def replay_politica(self, origem, t_saida, atrasos: dict, max_passos: int = 300):
        """
        Segue a política com os atrasos REAIS de um dia (atrasos = atrasos_do_dia(...)),
        com as mesmas regras de replay_real. Devolve True/False (chegou a horas ou não)
        ou None quando um autocarro que podia ser decisivo não foi observado.
        """
        p, t, camada = origem, float(math.ceil(t_saida)), 0
        for _ in range(max_passos):
            if p in self.destinos and t <= self.prazo:
                return True
            if t > self.prazo:
                return False
            a = self.acao(p, t, camada)
            if a[0] == "esperar":
                t += 1
            elif a[0] == "pe":
                t += a[2]
                p = a[1]
                camada = 0 if self.caminhada == "livre" else camada + a[2]
            elif a[0] == "bus":
                horas, cands = self.sim.candidatos(None, p, a[1])
                lo, hi = np.searchsorted(horas, t - JANELA_ANTES), np.searchsorted(horas, self.prazo + 30)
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
                if any(t - 5 <= h <= dep + 2 for h in falta):
                    return None
                t = max(math.ceil(arr), t + 1)
                p, camada = a[1], 0
            else:
                return False
        return None