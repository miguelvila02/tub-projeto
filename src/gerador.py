"""
Gerador de atrasos APRENDIDO para a simulação de Monte Carlo e para o MDP.

A cadeia de Markov (notebook 05) sorteia os atrasos com uma matriz igual para todas as paragens
(só muda com a franja e o tipo de dia). O notebook 09 mostrou que saber ONDE o autocarro está
(paragem, posição na viagem, tempo planeado até ao destino) reduz o erro para metade.
Aqui esse conhecimento passa para a simulação:

  1. atraso ao EMBARCAR na paragem sb:  distribuição aprendida por regressão de quantis
     (gradient boosting) com a paragem, a linha, a hora, o tipo de dia e a posição na viagem;
  2. variação do atraso até SAIR em sa:  distribuição aprendida, condicionada ao atraso ao embarcar,
     ao número de paragens e ao tempo planeado entre as duas, e às paragens e linha.

Cada distribuição é dada por 11 quantis (2 %, 10 %, …, 90 %, 98 %); sorteia-se interpolando.
Só usa variáveis conhecidas ANTES da viagem (sem tempo real), para poder simular o futuro.

Uso:
    gen = GeradorAprendido().ajustar(passagens, corte)
    sim = SimuladorAprendido(rede, modelo_markov, SEQ, gen)     # mesma interface que Simulador
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from aprendizagem import codificar, FRANJA_COD
from markov import GRUPO, franja_de
from simulacao import Simulador

NIVEIS = np.array([0.02, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.98])
GRELHA = np.array([-3.0, -1.0, 0.0, 1.0, 2.0, 3.0, 5.0, 8.0, 12.0, 18.0, 25.0])   # atraso ao embarcar (min)
SALTOS = (1, 2, 3, 5, 8, 12, 16, 20, 25, 30, 40)
VARS_EMB = ["min_dia", "fds", "franja_c", "seq", "enc_stop", "enc_linha"]
VARS_VAR = ["atraso", "n", "plan_min", "min_dia", "fds", "franja_c", "seq", "enc_de", "enc_para", "enc_linha_t"]
K_SUAVE = 20


def _base(passagens: pd.DataFrame) -> pd.DataFrame:
    p = passagens[passagens["qualidade"] == "boa"].dropna(subset=["atraso_min"]).copy()
    p["data"] = pd.to_datetime(p["data"]).dt.date
    p["grupo"] = p["tipo_dia"].map(GRUPO)
    hh = pd.to_datetime(p["hora_horario"])
    p["h_plan"] = hh.dt.hour * 60 + hh.dt.minute + hh.dt.second / 60
    p["franja"] = (p["h_plan"] / 60).map(franja_de)
    p["min_dia"] = p["h_plan"]
    p["fds"] = (p["grupo"] != "util").astype(int)
    p["franja_c"] = p["franja"].map(FRANJA_COD)
    p["stop"] = p["stop_id"].astype(str)
    p["linha"] = p["linha"].astype(str)
    p["seq"] = p["stop_sequence"]
    return p.sort_values(["data", "trip_id", "stop_sequence"]).reset_index(drop=True)


def _tabela(tr: pd.DataFrame, chaves: list, alvo: str):
    """Média suavizada do alvo por chaves (para usar na simulação)."""
    glob = tr[alvo].mean()
    g = tr.groupby(chaves)[alvo].agg(["sum", "count"])
    return ((g["sum"] + K_SUAVE * glob) / (g["count"] + K_SUAVE)).to_dict(), glob


def _pares(p: pd.DataFrame) -> pd.DataFrame:
    partes = []
    g = p.groupby(["data", "trip_id"], sort=False)
    for k in SALTOS:
        q = p.copy()
        q["para"] = g["stop"].shift(-k)
        q["atraso_seg"] = g["atraso_min"].shift(-k)
        q["h_plan_seg"] = g["h_plan"].shift(-k)
        q["seq_seg"] = g["seq"].shift(-k)
        q = q.dropna(subset=["atraso_seg", "seq_seg"])
        partes.append(q)
    d = pd.concat(partes, ignore_index=True)
    d["atraso"] = d["atraso_min"]
    d["n"] = d["seq_seg"] - d["seq"]
    d["plan_min"] = d["h_plan_seg"] - d["h_plan"]
    d["delta"] = d["atraso_seg"] - d["atraso"]
    d["taxa"] = d["delta"] / d["n"].clip(lower=1)
    return d[(d["n"] > 0) & (d["plan_min"] > 0)].reset_index(drop=True)


class GeradorAprendido:
    def __init__(self, max_iter: int = 200, subamostra: int = 400_000, seed: int = 0):
        self.max_iter, self.subamostra, self.seed = max_iter, subamostra, seed
        self.m_emb, self.m_var = [], []

    def _modelos(self, X, y):
        out = []
        for a in NIVEIS:
            m = HistGradientBoostingRegressor(loss="quantile", quantile=a, max_iter=self.max_iter, learning_rate=0.1,
                                              max_leaf_nodes=63, min_samples_leaf=100, random_state=self.seed)
            out.append(m.fit(X, y))
        return out

    def ajustar(self, passagens: pd.DataFrame, corte):
        p = _base(passagens)
        treino = p["data"] <= corte
        # --- 1. atraso ao embarcar
        p = codificar(p, ["stop", "franja", "grupo"], "atraso_min", "enc_stop", treino, K_SUAVE)
        p = codificar(p, ["linha", "franja", "grupo"], "atraso_min", "enc_linha", treino, K_SUAVE)
        tr = p[treino]
        self.t_stop, self.g_stop = _tabela(tr, ["stop", "franja", "grupo"], "atraso_min")
        self.t_linha, self.g_linha = _tabela(tr, ["linha", "franja", "grupo"], "atraso_min")
        rng = np.random.default_rng(self.seed)
        i = rng.permutation(len(tr))[: self.subamostra]
        self.m_emb = self._modelos(tr[VARS_EMB].to_numpy(float)[i], tr["atraso_min"].to_numpy()[i])
        # --- 2. variação do atraso entre embarcar e sair
        d = _pares(p[["data", "trip_id", "stop", "seq", "linha", "franja", "grupo", "min_dia", "fds", "franja_c",
                      "atraso_min", "h_plan"]])
        tr_d = d["data"] <= corte
        d = codificar(d, ["stop", "franja", "grupo"], "taxa", "enc_de", tr_d, K_SUAVE)
        d = codificar(d, ["para", "franja", "grupo"], "taxa", "enc_para", tr_d, K_SUAVE)
        d = codificar(d, ["linha", "franja", "grupo"], "taxa", "enc_linha_t", tr_d, K_SUAVE)
        trd = d[tr_d]
        self.t_de, self.g_taxa = _tabela(trd, ["stop", "franja", "grupo"], "taxa")
        self.t_para, _ = _tabela(trd.rename(columns={"stop": "_s", "para": "stop"}), ["stop", "franja", "grupo"], "taxa")
        self.t_linha_t, _ = _tabela(trd, ["linha", "franja", "grupo"], "taxa")
        i = rng.permutation(len(trd))[: self.subamostra]
        self.m_var = self._modelos(trd[VARS_VAR].to_numpy(float)[i], trd["delta"].to_numpy()[i])
        self.pares_teste = d[~tr_d].reset_index(drop=True)      # para avaliar o realismo
        self.base_teste = p[~treino].reset_index(drop=True)
        return self

    # -- quantis previstos (ordenados, para não se cruzarem)
    def quantis_embarque(self, X: np.ndarray) -> np.ndarray:
        return np.sort(np.column_stack([m.predict(X) for m in self.m_emb]), axis=1)

    def quantis_variacao(self, X: np.ndarray) -> np.ndarray:
        return np.sort(np.column_stack([m.predict(X) for m in self.m_var]), axis=1)

    # -- linhas de variáveis a partir de (paragens, linha, hora, grupo)
    def linhas_embarque(self, de, linha, dep, seq, g):
        f = franja_de(dep / 60)
        return [dep, int(g != "util"), FRANJA_COD[f], seq,
                self.t_stop.get((de, f, g), self.g_stop), self.t_linha.get((linha, f, g), self.g_linha)]

    def linhas_variacao(self, de, para, linha, dep, chegada, sb, sa, g):
        f = franja_de(dep / 60)
        fixo = [sa - sb, chegada - dep, dep, int(g != "util"), FRANJA_COD[f], sb,
                self.t_de.get((de, f, g), self.g_taxa), self.t_para.get((para, f, g), self.g_taxa),
                self.t_linha_t.get((linha, f, g), self.g_taxa)]
        return [[a] + fixo for a in GRELHA]


def sortear(curvas: np.ndarray, u: np.ndarray) -> np.ndarray:
    """Valor no quantil u de cada curva (linhas de `curvas` = quantis em NIVEIS), por interpolação linear."""
    j = np.clip(np.searchsorted(NIVEIS, u) - 1, 0, len(NIVEIS) - 2)
    w = np.clip((u - NIVEIS[j]) / (NIVEIS[j + 1] - NIVEIS[j]), -0.25, 1.25)   # extrapola um pouco nas caudas
    r = np.arange(len(u))
    return curvas[r, j] + w * (curvas[r, j + 1] - curvas[r, j])


class SimuladorAprendido(Simulador):
    """Simulador igual ao da Fase 6, mas com os atrasos sorteados pelo GeradorAprendido."""

    def __init__(self, rede, modelo, stop_seq: dict, gerador: GeradorAprendido):
        super().__init__(rede, modelo, stop_seq)
        self.gen = gerador
        self._info = {}        # (trip, sb, sa) -> (dep, chegada, de, para)
        self._cb, self._ca = {}, {}
        self.atraso_fixo = {}  # trip -> atraso ao embarcar conhecido (anunciado), ou {seq: atraso} do feed

    def candidatos(self, linha, de, para):
        novo = (linha, de, para) not in self._cands
        horas, out = super().candidatos(linha, de, para)
        if novo:
            for dep, chegada, trip, sb, sa in out:
                self._info.setdefault((trip, sb, sa), (dep, chegada, de, para))
        return horas, out

    def _prefetch(self, g):
        """Calcula, de uma só vez, os quantis de todos os autocarros registados e ainda sem cache."""
        falta = [k for k in self._info if (k[0], k[1], g) not in self._cb or (k + (g,)) not in self._ca]
        if not falta:
            return
        lb, lv = [], []
        for trip, sb, sa in falta:
            dep, chegada, de, para = self._info[(trip, sb, sa)]
            linha = str(self.rede.linha_da_viagem[trip])
            lb.append(self.gen.linhas_embarque(de, linha, dep, sb, g))
            lv.extend(self.gen.linhas_variacao(de, para, linha, dep, chegada, sb, sa, g))
        qb = self.gen.quantis_embarque(np.array(lb, float))
        qv = self.gen.quantis_variacao(np.array(lv, float)).reshape(len(falta), len(GRELHA), len(NIVEIS))
        for i, (trip, sb, sa) in enumerate(falta):
            self._cb[(trip, sb, g)] = qb[i]
            self._ca[(trip, sb, sa, g)] = qv[i]

    def _atrasos_viagem(self, g, hora_dep, sb, sa, n, rng, trip=None):
        if trip is None or (trip, sb, sa) not in self._info:
            return super()._atrasos_viagem(g, hora_dep, sb, sa, n, rng)
        if (trip, sb, sa, g) not in self._ca:
            self._prefetch(g)
        qb, qv = self._cb[(trip, sb, g)], self._ca[(trip, sb, sa, g)]
        d_b = sortear(np.broadcast_to(qb, (n, len(NIVEIS))), rng.random(n))
        fx = self.atraso_fixo.get(trip)
        if fx is not None:
            if isinstance(fx, dict):                      # previsões do feed em tempo real
                if sb < fx["_min"]:
                    d_b = np.full(n, -999.0)              # já passou nesta paragem: não serve
                else:
                    perto = [s for s in fx if s != "_min" and abs(s - sb) <= 3]
                    if perto:
                        d_b = np.full(n, float(fx[min(perto, key=lambda s: abs(s - sb))]))
            else:
                d_b = np.full(n, float(fx))
        # curva da variação para o atraso ao embarcar de cada réplica (interpolação na grelha)
        k = np.clip(np.searchsorted(GRELHA, d_b) - 1, 0, len(GRELHA) - 2)
        w = np.clip((d_b - GRELHA[k]) / (GRELHA[k + 1] - GRELHA[k]), 0, 1)[:, None]
        curvas = (1 - w) * qv[k] + w * qv[k + 1]
        delta = sortear(curvas, rng.random(n))
        return d_b, d_b + delta


# ---------------------------------------------------------------------------
# Avaliação do realismo: distribuições sorteadas vs. valores reais (dias de teste)
# ---------------------------------------------------------------------------
def crps_amostras(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """CRPS por linha a partir de amostras X (linhas × M): E|X − y| − ½ E|X − X'|. Menor é melhor."""
    a = np.abs(X - y[:, None]).mean(1)
    b = np.abs(X - X[:, np.random.default_rng(0).permutation(X.shape[1])]).mean(1)
    return a - 0.5 * b


def resumo_amostras(X: np.ndarray, y: np.ndarray) -> dict:
    lo, hi = np.percentile(X, [10, 90], axis=1)
    return {"cobertura 80 % (%)": 100 * np.mean((y >= lo) & (y <= hi)),
            "erro da mediana (min)": np.mean(np.abs(np.median(X, 1) - y)),
            "CRPS (min)": crps_amostras(X, y).mean()}


def amostras_embarque_markov(modelo, d: pd.DataFrame, M: int, rng) -> np.ndarray:
    from markov import K
    out = np.empty((len(d), M))
    sim = Simulador(None, modelo, {})
    for (g, f, b), idx in d.groupby(["grupo", "franja", np.minimum(d["seq"] // 10, 4)]).indices.items():
        ini = modelo.inicial.get((g, f, int(b)))
        ini = np.full(K, 1 / K) if ini is None else ini
        e = np.searchsorted(np.cumsum(ini), rng.random(len(idx) * M) * 0.999999)
        out[idx] = sim._valores(g, f, e, rng.random(len(idx) * M)).reshape(len(idx), M)
    return out


def amostras_variacao_markov(modelo, d: pd.DataFrame, M: int, rng) -> np.ndarray:
    from markov import estado_de
    out = np.empty((len(d), M))
    sim = Simulador(None, modelo, {})
    e_b = estado_de(d["atraso"].to_numpy())
    for (g, f, n), idx in d.groupby(["grupo", "franja", "n"]).indices.items():
        cum = sim._P_n(g, f, int(n))
        e_a = (rng.random((len(idx), M, 1)) * 0.999999 > cum[e_b[idx]][:, None, :]).sum(-1)
        out[idx] = sim._valores(g, f, e_a.ravel(), rng.random(len(idx) * M)).reshape(len(idx), M)
    return out


def amostras_aprendidas(curvas: np.ndarray, M: int, rng) -> np.ndarray:
    R = len(curvas)
    return sortear(np.repeat(curvas, M, axis=0), rng.random(R * M)).reshape(R, M)