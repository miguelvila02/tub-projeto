"""
Cadeia de Markov dos atrasos (Fase 5).

Estado = nível de atraso de um autocarro numa paragem. A cadeia avança uma
paragem de cada vez ao longo da mesma viagem: X_k = estado na k-ésima paragem.

    P[i, j] = P(X_{k+1} = j | X_k = i)

Há duas versões:
  * homogénea     -> uma só matriz P para todos os momentos;
  * não homogénea -> uma matriz por (grupo de dia, franja horária), porque a
                     dinâmica na ponta da tarde não é a mesma que às 7h.

Uso típico:
    from markov import transicoes, estimar, Modelo
    pares = transicoes(passagens)               # pares (paragem k, paragem k+1)
    m = Modelo.ajustar(pares[pares.data <= CORTE])
    m.P_de("util", "ponta_tarde")                # matriz dessa franja
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Estados e franjas
# ---------------------------------------------------------------------------
LIMITES = [-np.inf, -1.0, 3.0, 8.0, np.inf]               # minutos
ESTADOS = ["adiantado", "a tempo", "atraso ligeiro", "atraso grave"]
ESTADOS_CURTOS = ["adiant.", "a tempo", "ligeiro", "grave"]
DESC_ESTADOS = ["< −1 min", "−1 a +3 min", "+3 a +8 min", "> +8 min"]
K = len(ESTADOS)

GRUPO = {"util": "util", "sabado": "fds", "domingo_feriado": "fds"}
NOME_GRUPO = {"util": "dia útil", "fds": "fim de semana / feriado"}

# Franjas temáticas, escolhidas a partir do perfil de atraso dos dias úteis
FRANJAS = ["manha_cedo", "ponta_manha", "tarde", "ponta_tarde"]
NOME_FRANJA = {"manha_cedo": "manhã cedo (<8h)", "ponta_manha": "ponta da manhã (8h–12h)",
               "tarde": "tarde (16h–17h, ≥19h)", "ponta_tarde": "ponta da tarde (17h–19h)"}


def franja_de(hora: pd.Series | float):
    """Franja temática a partir da hora decimal (ex.: 17.5 = 17h30)."""
    h = np.asarray(hora, dtype=float)
    f = np.where(h < 8, "manha_cedo",
        np.where(h < 12, "ponta_manha",
        np.where((h >= 17) & (h < 19), "ponta_tarde", "tarde")))
    return f if f.ndim else str(f)


def estado_de(atraso_min) -> np.ndarray:
    """Índice do estado (0..K-1) de cada atraso em minutos."""
    return np.digitize(np.asarray(atraso_min, dtype=float), LIMITES[1:-1])


# ---------------------------------------------------------------------------
# Dados: pares de paragens consecutivas
# ---------------------------------------------------------------------------
def transicoes(passagens: pd.DataFrame, passo: int = 1, so_boas: bool = True) -> pd.DataFrame:
    """
    Uma linha por par (paragem k, paragem k+passo) da mesma viagem, no mesmo dia.
    Só entram pares em que as duas paragens foram observadas e são de facto
    `passo` paragens seguidas no horário (sem saltos por falhas do feed).
    Inclui também o estado na paragem anterior (k-1), para o teste de ordem.
    """
    p = passagens
    if so_boas:
        p = p[p["qualidade"] == "boa"]
    p = p.dropna(subset=["atraso_min"]).sort_values(["data", "trip_id", "stop_sequence"])
    g = p.groupby(["data", "trip_id"], sort=False)
    seg = g[["stop_sequence", "atraso_min", "stop_id"]].shift(-passo)
    ant = g[["stop_sequence", "atraso_min"]].shift(1)
    ok = seg["stop_sequence"] == p["stop_sequence"] + passo
    hora = p["hora_real"].dt.hour + p["hora_real"].dt.minute / 60
    df = pd.DataFrame({
        "data": pd.to_datetime(p["data"]).dt.date,
        "trip_id": p["trip_id"], "linha": p["linha"],
        "grupo": p["tipo_dia"].map(GRUPO), "tipo_dia": p["tipo_dia"],
        "hora": hora, "franja": franja_de(hora),
        "seq": p["stop_sequence"], "de": p["stop_id"].astype(str), "para": seg["stop_id"],
        "atraso": p["atraso_min"], "atraso_seg": seg["atraso_min"],
        "atraso_ant": ant["atraso_min"].where(ant["stop_sequence"] == p["stop_sequence"] - 1),
    })[ok.values].reset_index(drop=True)
    df["e"] = estado_de(df["atraso"])
    df["e_seg"] = estado_de(df["atraso_seg"])
    df["e_ant"] = np.where(df["atraso_ant"].notna(), estado_de(df["atraso_ant"].fillna(0)), -1)
    return df


# ---------------------------------------------------------------------------
# Estimação
# ---------------------------------------------------------------------------
def contar(pares: pd.DataFrame) -> np.ndarray:
    n = np.zeros((K, K))
    np.add.at(n, (pares["e"].to_numpy(), pares["e_seg"].to_numpy()), 1)
    return n


def estimar(pares: pd.DataFrame, alfa: float = 0.5) -> np.ndarray:
    """Máxima verosimilhança com suavização de Laplace (alfa pseudo-contagens por célula)."""
    n = contar(pares) + alfa
    return n / n.sum(axis=1, keepdims=True)


def bootstrap_ic(pares: pd.DataFrame, b: int = 200, nivel: float = 0.95, seed: int = 0):
    """
    IC por bootstrap de viagens (reamostra viagens inteiras, não pares, porque
    os pares da mesma viagem não são independentes). Devolve (inferior, superior).
    """
    rng = np.random.default_rng(seed)
    chave = pares["data"].astype(str) + "|" + pares["trip_id"].astype(str)
    codigos, uniq = pd.factorize(chave)
    # contagens por viagem, para reamostrar depressa
    por_viagem = np.zeros((len(uniq), K, K))
    np.add.at(por_viagem, (codigos, pares["e"].to_numpy(), pares["e_seg"].to_numpy()), 1)
    amostras = np.empty((b, K, K))
    for r in range(b):
        idx = rng.integers(0, len(uniq), len(uniq))
        n = por_viagem[idx].sum(axis=0) + 0.5
        amostras[r] = n / n.sum(axis=1, keepdims=True)
    a = (1 - nivel) / 2
    return np.quantile(amostras, a, axis=0), np.quantile(amostras, 1 - a, axis=0)


# ---------------------------------------------------------------------------
# Propriedades da cadeia
# ---------------------------------------------------------------------------
def estacionaria(P: np.ndarray) -> np.ndarray:
    """π tal que π P = π, Σπ = 1 (vetor próprio esquerdo do valor próprio 1)."""
    w, v = np.linalg.eig(P.T)
    pi = np.real(v[:, np.argmin(np.abs(w - 1))])
    return pi / pi.sum()


def passos_ate(P: np.ndarray, alvo: int | list[int]) -> np.ndarray:
    """
    Número esperado de paragens até chegar pela primeira vez a `alvo`, a partir de
    cada estado (0 para os estados-alvo). Resolve (I − Q) m = 1, com Q = P restrita
    aos estados que não são alvo.
    """
    alvo = [alvo] if isinstance(alvo, int) else list(alvo)
    outros = [i for i in range(len(P)) if i not in alvo]
    Q = P[np.ix_(outros, outros)]
    m = np.linalg.solve(np.eye(len(outros)) - Q, np.ones(len(outros)))
    res = np.zeros(len(P))
    res[outros] = m
    return res


def teste_ordem(pares: pd.DataFrame) -> dict:
    """
    Teste da razão de verosimilhanças (G²): H0 = cadeia de 1.ª ordem
    (o estado em k-1 não acrescenta nada a k para prever k+1) contra 2.ª ordem.
    """
    from scipy.stats import chi2
    d = pares[pares["e_ant"] >= 0]
    n3 = np.zeros((K, K, K))
    np.add.at(n3, (d["e_ant"].to_numpy(), d["e"].to_numpy(), d["e_seg"].to_numpy()), 1)
    n_ij = n3.sum(axis=2, keepdims=True)          # (i, j)
    n_jk = n3.sum(axis=0, keepdims=True)          # (j, k)
    n_j = n3.sum(axis=(0, 2), keepdims=True)      # j
    with np.errstate(divide="ignore", invalid="ignore"):
        termo = n3 * np.log((n3 * n_j) / (n_ij * n_jk))
    g2 = 2 * np.nansum(termo)
    gl = K * (K - 1) ** 2
    return {"G2": g2, "gl": gl, "p": chi2.sf(g2, gl), "n": int(n3.sum())}


# ---------------------------------------------------------------------------
# Modelo completo (homogéneo + por franja) e previsão
# ---------------------------------------------------------------------------
@dataclass
class Modelo:
    P: np.ndarray                                   # homogénea
    P_franja: dict = field(default_factory=dict)    # (grupo, franja) -> P
    n_franja: dict = field(default_factory=dict)    # (grupo, franja) -> nº de pares
    centros: np.ndarray | None = None               # valor (min) que representa cada estado
    centros_franja: dict = field(default_factory=dict)
    valores: dict = field(default_factory=dict)     # (grupo, franja, estado) -> atrasos observados
    inicial: dict = field(default_factory=dict)     # (grupo, franja, bloco de seq) -> distribuição

    @classmethod
    def ajustar(cls, pares: pd.DataFrame, min_pares: int = 300) -> "Modelo":
        m = cls(P=estimar(pares))
        m.centros = np.array([pares.loc[pares["e"] == i, "atraso"].median() for i in range(K)])
        for (g, f), d in pares.groupby(["grupo", "franja"]):
            m.n_franja[(g, f)] = len(d)
            if len(d) >= min_pares:
                m.P_franja[(g, f)] = estimar(d)
                m.centros_franja[(g, f)] = np.array(
                    [d.loc[d["e"] == i, "atraso"].median() if (d["e"] == i).any() else m.centros[i]
                     for i in range(K)])
            for i in range(K):
                v = d.loc[d["e"] == i, "atraso"].to_numpy()
                if len(v):
                    m.valores[(g, f, i)] = np.sort(v)
            # distribuição do estado por posição na viagem (para o 1.º autocarro de uma simulação)
            bloco = np.minimum(d["seq"] // 10, 4)
            for bq, dd in d.groupby(bloco):
                c = np.bincount(dd["e"], minlength=K) + 0.5
                m.inicial[(g, f, int(bq))] = c / c.sum()
        return m

    def P_de(self, grupo: str, franja: str, homogenea: bool = False) -> np.ndarray:
        if homogenea:
            return self.P
        return self.P_franja.get((grupo, franja), self.P)

    def centros_de(self, grupo, franja, homogenea=False):
        if homogenea:
            return self.centros
        return self.centros_franja.get((grupo, franja), self.centros)

    def prever(self, pares: pd.DataFrame, passos: int = 1, homogenea: bool = False) -> np.ndarray:
        """Distribuição prevista do estado `passos` paragens à frente, para cada linha de `pares`."""
        out = np.empty((len(pares), K))
        e = pares["e"].to_numpy()
        for (g, f), idx in pares.groupby(["grupo", "franja"]).indices.items():
            Pn = np.linalg.matrix_power(self.P_de(g, f, homogenea), passos)
            out[idx] = Pn[e[idx]]
        return out

    def valor_esperado(self, pares, dist, homogenea=False) -> np.ndarray:
        """Converte a distribuição de estados num atraso (min): Σ p_j · centro_j."""
        out = np.empty(len(pares))
        for (g, f), idx in pares.groupby(["grupo", "franja"]).indices.items():
            out[idx] = dist[idx] @ self.centros_de(g, f, homogenea)
        return out

    def amostrar_valor(self, grupo, franja, estado, u):
        """Atraso (min) no `estado`, pelo quantil u ∈ [0,1) dos atrasos observados nesse estado."""
        v = self.valores.get((grupo, franja, estado))
        if v is None or not len(v):
            v = np.concatenate([x for (g, f, e), x in self.valores.items() if e == estado])
            v.sort()
        return v[min(int(u * len(v)), len(v) - 1)]


# ---------------------------------------------------------------------------
# Métricas de avaliação (iguais para todos os modelos)
# ---------------------------------------------------------------------------
def metricas_estado(dist: np.ndarray, real: np.ndarray) -> dict:
    """Log-loss, Brier e taxa de acerto (estado mais provável) de previsões de estado."""
    p_real = np.clip(dist[np.arange(len(real)), real], 1e-12, 1)
    um = np.zeros_like(dist)
    um[np.arange(len(real)), real] = 1
    return {"log-loss": -np.mean(np.log(p_real)),
            "Brier": np.mean(np.sum((dist - um) ** 2, axis=1)),
            "acerto (%)": 100 * np.mean(dist.argmax(axis=1) == real)}


def metricas_valor(prev: np.ndarray, real: np.ndarray) -> dict:
    e = prev - real
    return {"MAE (min)": np.mean(np.abs(e)), "RMSE (min)": np.sqrt(np.mean(e ** 2)),
            "viés (min)": np.mean(e)}