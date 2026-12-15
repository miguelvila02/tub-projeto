"""
Aprendizagem automática sobre os atrasos dos TUB (extensão da Fase 6 das orientações).

Três tarefas, sempre com a mesma divisão cronológica (treino até 8/12, teste depois):

  A. prever o atraso n paragens à frente (comparável com a cadeia de Markov e o AR(1));
  B. prever o desvio (real − planeado) de cada passagem num troço;
  C. prever se uma passagem vai ser DESVIANTE (desvio > mediana + 3·MAD do troço e franja).

As variáveis só usam informação disponível no momento da previsão:
  - calendário: hora, dia da semana, tipo de dia, franja; meteorologia da hora;
  - histórico (só dias de treino): médias por troço/paragem/linha e franja ("target encoding");
    nos próprios dias de treino calculadas SEM o dia da linha (leave-one-day-out), para não haver batota;
  - tempo real: atraso do autocarro agora, desvio nos troços anteriores da mesma viagem,
    atraso médio da rede nos últimos 15 min e da mesma linha (outras viagens) nos últimos 30 min,
    desvio no mesmo troço por autocarros que o acabaram de fazer (últimos 60 min).

Uso:
    from aprendizagem import dados_trocos, dados_pares, VARS_TROCO, VARS_PAR, dividir
"""
from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd

from desvios import trocos, controlo_qualidade, mad, K_MAD
from markov import transicoes, GRUPO

CORTE = date(2026, 12, 8)
DIAS = {"seg": 0, "ter": 1, "qua": 2, "qui": 3, "sex": 4, "sab": 5, "sáb": 5, "dom": 6}
FRANJA_COD = {"manha_cedo": 0, "ponta_manha": 1, "tarde": 2, "ponta_tarde": 3, "fora": 2}


# ---------------------------------------------------------------------------
# Janelas temporais: média de um valor nos últimos W minutos (só o passado)
# ---------------------------------------------------------------------------
def _media_janela(t_obs, v_obs, t_q, w_s, excl=None):
    """Para cada instante t_q, média de v_obs com t_obs em [t_q − w, t_q). Arrays ordenados por t_obs."""
    cs = np.concatenate([[0.0], np.cumsum(v_obs)])
    a = np.searchsorted(t_obs, t_q - w_s, side="left")
    b = np.searchsorted(t_obs, t_q, side="left")
    n = (b - a).astype(float)
    s = cs[b] - cs[a]
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(n > 0, s / n, np.nan), n


def contexto(passagens: pd.DataFrame) -> pd.DataFrame:
    """
    Por passagem (qualidade boa): atraso médio da REDE nos 15 min anteriores e das OUTRAS viagens
    da mesma linha nos 30 min anteriores. Chave: (data, trip_id, stop_sequence).
    """
    p = passagens[(passagens["qualidade"] == "boa")].dropna(subset=["atraso_min"]).copy()
    p["t"] = (p["hora_real"] - pd.Timestamp("2026-01-01")).dt.total_seconds()
    out = []
    for d, g in p.groupby("data", sort=False):
        g = g.sort_values("t")
        t = g["t"].to_numpy(); v = g["atraso_min"].to_numpy()
        rede, _ = _media_janela(t, v, t, 15 * 60)
        res = pd.DataFrame({"data": d, "trip_id": g["trip_id"].to_numpy(),
                            "stop_sequence": g["stop_sequence"].to_numpy(), "ctx_rede": rede,
                            "ctx_linha": np.nan}, index=g.index)
        for _, gl in g.groupby("linha", sort=False):
            tl = gl["t"].to_numpy(); vl = gl["atraso_min"].to_numpy()
            ml, nl = _media_janela(tl, vl, tl, 30 * 60)
            sl = np.where(nl > 0, ml * nl, 0.0)
            # retirar a própria viagem
            st = np.zeros(len(gl)); nt = np.zeros(len(gl))
            for _, idx in gl.groupby("trip_id", sort=False).indices.items():
                mt, ntt = _media_janela(tl[idx], vl[idx], tl[idx], 30 * 60)
                st[idx] = np.where(ntt > 0, mt * ntt, 0.0); nt[idx] = ntt
            n_out = nl - nt
            with np.errstate(invalid="ignore", divide="ignore"):
                res.loc[gl.index, "ctx_linha"] = np.where(n_out > 0, (sl - st) / n_out, np.nan)
        out.append(res)
    c = pd.concat(out)
    c["data"] = pd.to_datetime(c["data"]).dt.date
    return c.reset_index(drop=True)


# ---------------------------------------------------------------------------
# Target encoding sem batota (leave-one-day-out nos dias de treino)
# ---------------------------------------------------------------------------
def codificar(df: pd.DataFrame, chaves: list, alvo: str, nome: str, treino: pd.Series, k_suave: float = 20):
    """
    Média do `alvo` por `chaves`, aprendida só nos dias de treino e suavizada para a média global
    (k_suave observações "virtuais"). Nas linhas de treino exclui o próprio dia.
    """
    tr = df[treino]
    glob = tr[alvo].mean()
    g = tr.groupby(chaves)[alvo].agg(["sum", "count"])
    gd = tr.groupby(chaves + ["data"])[alvo].agg(["sum", "count"])
    s = df[chaves].merge(g, left_on=chaves, right_index=True, how="left")[["sum", "count"]].fillna(0).to_numpy()
    sd = df[chaves + ["data"]].merge(gd, left_on=chaves + ["data"], right_index=True, how="left")[["sum", "count"]].fillna(0).to_numpy()
    tr_mask = treino.to_numpy()
    soma = s[:, 0] - np.where(tr_mask, sd[:, 0], 0)
    cont = s[:, 1] - np.where(tr_mask, sd[:, 1], 0)
    df[nome] = (soma + k_suave * glob) / (cont + k_suave)
    df[nome + "_n"] = cont
    return df


# ---------------------------------------------------------------------------
# B / C. Passagens por troço
# ---------------------------------------------------------------------------
VARS_TROCO_CAL = ["plan", "min_dia", "dia_sem", "fds", "franja_c", "precip", "temp",
                  "enc_troco_franja", "enc_troco", "enc_linha_franja", "enc_troco_franja_n"]
VARS_TROCO_RT = ["atraso_ini", "desv_ant1", "desv_ant3", "desv_viagem", "recente_troco", "recente_troco_n",
                 "ctx_rede", "ctx_linha"]
VARS_TROCO = VARS_TROCO_CAL + VARS_TROCO_RT


def dados_trocos(passagens: pd.DataFrame, ctx: pd.DataFrame | None = None) -> pd.DataFrame:
    """
    Uma linha por viagem × troço consecutivo, com as variáveis VARS_TROCO, o alvo `desvio` (s)
    e a etiqueta `desviante` (desvio > mediana + 3·MAD do troço × franja, limiar só do treino).
    """
    t, _ = controlo_qualidade(trocos(passagens))
    p = passagens[passagens["qualidade"] == "boa"].dropna(subset=["atraso_min"])
    meta = p[["data", "trip_id", "stop_id", "hora_real", "stop_sequence", "dia_semana", "precipitacao_mm",
              "temperatura_c"]].copy()
    meta["data"] = pd.to_datetime(meta["data"]).dt.date
    meta["de"] = meta.pop("stop_id").astype(str)
    meta = meta.drop_duplicates(["data", "trip_id", "de", "hora_real"])
    n0 = len(t)
    t = t.merge(meta.rename(columns={"hora_real": "hora"}), on=["data", "trip_id", "de", "hora"], how="left")
    assert len(t) == n0
    t = t.sort_values(["data", "trip_id", "stop_sequence"]).reset_index(drop=True)
    t["dia_sem"] = t["dia_semana"].map(DIAS)
    t["fds"] = (t["tipo_dia"] != "util").astype(int)
    t["franja_c"] = t["franja"].map(FRANJA_COD)
    t["precip"] = t["precipitacao_mm"].fillna(0); t["temp"] = t["temperatura_c"]
    t["grupo"] = t["tipo_dia"].map(GRUPO)

    # desvio a montante na mesma viagem (já aconteceu quando o autocarro chega ao troço)
    g = t.groupby(["data", "trip_id"], sort=False)
    contiguo = g["stop_sequence"].shift(1) == t["stop_sequence"] - 1
    t["desv_ant1"] = g["desvio"].shift(1).where(contiguo)
    t["desv_ant3"] = g["desvio"].transform(lambda s: s.shift(1).rolling(3, min_periods=1).mean())
    t["desv_viagem"] = g["desvio"].transform(lambda s: s.shift(1).expanding().mean())

    # desvio no mesmo troço por autocarros que o TERMINARAM nos últimos 60 min
    t["t0"] = (pd.to_datetime(t["hora"]) - pd.Timestamp("2026-01-01")).dt.total_seconds()
    t["t1"] = t["t0"] + t["real"]
    rec = np.full(len(t), np.nan); recn = np.zeros(len(t))
    for _, idx in t.groupby(["data", "troco"], sort=False).indices.items():
        sub = t.iloc[idx]
        o = np.argsort(sub["t1"].to_numpy())
        m, n = _media_janela(sub["t1"].to_numpy()[o], sub["desvio"].to_numpy()[o], sub["t0"].to_numpy(), 3600)
        rec[idx], recn[idx] = m, n
    t["recente_troco"], t["recente_troco_n"] = rec, recn

    if ctx is not None:
        t = t.merge(ctx, on=["data", "trip_id", "stop_sequence"], how="left")
    treino = t["data"] <= CORTE
    t = codificar(t, ["troco", "franja", "grupo"], "desvio", "enc_troco_franja", treino)
    t = codificar(t, ["troco"], "desvio", "enc_troco", treino)
    t = codificar(t, ["linha", "franja", "grupo"], "desvio", "enc_linha_franja", treino)

    # etiqueta "desviante": limiar robusto aprendido só no treino (troço × franja; senão troço)
    tr = t[treino]
    lim_tf = tr.groupby(["troco", "franja"])["desvio"].agg(lambda s: np.median(s) + K_MAD * mad(s)) \
        .where(tr.groupby(["troco", "franja"]).size() >= 30)
    lim_t = tr.groupby("troco")["desvio"].agg(lambda s: np.median(s) + K_MAD * mad(s))
    lim = t[["troco", "franja"]].merge(lim_tf.rename("a"), left_on=["troco", "franja"], right_index=True, how="left")["a"]
    lim = lim.fillna(t["troco"].map(lim_t))
    t["limiar"] = lim.to_numpy()
    t["desviante"] = (t["desvio"] > t["limiar"]).astype(int)
    t = t[t["limiar"].notna()].reset_index(drop=True)
    return t


# ---------------------------------------------------------------------------
# A. Pares (paragem k, paragem k+n): atraso n paragens à frente
# ---------------------------------------------------------------------------
VARS_PAR_CAL = ["hora", "dia_sem", "fds", "franja_c", "seq", "plan_min", "precip", "temp",
                "enc_de", "enc_linha_franja"]
VARS_PAR_RT = ["atraso", "delta_ant", "ctx_rede", "ctx_linha"]
VARS_PAR = VARS_PAR_CAL + VARS_PAR_RT


def dados_pares(passagens: pd.DataFrame, passo: int, ctx: pd.DataFrame | None = None) -> pd.DataFrame:
    """Os mesmos pares da cadeia de Markov (markov.transicoes), com variáveis para aprendizagem."""
    df = transicoes(passagens, passo=passo)
    p = passagens[passagens["qualidade"] == "boa"].dropna(subset=["atraso_min"]).copy()
    p["data"] = pd.to_datetime(p["data"]).dt.date
    hh = pd.to_datetime(p["hora_horario"])
    p["h_plan"] = (hh - pd.Timestamp("2026-01-01")).dt.total_seconds() / 60
    p = p.sort_values(["data", "trip_id", "stop_sequence"])
    g = p.groupby(["data", "trip_id"], sort=False)
    p["h_plan_seg"] = g["h_plan"].shift(-passo)
    meta = p[["data", "trip_id", "stop_sequence", "dia_semana", "precipitacao_mm", "temperatura_c", "h_plan", "h_plan_seg"]]
    df = df.merge(meta.rename(columns={"stop_sequence": "seq"}), on=["data", "trip_id", "seq"], how="left")
    df["plan_min"] = df["h_plan_seg"] - df["h_plan"]
    df["dia_sem"] = df["dia_semana"].map(DIAS)
    df["fds"] = (df["grupo"] != "util").astype(int)
    df["franja_c"] = df["franja"].map(FRANJA_COD)
    df["precip"] = df["precipitacao_mm"].fillna(0); df["temp"] = df["temperatura_c"]
    df["delta_ant"] = df["atraso"] - df["atraso_ant"]
    df["delta"] = df["atraso_seg"] - df["atraso"]
    if ctx is not None:
        df = df.merge(ctx.rename(columns={"stop_sequence": "seq"}), on=["data", "trip_id", "seq"], how="left")
    treino = df["data"] <= CORTE
    df = codificar(df, ["de", "franja", "grupo"], "delta", "enc_de", treino)
    df = codificar(df, ["linha", "franja", "grupo"], "delta", "enc_linha_franja", treino)
    return df


def dividir(df: pd.DataFrame):
    tr = df["data"] <= CORTE
    return df[tr].reset_index(drop=True), df[~tr].reset_index(drop=True)


# ---------------------------------------------------------------------------
# Dados sintéticos (para a experiência "aumentar o treino")
# ---------------------------------------------------------------------------
def sintetico_ruido(X: np.ndarray, y: np.ndarray, n: int, escala: float = 0.1, seed: int = 0):
    """Cópias de linhas reais com ruído gaussiano (escala × desvio-padrão de cada coluna)."""
    rng = np.random.default_rng(seed)
    i = rng.integers(0, len(X), n)
    sx = np.nanstd(X, axis=0); sy = np.std(y)
    Xs = X[i] + rng.normal(0, 1, (n, X.shape[1])) * sx * escala
    ys = y[i] + rng.normal(0, 1, n) * sy * escala
    return Xs, ys


def sintetico_kmeans(X: np.ndarray, y: np.ndarray, n: int, k: int = 50, seed: int = 0):
    """
    Agrupa (X, y) com k-means e sorteia pontos novos de uma normal (diagonal) por grupo,
    com o tamanho de cada grupo proporcional ao real.
    """
    from sklearn.cluster import MiniBatchKMeans
    rng = np.random.default_rng(seed)
    Z = np.column_stack([X, y])
    Z = np.where(np.isnan(Z), np.nanmedian(Z, axis=0), Z)
    mu, sd = Z.mean(0), Z.std(0) + 1e-9
    Zs = (Z - mu) / sd
    km = MiniBatchKMeans(k, random_state=seed, n_init=3, batch_size=4096).fit(Zs)
    lab = km.labels_
    cont = np.bincount(lab, minlength=k)
    quant = rng.multinomial(n, cont / cont.sum())
    partes = []
    for c in range(k):
        if quant[c] == 0 or cont[c] < 2:
            continue
        zc = Zs[lab == c]
        partes.append(rng.normal(zc.mean(0), zc.std(0) + 1e-6, (quant[c], Zs.shape[1])))
    S = np.vstack(partes) * sd + mu
    return S[:, :-1], S[:, -1]


def sintetico_smote(X: np.ndarray, n: int, k: int = 5, seed: int = 0):
    """SMOTE simples: pontos novos por interpolação entre uma linha e um dos seus k vizinhos."""
    from sklearn.neighbors import NearestNeighbors
    rng = np.random.default_rng(seed)
    Xf = np.where(np.isnan(X), np.nanmedian(X, axis=0), X)
    mu, sd = Xf.mean(0), Xf.std(0) + 1e-9
    Z = (Xf - mu) / sd
    nn = NearestNeighbors(n_neighbors=k + 1).fit(Z)
    i = rng.integers(0, len(Z), n)
    viz = nn.kneighbors(Z[i], return_distance=False)[:, 1:]
    j = viz[np.arange(n), rng.integers(0, k, n)]
    lam = rng.random((n, 1))
    return (Z[i] + lam * (Z[j] - Z[i])) * sd + mu