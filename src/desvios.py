"""
Desvio real vs. planeado por troço entre paragens consecutivas (Fases 1-4 das orientações).

Troço = par (paragem k, paragem k+1) da mesma viagem.
Desvio = tempo real − tempo planeado no horário (s). Positivo = o horário subestima.

Uso:
    from desvios import trocos, controlo_qualidade, indicadores, ranking_bootstrap, serie_slots
"""
from __future__ import annotations

import numpy as np
import pandas as pd

LIMIAR_REL = 0.20          # limiar fixo: desvio > 20 % do tempo planeado
K_MAD = 3.0                # limiar robusto: mediana + 3 · MAD (escalado)
MAD_ESCALA = 1.4826        # torna o MAD comparável a um desvio-padrão numa normal
REAL_MIN_S, REAL_MAX_S = -60.0, 900.0      # fora disto o registo é implausível
SLOTS = list(range(390, 630, 30)) + list(range(990, 1170, 30))   # 6h30–10h00 e 16h30–19h00 (início da meia hora)
FRANJA_TEM = {"manha_cedo": (390, 480), "ponta_manha": (480, 720), "tarde": (960, 1020), "ponta_tarde": (1020, 1140)}


def trocos(passagens: pd.DataFrame) -> pd.DataFrame:
    """Uma linha por viagem × troço consecutivo, com tempos real e planeado (s)."""
    p = passagens[passagens["qualidade"] == "boa"].dropna(subset=["atraso_min"])
    p = p.sort_values(["data", "trip_id", "stop_sequence"])
    seg = p.groupby(["data", "trip_id"], sort=False)[["stop_sequence", "stop_id", "hora_real", "hora_horario"]].shift(-1)
    ok = (seg["stop_sequence"] == p["stop_sequence"] + 1).to_numpy()
    p, seg = p[ok], seg[ok]
    t = pd.DataFrame({
        "data": pd.to_datetime(p["data"]).dt.date.to_numpy(),
        "tipo_dia": p["tipo_dia"].to_numpy(), "linha": p["linha"].to_numpy(), "trip_id": p["trip_id"].to_numpy(),
        "de": p["stop_id"].astype(str).to_numpy(), "para": seg["stop_id"].astype(int).astype(str).to_numpy(),
        "hora": p["hora_real"].to_numpy(),
        "real": (seg["hora_real"] - p["hora_real"]).dt.total_seconds().to_numpy(),
        "plan": (seg["hora_horario"] - p["hora_horario"]).dt.total_seconds().to_numpy(),
        "atraso_ini": p["atraso_min"].to_numpy(),
    })
    h = pd.to_datetime(t["hora"])
    t["min_dia"] = h.dt.hour * 60 + h.dt.minute
    t["slot"] = (t["min_dia"] // 30) * 30
    t["franja"] = "fora"
    for f, (a, b) in FRANJA_TEM.items():
        t.loc[t["min_dia"].between(a, b - 1), "franja"] = f
    t.loc[t["min_dia"] >= 1140, "franja"] = "tarde"
    t["desvio"] = t["real"] - t["plan"]
    t["desvio_rel"] = t["desvio"] / t["plan"]
    t["troco"] = t["de"] + "→" + t["para"]
    return t


def controlo_qualidade(t: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Remove registos implausíveis e devolve (dados limpos, tabela do que saiu e porquê)."""
    regras = {
        f"tempo real < {REAL_MIN_S:.0f} s (ordem das paragens trocada no feed)": t["real"] < REAL_MIN_S,
        f"tempo real > {REAL_MAX_S:.0f} s (avaria, desvio de percurso ou falha longa do feed)": t["real"] > REAL_MAX_S,
        "tempo planeado ≤ 0 s (erro no horário)": t["plan"] <= 0,
    }
    fora = np.zeros(len(t), bool)
    linhas = []
    for nome, m in regras.items():
        novo = m.to_numpy() & ~fora
        linhas.append({"regra": nome, "registos removidos": int(novo.sum()), "% do total": 100 * novo.mean()})
        fora |= m.to_numpy()
    linhas.append({"regra": "mantidos, mas com tempo real entre −60 e 0 s (ruído de medição)",
                   "registos removidos": 0, "% do total": 100 * ((t["real"] <= 0) & ~fora).mean()})
    return t[~fora].copy(), pd.DataFrame(linhas)


def mad(x) -> float:
    x = np.asarray(x)
    return MAD_ESCALA * np.median(np.abs(x - np.median(x)))


def indicadores(t: pd.DataFrame, min_obs: int = 100, persist_min_obs_dia: int = 3) -> pd.DataFrame:
    """
    Tabela por troço (dias úteis), com os indicadores pedidos:
    n, mediana/P85/P95 do desvio, % atrasadas e adiantadas (limiar fixo), % anómalas
    (limiar MAD, por troço × franja), índice de persistência e classificação.
    """
    u = t[t["tipo_dia"] == "util"].copy()
    # limiar robusto por troço × franja: anómala se desvio > mediana + K·MAD
    g = u.groupby(["troco", "franja"])["desvio"]
    u["lim_mad"] = g.transform("median") + K_MAD * g.transform(mad)
    u["anomala"] = u["desvio"] > u["lim_mad"]
    u["atrasada"] = u["desvio_rel"] > LIMIAR_REL
    u["adiantada"] = u["desvio_rel"] < -LIMIAR_REL
    # persistência: fração de dias em que a MEDIANA diária do troço passa o limiar fixo
    dia = u.groupby(["troco", "data"]).agg(n=("desvio", "size"), med_rel=("desvio_rel", "median"))
    dia = dia[dia["n"] >= persist_min_obs_dia]
    pers = dia.groupby("troco").agg(dias=("n", "size"), dias_problema=("med_rel", lambda s: (s > LIMIAR_REL).sum()))
    pers["persistencia"] = pers["dias_problema"] / pers["dias"]

    ind = u.groupby("troco").agg(
        de=("de", "first"), para=("para", "first"), n=("desvio", "size"), linhas=("linha", "nunique"),
        plan_s=("plan", "median"), real_s=("real", "median"),
        desvio_med_s=("desvio", "median"), desvio_p85_s=("desvio", lambda s: s.quantile(0.85)),
        desvio_p95_s=("desvio", lambda s: s.quantile(0.95)), desvio_rel_med=("desvio_rel", "median"),
        pct_atrasadas=("atrasada", "mean"), pct_adiantadas=("adiantada", "mean"), pct_anomalas=("anomala", "mean"))
    ind = ind.join(pers[["dias", "persistencia"]])
    ind = ind[ind["n"] >= min_obs]
    ind["classe"] = np.select(
        [(ind["desvio_rel_med"] > LIMIAR_REL) & (ind["persistencia"] >= 0.7),
         (ind["desvio_rel_med"] > LIMIAR_REL),
         (ind["desvio_rel_med"] < -LIMIAR_REL),
         (ind["pct_anomalas"] >= 0.05)],
        ["subestimação sistemática", "subestimação intermitente", "horário com folga", "episódios isolados"],
        "ajustado")
    return ind.sort_values("desvio_med_s", ascending=False), u


def ranking_bootstrap(u: pd.DataFrame, trocos_sel, b: int = 500, seed: int = 0) -> pd.DataFrame:
    """
    IC 95 % da mediana do desvio e da posição no ranking, por bootstrap de DIAS
    (reamostram-se dias inteiros, porque viagens do mesmo dia partilham as condições de trânsito).
    """
    rng = np.random.default_rng(seed)
    d = u[u["troco"].isin(trocos_sel)]
    dias = np.array(sorted(d["data"].unique()))
    por_dia = {dd: g.groupby("troco")["desvio"].apply(np.asarray).to_dict() for dd, g in d.groupby("data")}
    trocos_sel = list(trocos_sel)
    meds = np.full((b, len(trocos_sel)), np.nan)
    for r in range(b):
        amostra = rng.choice(dias, len(dias), replace=True)
        for j, tr in enumerate(trocos_sel):
            v = [por_dia[dd][tr] for dd in amostra if tr in por_dia[dd]]
            if v:
                meds[r, j] = np.median(np.concatenate(v))
    ranks = (-meds).argsort(axis=1).argsort(axis=1) + 1
    return pd.DataFrame({"troco": trocos_sel,
                         "ic_inf_s": np.nanquantile(meds, 0.025, axis=0), "ic_sup_s": np.nanquantile(meds, 0.975, axis=0),
                         "rank_ic_inf": np.quantile(ranks, 0.025, axis=0).astype(int),
                         "rank_ic_sup": np.quantile(ranks, 0.975, axis=0).astype(int)}).set_index("troco")


def serie_slots(t: pd.DataFrame, valor: str = "desvio", estat: str = "median", min_obs: int = 5) -> pd.Series:
    """
    Série regular com 14 meias horas recolhidas por dia (6h30–10h30 e 16h30–19h30):
    índice = (data, slot). Meias horas com poucas observações ficam NaN.
    """
    s = t[t["slot"].isin(SLOTS)].groupby(["data", "slot"])[valor].agg([estat, "size"])
    s = s[estat].where(s["size"] >= min_obs)
    idx = pd.MultiIndex.from_product([sorted(t["data"].unique()), SLOTS], names=["data", "slot"])
    return s.reindex(idx)