"""
Previsão do tempo de percurso entre duas paragens (Fase 5a).

Ideia: o tempo que um autocarro demora de A a B numa dada meia hora parece-se com o que
demorou nos dias anteriores do mesmo tipo, à mesma hora. Prevê-se cada dia só com os dias
anteriores (validação "walk-forward": nunca se usa o futuro).

Uso típico:
    from previsao import percursos, walk_forward, MODELOS
    df = percursos(passagens, "1937", "15")
    res = walk_forward(df)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

FAIXA_MIN = 30                      # largura da faixa horária (min)
GRUPO = {"util": "util", "sabado": "fim_de_semana", "domingo_feriado": "fim_de_semana"}
GRUPO_3 = {"util": "util", "sabado": "sabado", "domingo_feriado": "domingo_feriado"}


def percursos(passagens: pd.DataFrame, a: str, b: str, so_boas: bool = True,
              grupos: dict | None = None) -> pd.DataFrame:
    """Uma linha por viagem que passou em A e depois em B: tempo real e tempo do horário (min)."""
    p = passagens
    if so_boas:
        p = p[p["qualidade"] == "boa"]
    p = p.assign(stop_id=p["stop_id"].astype(str))
    cols = ["data", "trip_id", "linha", "tipo_dia", "stop_sequence", "hora_real", "hora_horario"]
    pa = p.loc[p["stop_id"] == str(a), cols]
    pb = p.loc[p["stop_id"] == str(b), ["data", "trip_id", "stop_sequence", "hora_real", "hora_horario"]]
    j = pa.merge(pb, on=["data", "trip_id"], suffixes=("_a", "_b"))
    j = j[j["stop_sequence_b"] > j["stop_sequence_a"]]
    df = pd.DataFrame({
        "data": pd.to_datetime(j["data"]).dt.date,
        "trip_id": j["trip_id"], "linha": j["linha"], "tipo_dia": j["tipo_dia"],
        "grupo": j["tipo_dia"].map(grupos or GRUPO),
        "saida": j["hora_real_a"],
        "real": (j["hora_real_b"] - j["hora_real_a"]).dt.total_seconds() / 60,
        "horario": (j["hora_horario_b"] - j["hora_horario_a"]).dt.total_seconds() / 60,
        "atraso_a": (j["hora_real_a"] - j["hora_horario_a"]).dt.total_seconds() / 60,
    })
    df = df[df["real"] > 0].copy()
    minutos = df["saida"].dt.hour * 60 + df["saida"].dt.minute
    df["faixa"] = (minutos // FAIXA_MIN) * FAIXA_MIN          # início da faixa, em minutos
    return df.sort_values(["data", "saida"]).reset_index(drop=True)


def perfil_diario(df: pd.DataFrame) -> pd.DataFrame:
    """Mediana do tempo real por dia e faixa (tabela dia × faixa)."""
    return df.groupby(["data", "faixa"])["real"].median().unstack()


# ---------------------------------------------------------------------------
# Modelos: cada um recebe o histórico (dias anteriores do mesmo grupo, já em perfil
# dia × faixa, por ordem cronológica), a faixa a prever e o dia a prever;
# devolve minutos ou NaN.
# ---------------------------------------------------------------------------

def _coluna(hist: pd.DataFrame, faixa: int) -> pd.Series:
    """Valores da faixa nos dias do histórico; se faltar, usa as faixas vizinhas (±30 min)."""
    if faixa in hist.columns:
        s = hist[faixa]
    else:
        s = pd.Series(np.nan, index=hist.index)
    vizinhas = [c for c in (faixa - FAIXA_MIN, faixa + FAIXA_MIN) if c in hist.columns]
    if vizinhas:
        s = s.fillna(hist[vizinhas].mean(axis=1))
    return s.dropna()


def m_ontem(hist, faixa, dia=None):
    s = _coluna(hist, faixa)
    return s.iloc[-1] if len(s) else np.nan


def m_semana_anterior(hist, faixa, dia):
    """Naive sazonal semanal: a mesma faixa no último dia com o mesmo dia da semana."""
    s = _coluna(hist, faixa)
    s = s[[d.weekday() == dia.weekday() for d in s.index]]
    return s.iloc[-1] if len(s) else np.nan


def m_todo_historico(hist, faixa, dia=None):
    """Média por faixa de todos os dias anteriores do grupo."""
    s = _coluna(hist, faixa)
    return s.mean() if len(s) else np.nan


def m_media(k):
    def f(hist, faixa, dia=None):
        s = _coluna(hist, faixa)
        return s.iloc[-k:].mean() if len(s) else np.nan
    f.__name__ = f"media_{k}"
    return f


def m_exponencial(alfa=0.5):
    def f(hist, faixa, dia=None):
        s = _coluna(hist, faixa)
        if not len(s):
            return np.nan
        nivel = s.iloc[0]
        for v in s.iloc[1:]:
            nivel = alfa * v + (1 - alfa) * nivel
        return nivel
    f.__name__ = f"exponencial_{alfa}"
    return f


MODELOS = {
    "ontem": m_ontem,
    "mesmo dia da semana anterior": m_semana_anterior,
    "média móvel (3 dias)": m_media(3),
    "média móvel (5 dias)": m_media(5),
    "média exponencial (α = 0,5)": m_exponencial(0.5),
    "média de todo o histórico": m_todo_historico,
}


def walk_forward(df: pd.DataFrame, modelos: dict | None = None, min_hist: int = 1) -> pd.DataFrame:
    """
    Para cada dia d e cada viagem desse dia, prevê o tempo real com cada modelo, usando
    só os dias anteriores a d do mesmo grupo (útil / fim de semana).
    Devolve uma linha por viagem com o real, o horário e uma coluna por modelo.
    """
    modelos = modelos or MODELOS
    perfil = perfil_diario(df)
    grupo_dia = df.groupby("data")["grupo"].first()
    saidas = []
    for d in sorted(df["data"].unique()):
        anteriores = [x for x in perfil.index if x < d and grupo_dia[x] == grupo_dia[d]]
        if len(anteriores) < min_hist:
            continue
        hist = perfil.loc[anteriores]
        dia = df[df["data"] == d].copy()
        dia["n_hist"] = len(anteriores)
        for nome, f in modelos.items():
            cache = {fx: f(hist, fx, d) for fx in dia["faixa"].unique()}
            dia[nome] = dia["faixa"].map(cache)
        saidas.append(dia)
    return pd.concat(saidas, ignore_index=True) if saidas else pd.DataFrame()


def avaliar(res: pd.DataFrame, colunas: list[str], tolerancia: float = 2.0) -> pd.DataFrame:
    """Erro absoluto médio (MAE), viés e % de viagens previstas a menos de `tolerancia` min."""
    linhas = []
    for c in colunas:
        ok = res[c].notna()
        e = res.loc[ok, c] - res.loc[ok, "real"]
        linhas.append({"modelo": c, "viagens": int(ok.sum()), "cobertura": ok.mean(),
                       "MAE (min)": e.abs().mean(), "RMSE (min)": np.sqrt((e ** 2).mean()),
                       "viés (min)": e.mean(),
                       f"% a ≤ {tolerancia:g} min": (e.abs() <= tolerancia).mean() * 100})
    return pd.DataFrame(linhas).set_index("modelo")