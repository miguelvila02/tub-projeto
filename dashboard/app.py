"""
Dashboard "Chego a horas?" — assistente ao passageiro dos TUB.

Para quem está numa paragem à espera de um autocarro: compensa esperar por ele, ou é melhor
apanhar outro (e depois outro) e chegar primeiro? Compara o horário com uma previsão realista
(simulação de Monte Carlo com atrasos aprendidos) e diz se a pessoa já está no melhor caminho.

Correr (na raiz do projeto):
    streamlit run dashboard/app.py
A primeira execução ajusta o gerador de atrasos (~2 min) e guarda-o em resultados/modelos/.
"""
from __future__ import annotations

import pickle
import sys
from datetime import date, datetime, time as dtime, timedelta
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ / "src"))

import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import pydeck as pdk
import streamlit as st

import estilo
import markov as mk
from gtfs import carregar_gtfs, filtrar
from grafo import Rede, paragens_perto
from simulacao import stop_seq_de
from gerador import GeradorAprendido, SimuladorAprendido
from assistente import opcoes, veredito, tabela, descrever, linhas_na_paragem, rotulo, hm, comparar, ganho_mediano
from tempo_real import estado_ao_vivo, LISBOA
from experiencias_procura import DESTINOS

CORTE = date(2026, 12, 8)
FERIADOS = {date(2026, 12, 1), date(2026, 12, 8), date(2026, 12, 25)}
MODELO = RAIZ / "resultados" / "modelos" / "gerador.pkl"
BRUTOS = RAIZ / "dados" / "gtfs_rt" / "brutos"
JANELAS = ((6 * 60 + 30, 10 * 60 + 30), (16 * 60 + 30, 19 * 60 + 30))      # horas com dados recolhidos

st.set_page_config(page_title="Chego a horas? · TUB Braga", page_icon="🚌", layout="wide")
estilo.aplicar()


# ---------------------------------------------------------------------------
# Dados e modelos (carregados uma vez)
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="A carregar os dados e os modelos (a primeira vez demora ~2 min)…")
def carregar():
    pas = pd.read_csv(RAIZ / "dados" / "gtfs_rt" / "processados" / "passagens.csv",
                      parse_dates=["hora_real", "hora_horario"])
    p1 = mk.transicoes(pas)
    markov = mk.Modelo.ajustar(p1[p1["data"] <= CORTE])
    if MODELO.exists():
        gen = pickle.load(open(MODELO, "rb"))
    else:
        gen = GeradorAprendido().ajustar(pas, CORTE)
        gen.pares_teste = gen.base_teste = None          # só é preciso para avaliar
        MODELO.parent.mkdir(parents=True, exist_ok=True)
        pickle.dump(gen, open(MODELO, "wb"))
    gtfs = carregar_gtfs(RAIZ / "dados" / "gtfs")
    return gtfs, stop_seq_de(gtfs["stop_times"]), markov, gen


@st.cache_resource(show_spinner="A preparar a rede para esta hora…", max_entries=6)
def rede_para(dia: date, hora_ini: int):
    gtfs, seq, markov, gen = carregar()
    ini, fim = max(hora_ini - 30, 0), min(hora_ini + 210, 24 * 60 - 1)
    rede = Rede(filtrar(gtfs, dia, f"{ini // 60:02d}:{ini % 60:02d}", f"{fim // 60:02d}:{fim % 60:02d}", raio_km=4.0))
    return rede, SimuladorAprendido(rede, markov, seq, gen)


@st.cache_data(ttl=30, show_spinner="A ler o feed em tempo real dos TUB…")
def feed_ao_vivo(dia: date, hora_ini: int, _rede):
    """Lido no máximo de 30 em 30 s (pedido dos TUB)."""
    return estado_ao_vivo(_rede, carregar()[1])


@st.cache_data(show_spinner="A ler o momento gravado…")
def feed_gravado(ficheiro: str, _rede):
    return estado_ao_vivo(_rede, carregar()[1], ficheiro)


def momentos_gravados():
    dias = {}
    for d in sorted(BRUTOS.glob("2026-*")):
        fs = sorted(d.glob("trip_updates_*.pb.gz"))
        if fs:
            dias[d.name] = fs
    return dias


def grupo_de(dia: date) -> str:
    return "fds" if dia.weekday() >= 5 or dia in FERIADOS else "util"


# ---------------------------------------------------------------------------
# Escolhas
# ---------------------------------------------------------------------------
st.title("Chego a horas?")
st.caption("Assistente ao passageiro dos TUB · compara o horário com uma previsão realista e diz se compensa "
           "esperar pelo autocarro ou apanhar outro.")

with st.sidebar:
    st.header("Atrasos dos autocarros")
    modo = st.radio("Fonte", ["Ao vivo (feed dos TUB)", "Momento gravado (recolha)", "Só simulação"],
                    help="Ao vivo: lê agora o feed GTFS-Realtime dos TUB. Momento gravado: repete um instante "
                         "da recolha (útil sem internet). Só simulação: usa apenas o modelo aprendido.")
    est, ficheiro = None, None
    if modo.startswith("Ao vivo"):
        agora_ = datetime.now(LISBOA)
        dia, t = agora_.date(), agora_.hour * 60 + agora_.minute
        st.caption(f"Agora: {dia:%d/%m/%Y}, {hm(t)}")
        if st.button("Atualizar"):
            feed_ao_vivo.clear()
    elif modo.startswith("Momento"):
        grav = momentos_gravados()
        if not grav:
            st.error("Não encontrei a recolha em dados/gtfs_rt/brutos/.")
            st.stop()
        dia_txt = st.selectbox("Dia gravado", list(grav), index=list(grav).index("2026-12-10") if "2026-12-10" in grav else 0)
        hg = st.time_input("Hora", value=dtime(8, 20), step=60)
        alvo = hg.strftime("%H%M%S")
        fs = grav[dia_txt]
        ficheiro = max([f for f in fs if f.stem.split("_")[-1].split(".")[0] <= alvo] or fs[:1])
        hh = ficheiro.name.split("_")[-1][:6]
        dia, t = date.fromisoformat(dia_txt), int(hh[:2]) * 60 + int(hh[2:4])
        st.caption(f"Feed gravado às {hh[:2]}h{hh[2:4]}:{hh[4:6]}")
    else:
        dia = st.date_input("Dia", value=date(2026, 12, 10), format="DD/MM/YYYY")
        hora = st.time_input("Hora", value=dtime(8, 20), step=60)
        t = hora.hour * 60 + hora.minute
    rede, sim = rede_para(dia, (t // 30) * 30)
    if modo.startswith("Ao vivo"):
        est = feed_ao_vivo(dia, (t // 30) * 30, rede)
    elif ficheiro is not None:
        est = feed_gravado(str(ficheiro), rede)
    if est is not None:
        if est.erro:
            st.warning(f"Não consegui ler o feed ({est.erro[:80]}). Uso só a simulação.")
            est = None
        else:
            st.success(f"Feed: {est.n_autocarros} autocarros em circulação · "
                       + (f"há {est.idade_s:.0f} s" if modo.startswith("Ao vivo") else f"{est.instante:%Hh%M}"))
    if not any(a <= t <= b for a, b in JANELAS):
        st.caption("⚠️ Fora das horas com dados recolhidos (6h30–10h30 e 16h30–19h30): a previsão é menos fiável.")

    st.header("Onde estou e para onde vou")

    nomes = sorted({(v[0], k) for k, v in rede.paragens.items()})
    rot = {k: f"{n} ({k})" for n, k in nomes}
    ids = [k for _, k in nomes]
    defeito = next((i for i, (n, _) in enumerate(nomes) if n.startswith("Nova Estação I")), 0)
    origem = st.selectbox("Estou na paragem", ids, index=defeito, format_func=rot.get)

    dest_nome = st.selectbox("Quero ir para", list(DESTINOS) + ["Outra paragem…"])
    if dest_nome == "Outra paragem…":
        d_id = st.selectbox("Paragem de destino", ids, format_func=rot.get)
        destinos = [d_id] + paragens_perto(rede, *rede.paragens[d_id][1:], 0.3)
        dest_txt = rede.nome(d_id)
    else:
        destinos = paragens_perto(rede, *DESTINOS[dest_nome], 0.3)
        dest_txt = dest_nome

    usar_prazo = st.checkbox("Tenho de chegar até uma hora", value=True)
    prazo = None
    if usar_prazo:
        p0 = 9 * 60 if t < 8 * 60 + 30 else min(((t + 45) // 5) * 5, 23 * 60 + 55)
        ph = st.time_input("Chegar até às", value=dtime(p0 // 60, p0 % 60), step=300)
        prazo = ph.hour * 60 + ph.minute
        if prazo <= t:
            st.warning("O prazo já passou; ignoro-o.")
            prazo = None

    st.header("O autocarro de que estou à espera")
    lin = linhas_na_paragem(rede, origem, t, est=est, stop_seq=sim.seq)

    def rot_linha(r):
        txt = f"Linha {r.linha} → {r.destino_final} · {hm(r.partida)}"
        if r.atraso_vivo is not None and np.isfinite(r.atraso_vivo):
            txt += f" · ao vivo {r.atraso_vivo:+.0f} min ({hm(r.previsto)})"
        return txt
    op_lin = ["(ainda não escolhi)"] + [f"{r.linha}|{r.trip}" for r in lin.itertuples()]
    fmt = {f"{r.linha}|{r.trip}": rot_linha(r) for r in lin.itertuples()}
    escolha = st.selectbox("Linha", op_lin, format_func=lambda x: fmt.get(x, x))
    linha_atual = None if escolha.startswith("(") else escolha.split("|")[0]
    trip_atual = None if escolha.startswith("(") else escolha.split("|")[1]
    atraso = None
    if linha_atual:
        vivo = lin.loc[lin["trip"] == trip_atual, "atraso_vivo"].iloc[0]
        tem_vivo = vivo is not None and np.isfinite(vivo)
        if tem_vivo:
            st.caption(f"O feed prevê {vivo:+.0f} min para este autocarro (já incluído).")
        if st.checkbox("Corrigir o atraso (o painel da paragem diz outra coisa)" if tem_vivo else "O painel/app anuncia um atraso"):
            atraso = st.number_input("Atraso anunciado (min)", min_value=-5, max_value=40,
                                     value=int(round(vivo)) if tem_vivo else 5, step=1)
    mdp_on = st.checkbox("Calcular também a decisão ótima (MDP)", value=False,
                         help="Política que decide em cada paragem. Demora 20–60 s na primeira vez para cada destino.")

if origem in destinos:
    st.info("Já está no destino.")
    st.stop()
if lin.empty:
    st.warning("Não há partidas desta paragem nos próximos 40 minutos, segundo o horário.")
if est is not None:
    st.caption(f"🔴 Com o feed em tempo real dos TUB ({est.instante:%d/%m %Hh%M}): os autocarros já a caminho entram "
               "com o atraso previsto pelo feed e os que já passaram na paragem deixam de contar.")

# ---------------------------------------------------------------------------
# Cálculo
# ---------------------------------------------------------------------------
grupo = grupo_de(dia)
with st.spinner("A simular 3000 dias possíveis para cada opção…"):
    ops = opcoes(rede, sim, origem, destinos, t, linha_atual=linha_atual, atraso_atual=atraso, grupo=grupo,
                 est=est, trip_atual=trip_atual)
if not ops:
    st.error("Não encontrei nenhum caminho até ao destino nesta janela de horário.")
    st.stop()
v = veredito(ops, prazo)
atual, melhor = v["atual"], v["melhor"]

# ---------------------------------------------------------------------------
# Veredito
# ---------------------------------------------------------------------------
st.subheader(f"{rede.nome(origem)} → {dest_txt} · {hm(t)}" + (f" · chegar até às {hm(prazo)}" if prazo else ""))


def passos_md(o):
    return "\n".join(f"{i + 1}. {p}" for i, p in enumerate(descrever(rede, o.plano)))


if v["tipo"] == "melhor":
    alt = v.get("alternativa")
    st.success(f"**Está no melhor caminho.** Esperar pela linha {linha_atual} é a melhor opção"
               + (f": chega a horas em {100 * atual.p_ate(prazo):.0f} % dos casos." if prazo else
                  f": chegada mais provável às {hm(atual.mediana)}."))
    if alt is not None and alt is not atual:
        st.caption(f"A alternativa mais próxima ({rotulo(alt)}) não chega claramente antes: "
                   f"chega antes em {100 * v['p_antes']:.0f} % das simulações.")
elif v["tipo"] == "mudar":
    ganho = []
    if np.isfinite(v["ganho_min"]) and v["ganho_min"] >= 1:
        ganho.append(f"chega em média **{v['ganho_min']:.0f} min mais cedo**")
    elif not np.isfinite(v["ganho_min"]):
        ganho.append("a opção atual **muitas vezes não chega** dentro da janela do horário")
    if prazo is not None and v["ganho_p"] >= 0.01:
        ganho.append(f"a probabilidade de chegar a horas sobe de {100 * atual.p_ate(prazo):.0f} % para "
                     f"**{100 * melhor.p_ate(prazo):.0f} %**")
    frase = "; ".join(ganho)
    frase = frase[:1].upper() + frase[1:]
    st.warning(f"**Compensa mudar:** {rotulo(melhor)}. " + frase
               + f". Chega antes da opção atual em {100 * v['p_antes']:.0f} % das simulações.")
    st.markdown(passos_md(melhor))
else:
    st.info(f"**Melhor opção agora:** {rotulo(melhor)}"
            + (f" — chega a horas em {100 * melhor.p_ate(prazo):.0f} % dos casos." if prazo else "."))
    st.markdown(passos_md(melhor))

# ---------------------------------------------------------------------------
# Horário vs realista
# ---------------------------------------------------------------------------
ref = atual or melhor
hm_ = lambda m: hm(m) if np.isfinite(m) else "sem ligação"
st.markdown("#### O que o horário diz e o que é realista" + (" (opção atual)" if atual else " (melhor opção)"))
c1, c2, c3, c4 = st.columns(4)
c1.metric("Segundo o horário, chega às", hm(ref.chegada_horario))
c2.metric("Chegada mais provável", hm_(ref.mediana),
          delta=(f"{ref.mediana - ref.chegada_horario:+.0f} min" if np.isfinite(ref.mediana) else None), delta_color="inverse")
c3.metric("80 % das vezes entre", f"{hm_(ref.quantil(0.1))} – {hm_(ref.quantil(0.9))}")
if prazo:
    c4.metric(f"Chega até às {hm(prazo)}", f"{100 * ref.p_ate(prazo):.0f} %",
              delta=(f"o horário diz que sim" if ref.chegada_horario <= prazo else "o horário diz que não"), delta_color="off")
if atraso is not None:
    st.caption(f"Com o atraso indicado de {atraso} min na linha {linha_atual}, já incluído na simulação.")

# ---------------------------------------------------------------------------
# Opções
# ---------------------------------------------------------------------------
st.markdown("#### Todas as opções")
tab = tabela(rede, ops, prazo)
st.dataframe(tab, hide_index=True, width="stretch")

col_g, col_m = st.columns([1.1, 1])
with col_g:
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    cores = [estilo.CORES[c] for c in ("azul", "verde", "laranja", "violeta", "amarelo", "vermelho")]
    xs = np.arange(t, t + 150)
    for k, o in enumerate(ops):
        ch = np.sort(o.chegadas)
        y = np.searchsorted(ch, xs, side="right") / len(ch)
        destaque = o is melhor or o.atual
        ax.plot(xs / 60, y, color=cores[k % len(cores)], lw=2.6 if destaque else 1.2,
                ls="-" if destaque else "--", label=("➜ " if o.atual else "") + rotulo(o))
    if prazo:
        ax.axvline(prazo / 60, color=estilo.TEXTO_2, lw=1, ls=":")
        ax.annotate(f"prazo {hm(prazo)}", (prazo / 60, 0.03), xytext=(4, 0), textcoords="offset points", fontsize=8)
    ax.set_ylim(0, 1.02); ax.set_ylabel("P(já cheguei)"); ax.set_xlabel("hora")
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v_, _: hm(v_ * 60)))
    ax.set_title("Probabilidade de já ter chegado, por hora", fontsize=10)
    ax.legend(fontsize=7, loc="lower right")
    st.pyplot(fig, width="stretch")

with col_m:
    def caminho(o, cor):
        segs = []
        for p in o.plano:
            a, b = rede.paragens[p.de], rede.paragens[p.para]
            if p.tipo == "pe":
                pts = [[a[2], a[1]], [b[2], b[1]]]
            else:
                seq = rede.percurso[p.trip_planeada]
                i0 = next(i for i, x in enumerate(seq) if x[0] == p.de)
                i1 = next(i for i, x in enumerate(seq) if x[0] == p.para and i > i0)
                pts = [[rede.paragens[x[0]][2], rede.paragens[x[0]][1]] for x in seq[i0:i1 + 1]]
            segs.append({"path": pts, "cor": cor if p.tipo == "autocarro" else [120, 120, 120],
                         "nome": f"{'a pé' if p.tipo == 'pe' else 'linha ' + p.linha}"})
        return segs
    dados = []
    if atual is not None:
        dados += caminho(atual, [37, 128, 222])
    if melhor is not atual:
        dados += caminho(melhor, [0, 138, 26])
    o_ = rede.paragens[origem]
    pontos = [{"pos": [o_[2], o_[1]], "nome": "estou aqui", "cor": [20, 20, 20]}] + \
             [{"pos": [rede.paragens[d][2], rede.paragens[d][1]], "nome": "destino", "cor": [214, 69, 69]} for d in destinos[:1]]
    st.pydeck_chart(pdk.Deck(
        layers=[pdk.Layer("PathLayer", dados, get_path="path", get_color="cor", width_min_pixels=4, pickable=True),
                pdk.Layer("ScatterplotLayer", pontos, get_position="pos", get_fill_color="cor", get_radius=60, pickable=True)],
        initial_view_state=pdk.ViewState(latitude=o_[1], longitude=o_[2], zoom=13),
        tooltip={"text": "{nome}"}, map_style=None), width="stretch")
    st.caption("Azul: o caminho com o autocarro de que está à espera · verde: o caminho recomendado (se for outro) · cinzento: a pé.")

# ---------------------------------------------------------------------------
# Comparar duas opções: P(chegar pelo menos x minutos antes)
# ---------------------------------------------------------------------------
if len(ops) >= 2:
    st.markdown("#### Comparar duas opções")
    nomes_op = [("➜ " if o.atual else "") + rotulo(o) for o in ops]
    i_a_def = ops.index(melhor) if melhor is not atual else (1 if ops[0] is atual else 0)
    i_b_def = ops.index(atual) if atual is not None else (1 if i_a_def == 0 else 0)
    if i_b_def == i_a_def:
        i_b_def = (i_a_def + 1) % len(ops)
    ca_, cb_, cx_ = st.columns([1, 1, 0.8])
    ia = ca_.selectbox("Opção A", range(len(ops)), index=i_a_def, format_func=lambda i: nomes_op[i])
    ib = cb_.selectbox("Opção B", range(len(ops)), index=i_b_def, format_func=lambda i: nomes_op[i])
    x = cx_.slider("Pelo menos quantos minutos antes?", 0, 30, 5)
    if ia == ib:
        st.info("Escolha duas opções diferentes.")
    else:
        A, B = ops[ia], ops[ib]
        comp = comparar(A, B, range(0, 31))
        pa, pb = comp.iloc[x, 1], comp.iloc[x, 2]
        g = ganho_mediano(A, B)
        m1, m2, m3 = st.columns(3)
        m1.metric(f"A chega pelo menos {x} min antes de B", f"{100 * pa:.0f} %")
        m2.metric(f"B chega pelo menos {x} min antes de A", f"{100 * pb:.0f} %")
        m3.metric("Diferença típica (mediana)", "sem ligação em B" if g > 500 else
                  ("sem ligação em A" if g < -500 else f"A {abs(g):.0f} min {'antes' if g >= 0 else 'depois'}"))
        fig2, ax2 = plt.subplots(figsize=(11, 3.0))
        ax2.plot(comp["minutos"], 100 * comp.iloc[:, 1], color=estilo.CORES["verde"], lw=2.4, label=f"A chega ≥ x min antes de B")
        ax2.plot(comp["minutos"], 100 * comp.iloc[:, 2], color=estilo.CORES["azul"], lw=1.6, ls="--", label=f"B chega ≥ x min antes de A")
        ax2.axvline(x, color=estilo.TEXTO_2, lw=0.8, ls=":")
        ax2.set_xlabel("x (minutos)"); ax2.set_ylabel("probabilidade (%)"); ax2.set_ylim(0, 102)
        ax2.set_title(f"A = {nomes_op[ia]}   ·   B = {nomes_op[ib]}", fontsize=9)
        ax2.legend(fontsize=8)
        st.pyplot(fig2, width="stretch")
        st.caption("Cada opção é simulada 3000 vezes e as simulações são comparadas uma a uma. Os autocarros de opções "
                   "diferentes são sorteados de forma independente, por isso a comparação é aproximada. "
                   "\"Sem ligação\" conta como chegar muito tarde.")

# ---------------------------------------------------------------------------
# MDP (opcional)
# ---------------------------------------------------------------------------
if mdp_on:
    if prazo is None or prazo <= t + 5:
        st.info("A decisão ótima (MDP) precisa de um prazo pelo menos 5 minutos à frente.")
    else:
        from mdp import MDP, corredor

        @st.cache_resource(show_spinner="A resolver o MDP (backward induction)…", max_entries=8)
        def resolver_mdp(dia_, hora_ini, origem_, destinos_, prazo_, t0):
            rede_, sim_ = rede_para(dia_, hora_ini)
            M = MDP(rede_, sim_, list(destinos_), prazo_, t0, corredor(rede_, [origem_], list(destinos_), 1.5),
                    k=128, grupo=grupo_de(dia_), caminhada=10)
            for p in M.P:
                for s in M._destinos_bus(p):
                    sim_.candidatos(None, p, s)
            sim_._prefetch(grupo_de(dia_))
            M.preparar(verbose=False)
            M.resolver()
            return M
        M = resolver_mdp(dia, (t // 30) * 30, origem, tuple(destinos), prazo, max(t - 5, (t // 30) * 30 - 30))
        ok = M.simular_politica(origem, t, 1500, seed=1)
        st.markdown("#### Decisão ótima, paragem a paragem (MDP)")
        st.markdown(f"**Agora:** {M.descrever(origem, t)}. Seguindo a política (e voltando a decidir em cada "
                    f"paragem), chega a horas em **{100 * ok.mean():.0f} %** dos casos.")
        st.caption("A política MDP aceita qualquer autocarro que sirva o troço escolhido e no máximo 10 min a pé entre autocarros.")

with st.expander("Como é que isto funciona?"):
    st.markdown("""
- **Opções:** para cada linha que parte desta paragem nos próximos 40 min, o A* encontra o caminho mais rápido
  segundo o horário que **começa por essa linha** (com transbordo, se compensar). Junta-se o melhor caminho sem
  restrições, que pode começar a pé até outra paragem.
- **Previsão realista:** cada opção é simulada 3000 vezes com atrasos sorteados por um modelo aprendido com
  19 dias de dados reais do tempo real dos TUB (regressão de quantis por paragem, linha e hora).
- **Tempo real:** no modo "ao vivo" a dashboard lê o feed GTFS-Realtime dos TUB (no máximo de 30 em 30 s). Os
  autocarros já em circulação entram com o atraso que o feed prevê em cada paragem (incluindo as de
  transbordo); os que já passaram na paragem deixam de contar; os que ainda não partiram são sorteados pelo
  modelo. O modo "momento gravado" repete um instante da recolha, com a mesma lógica.
- **Veredito:** só recomenda mudar se a alternativa chegar claramente antes (pelo menos 2 min na mediana ou mais
  5 pontos de probabilidade de chegar a horas) e chegar antes em mais de metade das simulações.
- **Limitações:** os autocarros são simulados como independentes (num dia mau, todos se atrasam juntos); horário
  e atrasos válidos para as janelas recolhidas (manhã e fim de tarde).
""")