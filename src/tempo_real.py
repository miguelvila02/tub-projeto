"""
Ligação ao feed GTFS-Realtime dos TUB para a dashboard (o mesmo feed da recolha, src/recolha_rt.py).

Do feed `trip_updates` tira-se, para cada autocarro em circulação, a hora prevista de chegada a
cada uma das próximas paragens. Comparando com o horário, obtém-se o atraso previsto em cada uma.
Na dashboard isto serve para três coisas:

  1. preencher sozinho o atraso do autocarro de que a pessoa está à espera;
  2. fixar, na simulação, o atraso ao embarcar de TODOS os autocarros que já estão a caminho
     (não só o da linha escolhida), incluindo os das paragens de transbordo;
  3. saber que autocarros JÁ PASSARAM na paragem (deixaram de a ter nas próximas paragens),
     para a simulação não contar com eles.

Os autocarros que ainda não começaram a viagem não aparecem no feed: para esses continua a valer
o gerador aprendido.

Os TUB pediram uma frequência de pedidos moderada: a dashboard guarda a resposta 30 s.
"""
from __future__ import annotations

import gzip
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

try:
    from google.transit import gtfs_realtime_pb2
except ImportError:  # pragma: no cover
    gtfs_realtime_pb2 = None

from recolha_rt import FEEDS, descarregar

LISBOA = ZoneInfo("Europe/Lisbon")
PASSOU = "passou"


@dataclass
class EstadoRede:
    """O que o feed diz num instante."""
    instante: datetime                          # hora do feed (Lisboa)
    previsto: dict = field(default_factory=dict)   # trip -> {stop_sequence: atraso previsto (min)}
    proxima_seq: dict = field(default_factory=dict)  # trip -> menor stop_sequence ainda por servir
    erro: str | None = None

    @property
    def idade_s(self) -> float:
        return (datetime.now(LISBOA) - self.instante).total_seconds()

    @property
    def n_autocarros(self) -> int:
        return len(self.previsto)


def ler_feed(fonte: bytes | str | Path | None = None):
    """Lê o feed: bytes, um ficheiro .pb/.pb.gz guardado pela recolha, ou (None) o feed ao vivo."""
    if gtfs_realtime_pb2 is None:
        raise RuntimeError("falta o pacote gtfs-realtime-bindings (pip install gtfs-realtime-bindings)")
    if fonte is None:
        dados = descarregar(FEEDS["trip_updates"])
    elif isinstance(fonte, (str, Path)):
        p = Path(fonte)
        dados = gzip.open(p).read() if p.suffix == ".gz" else p.read_bytes()
    else:
        dados = fonte
    f = gtfs_realtime_pb2.FeedMessage()
    f.ParseFromString(dados)
    return f


def estado(feed, rede, stop_seq: dict) -> EstadoRede:
    """
    Atraso previsto (min) por autocarro e paragem, comparando com o horário da rede.
    stop_seq: {(trip, stop_id): stop_sequence} do GTFS (simulacao.stop_seq_de).
    """
    inst = datetime.fromtimestamp(feed.header.timestamp or time.time(), LISBOA)
    meia_noite = inst.replace(hour=0, minute=0, second=0, microsecond=0)
    plan = {}
    out = EstadoRede(inst)
    for e in feed.entity:
        if not e.HasField("trip_update"):
            continue
        tu = e.trip_update
        trip = tu.trip.trip_id
        if trip not in rede.percurso:
            continue
        if trip not in plan:
            plan[trip] = {stop_seq.get((trip, p)): cheg for p, cheg, _ in rede.percurso[trip]}
        d, seqs = {}, []
        for u in tu.stop_time_update:
            t = u.arrival.time or u.departure.time
            if not t:
                continue
            seq = u.stop_sequence or stop_seq.get((trip, u.stop_id))
            if seq is None or seq not in plan[trip]:
                continue
            prev_min = (datetime.fromtimestamp(t, LISBOA) - meia_noite).total_seconds() / 60
            d[seq] = prev_min - plan[trip][seq]
            seqs.append(seq)
        if d:
            out.previsto[trip] = d
            out.proxima_seq[trip] = min(seqs)
    return out


def estado_ao_vivo(rede, stop_seq: dict, fonte=None) -> EstadoRede:
    """Como `estado`, mas nunca lança exceção: em caso de falha devolve um EstadoRede vazio com o erro."""
    try:
        return estado(ler_feed(fonte), rede, stop_seq)
    except Exception as erro:  # rede em baixo, feed vazio, etc.
        return EstadoRede(datetime.now(LISBOA), erro=str(erro))


def atrasos_fixos(est: EstadoRede) -> dict:
    """
    Para o SimuladorAprendido: trip -> {stop_sequence: atraso previsto, ou PASSOU para as
    paragens que o autocarro já deixou para trás}.
    """
    out = {}
    for trip, d in est.previsto.items():
        m = dict(d)
        m["_min"] = est.proxima_seq[trip]          # paragens com seq menor já foram servidas
        out[trip] = m
    return out


def atraso_em(est: EstadoRede, trip: str, seq: int):
    """Atraso previsto do autocarro `trip` na paragem `seq`: número, PASSOU, ou None (sem informação)."""
    d = est.previsto.get(trip)
    if d is None:
        return None
    if seq < est.proxima_seq[trip]:
        return PASSOU
    if seq in d:
        return d[seq]
    perto = [s for s in d if abs(s - seq) <= 3]
    return d[min(perto, key=lambda s: abs(s - seq))] if perto else None