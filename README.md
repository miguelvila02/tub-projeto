# Chegar a horas em Braga

**Procura informada, cadeias de Markov, simulação de Monte Carlo, decisão sequencial (MDP) e aprendizagem automática na rede dos TUB**

Projeto de valorização da unidade curricular de Inteligência Artificial
(Licenciatura em Ciência de Dados Aplicada, Universidade Católica Portuguesa — Braga, 2026/27).
Autor: Luís Miguel Vila · Docente: Prof. Armindo Lobo.

> **Pergunta:** a que horas devo sair, e por que rota, para chegar ao destino antes de uma hora
> limite com uma probabilidade elevada (90 % ou 95 %)?

As apps de transportes calculam rotas como se os autocarros fossem pontuais. Este projeto recolhe
os dados de tempo real dos Transportes Urbanos de Braga (TUB), mede onde e quando o horário falha
e combina várias técnicas de IA para responder à pergunta com uma probabilidade:

| Técnica | Pergunta a que responde |
|---|---|
| Procura informada (A\*) | Qual é a rota mais rápida segundo o horário? |
| Séries temporais e análise de desvios | Onde e quando é que o horário falha? |
| Cadeia de Markov | Como é que um atraso se propaga ao longo da viagem? |
| Simulação de Monte Carlo | Com que probabilidade chego a horas? |
| Processo de decisão de Markov (MDP) | O que devo fazer em cada paragem para maximizar essa probabilidade? |
| Aprendizagem automática | Consigo prever atrasos e passagens desviantes com mais precisão, aprendendo com os dados? |

---

## Resultados principais

Dados de 19 dias (25/11 a 13/12/2026): 276 mil passagens de autocarros por paragens, 65 linhas.
Os modelos foram estimados com os dias até 8/12 e avaliados com os dias de 9 a 13/12.

- **O horário é otimista.** Em 487 planos de viagem repetidos com os atrasos reais, o horário
  prometia chegar a tempo em 85 % dos casos; chegou-se em **64 %**. Com transbordo, só 50 %.
- **A simulação acerta.** A\* + Markov + Monte Carlo previu 65 % (Brier score **0,097**, contra
  0,217 do horário).
- **Os atrasos têm hora marcada.** Nos dias úteis o atraso mediano chega a **+15 min** entre as
  17h30 e as 18h30; de manhã e aos fins de semana a rede anda a horas.
- **O atraso nasce em poucos troços e não recupera.** 75 troços do centro são subestimados todos os
  dias (265 têm folga); na ponta da tarde, um atraso grave precisaria de 158 paragens para recuperar.
- **Exemplo concreto:** para chegar à UCP às 9h00, o horário diz que se pode sair da Nova Estação às
  8h49; para ter 90 % de certeza, é preciso sair às **8h32**.
- **Decidir pelo caminho compensa.** Uma política MDP (em cada paragem e minuto: esperar, andar ou
  apanhar o primeiro autocarro que sirva) chegou a horas em **68 %** das viagens de teste, contra
  63 % do melhor plano fixo do A\* (p ≈ 0,002). No exemplo da UCP, a última saída com 90 % passa
  das 8h32 para as **8h40**.
- **Aprender com os dados reduz o erro para metade.** Um modelo de gradient boosting prevê o atraso
  de um autocarro daqui a 20 paragens com erro de **2,2 min**, contra 4,3 do AR(1) e 4,9 da cadeia de
  Markov, porque aprende onde nas rotas se ganha e perde tempo. Os 10 % de passagens com maior risco
  contêm 41 % das desviantes. Dados sintéticos (ruído, k-means, SMOTE) não melhoraram nenhum modelo.
- **Simular com atrasos aprendidos.** Um gerador de atrasos por regressão de quantis substitui a
  cadeia de Markov na simulação: as distribuições ficam muito mais realistas (CRPS para metade), o
  Monte Carlo melhora pouco (Brier 0,097 → 0,090) e o MDP chega a horas mais vezes (68 % contra 65 %).

O relatório completo está em [`relatorio/relatorio_final.tex`](relatorio/relatorio_final.tex).

---

## Estrutura do repositório

```
tub-projeto/
├── .github/workflows/recolha.yml   # recolha automática do tempo real (GitHub Actions)
├── scripts/descarregar_dados.sh    # traz os dados recolhidos do GitHub para o computador
├── src/
│   ├── gtfs.py                     # ler, limpar e filtrar o horário GTFS
│   ├── grafo.py                    # grafo dependente do tempo: estados (paragem, hora)
│   ├── procura.py                  # formulação e algoritmos (custo uniforme, A*, A* pesado, gulosa, feixe)
│   ├── experiencias_procura.py     # comparação dos algoritmos em 105 casos
│   ├── recolha_rt.py               # recolha do feed GTFS-Realtime
│   ├── meteo.py                    # precipitação e temperatura horárias (Open-Meteo)
│   ├── ver_pb.py                   # ver um ficheiro .pb.gz em tabela
│   ├── processar_rt.py             # .pb.gz → passagens com hora real, atraso e qualidade
│   ├── desvios.py                  # desvio real vs. planeado por troço, ranking, séries para a STL
│   ├── previsao.py                 # previsão do tempo de percurso (walk-forward)
│   ├── markov.py                   # cadeia de Markov dos atrasos
│   ├── simulacao.py                # simulação de Monte Carlo das rotas e replay com dados reais
│   ├── mdp.py                      # MDP: política ótima por backward induction, simulação e replay
│   ├── aprendizagem.py             # variáveis para aprendizagem, target encoding sem batota, dados sintéticos
│   ├── gerador.py                  # gerador de atrasos aprendido (quantis) e simulador que o usa
│   ├── assistente.py               # lógica da dashboard: opções, simulação, veredito, comparação
│   ├── tempo_real.py               # leitura do feed GTFS-Realtime ao vivo (ou de um ficheiro gravado)
│   └── estilo.py                   # cores e estilo comuns dos gráficos
├── dashboard/app.py                # dashboard "Chego a horas?" (Streamlit)
├── notebooks/                      # análise, por ordem (ver abaixo)
├── dados/                          # GTFS, tempo real e meteorologia (os brutos não vão para o git)
├── resultados/                     # tabelas produzidas pelos scripts e notebooks
├── figuras/                        # figuras produzidas pelos notebooks
└── relatorio/                      # LaTeX: proposta e relatório final
```

### Notebooks

| Notebook | Conteúdo |
|---|---|
| `01_rede_gtfs` | Rede dos TUB, erros no GTFS, mapa, oferta por hora, velocidades |
| `02_tempo_real_atrasos` | Hora real e validação com GPS, atrasos por hora, linha e tipo de dia, chuva, erro das previsões da app |
| `03_procura` | Formulação, admissibilidade da heurística, comparação de algoritmos, eixo W, *b\**, poda, "dente de serra" |
| `04_previsao_trocos` | Previsão do tempo de percurso por meia hora (walk-forward), 25 troços consecutivos |
| `05_markov` | Cadeia de Markov: matrizes por franja, IC por bootstrap, estacionária, recuperação, teste de ordem, comparação, resíduos |
| `06_monte_carlo` | Probabilidade de chegar a horas, folga necessária, transbordos, rota robusta, validação (Brier) |
| `07_desvios_stl` | Desvios por troço, classificação, ranking com IC, mapa, decomposição STL, tempos recomendados |
| `08_mdp` | Processo de decisão de Markov: formulação, política ótima, mapa da função valor, caminhada, validação com os atrasos reais |
| `09_aprendizagem` | Gradient boosting, random forest e regressões para prever atrasos e desvios; deteção de passagens desviantes; Isolation Forest; experiência com dados sintéticos |
| `10_simulacao_aprendida` | Monte Carlo e MDP com o gerador de atrasos aprendido: realismo (CRPS), validação com os atrasos reais |
| `11_conclusoes` | Síntese: respostas às perguntas do projeto, painel de resultados, o que cada técnica deu, sugestões aos TUB |

Os notebooks 02 e 04 a 11 usam `dados/gtfs_rt/processados/passagens.csv`. As figuras ficam em
`figuras/` e são usadas pelo relatório.

---

## Instalação

Com conda (recomendado):

```bash
conda env create -f environment.yml
conda activate tub-projeto
```

Para atualizar o ambiente depois de mudar o `environment.yml`:

```bash
conda env update -f environment.yml --prune
```

Sem conda: `pip install -r requirements.txt`.

O `aima-python` (implementação de referência do livro) é opcional — a procura usa uma
implementação própria, mais rápida, com a mesma interface `Problem`:

```bash
git clone https://github.com/aimacode/aima-python.git lib/aima-python
```

---

## Como reproduzir

### 1. Horário (GTFS)

Descarregar o GTFS dos TUB (<https://dados.gov.pt/pt/datasets/gtfs-transportes-urbanos-de-braga/>),
descompactar para `dados/gtfs/` e verificar:

```bash
python src/gtfs.py
```

### 2. Recolha do tempo real

Os TUB disponibilizam dois feeds GTFS-Realtime: `trip_updates` (previsões de chegada) e
`vehicle_positions` (posição GPS). O `src/recolha_rt.py` guarda-os a cada minuto, todos os dias,
das 6h30 às 10h30 e das 16h30 às 19h30 (hora de Lisboa), em `dados/gtfs_rt/brutos/AAAA-MM-DD/`.

> **Os TUB pediram uma frequência moderada.** Não usar intervalos abaixo de 60 s sem necessidade
> (o script recusa menos de 30 s).

**Automática, no GitHub (recomendada).** O workflow `.github/workflows/recolha.yml` corre nos
servidores do GitHub, sem o computador ligado. Como os agendamentos do GitHub atrasam muito, o
disparo é feito por um agendador externo (cron-job.org) através da API `workflow_dispatch`.

1. Fazer push do projeto (repositório público, para ter minutos gratuitos suficientes).
2. Testar em **Actions → Recolha GTFS-RT → Run workflow**, com "Só um pedido" marcado.
3. Para trazer os dados para o computador:

```bash
bash scripts/descarregar_dados.sh
```

Os artefactos ficam 90 dias no GitHub. O script só descarrega o que ainda não tens e junta também
a meteorologia em `dados/meteo/meteo_braga.csv`.

**No computador (alternativa).**

```bash
python src/recolha_rt.py --uma-vez     # teste rápido
python src/recolha_rt.py               # fica a correr nas janelas definidas
```

> Nunca colar tokens do GitHub em chats, ficheiros ou capturas de ecrã. No terminal, usar uma
> variável (`TOKEN='...'` e depois `$TOKEN`).

### 3. Processar

```bash
python src/processar_rt.py
```

Gera em `dados/gtfs_rt/processados/`:

- `passagens.csv` — uma linha por viagem × paragem, com hora real, atraso, qualidade
  (`boa` / `imprecisa` / `suspeita`) e meteorologia;
- `tempos_trocos.csv` — tempos de percurso por troço e franja;
- `previsoes.csv` — todas as previsões do feed (para medir o erro da app; usar
  `--sem-previsoes` para não o gerar, porque é grande).

### 4. Análise

```bash
python src/experiencias_procura.py     # comparação dos algoritmos (resultados/ e figuras/eixo_w.png)
jupyter lab notebooks/                 # correr os notebooks 01 a 11 por ordem
```

### 5. Relatório

```bash
cd relatorio
pdflatex relatorio_final.tex && pdflatex relatorio_final.tex
```

As figuras são lidas de `../figuras/`, por isso os notebooks têm de ter sido corridos antes.

---

## Dashboard: "Chego a horas?"

Uma dashboard para o passageiro que está numa paragem à espera de um autocarro:

- diz se **já está no melhor caminho** ou se **compensa apanhar outro** (e depois outro) para chegar
  primeiro, com o ganho em minutos e em probabilidade de chegar a horas;
- mostra o que o **horário diz** ao lado do que é **realista** (chegada mais provável, intervalo a 80 %,
  probabilidade de chegar até ao prazo);
- liga-se ao **feed em tempo real dos TUB**: os autocarros já a caminho entram com o atraso que o feed
  prevê (também nas paragens de transbordo) e os que já passaram deixam de contar; a lista de linhas mostra
  a previsão ao vivo (ex.: "8h22 · ao vivo +13 min (8h35)");
- deixa corrigir o atraso à mão (se o painel da paragem disser outra coisa) e recalcula;
- compara duas opções: **probabilidade de uma chegar pelo menos x minutos antes da outra**;
- opcionalmente, mostra a decisão ótima paragem a paragem (MDP).

```bash
streamlit run dashboard/app.py
```

Três fontes, escolhidas na barra lateral:

| Fonte | O que faz |
|---|---|
| **Ao vivo (feed dos TUB)** | usa a hora atual e lê o feed GTFS-Realtime público (no máximo de 30 em 30 s, como os TUB pediram; botão "Atualizar") |
| **Momento gravado (recolha)** | repete um instante da recolha (`dados/gtfs_rt/brutos/`), com a mesma lógica; útil sem internet ou para a apresentação |
| **Só simulação** | escolhe-se dia e hora; atrasos só do modelo aprendido |

O modo ao vivo precisa de internet e de autocarros em circulação; se o feed falhar, a dashboard avisa e
continua só com a simulação. A primeira execução ajusta o gerador de atrasos (~2 min) e guarda-o em
`resultados/modelos/`; as seguintes abrem em segundos. A previsão é mais fiável nas horas recolhidas
(6h30–10h30 e 16h30–19h30) e para paragens e destinos dentro de 4 km do centro.

## Método, em resumo

- **Hora real de passagem.** O feed não tem campo de atraso: a hora real é a última previsão feita
  para a paragem antes de ela desaparecer do feed. Validada com o GPS: 91 % a menos de 1 minuto.
- **Procura.** Estado = (paragem, hora); ações = apanhar a próxima viagem de uma linha ou andar a
  pé até 400 m; heurística = distância em linha reta ÷ velocidade máxima da rede (admissível e
  consistente); poda de ações dominadas e por dominância de paragem.
- **Desvios.** Troço = par de paragens consecutivas; desvio = tempo real − tempo planeado.
  Indicadores robustos (mediana, P85/P95, MAD), índice de persistência, ranking com IC por
  bootstrap de dias, decomposição STL.
- **Previsão.** Média por meia hora dos dias anteriores do mesmo tipo, validada em walk-forward.
- **Markov.** Quatro estados de atraso (adiantado, a tempo, ligeiro, grave), passo = uma paragem,
  uma matriz por tipo de dia e franja horária.
- **Monte Carlo.** Cada plano do A\* é simulado 5000 vezes com atrasos sorteados pela cadeia;
  validação com os atrasos reais dos dias de teste (Brier score e calibração).
- **MDP.** Estado = (paragem, minuto, minutos a pé desde o último autocarro); ações = esperar,
  andar até uma paragem vizinha, apanhar o primeiro autocarro de qualquer linha para uma paragem
  seguinte; transições sorteadas com a cadeia de Markov; recompensa 1 se chegar até ao prazo.
  Resolvido exatamente por *backward induction* (o tempo só avança). Caminhada limitada a 10 min
  entre autocarros; a versão sem limite chega a mandar fazer tudo a pé.
- **Aprendizagem.** Variáveis de calendário, histórico (*target encoding* aprendido só no treino e,
  nos dias de treino, sem o próprio dia) e tempo real (atraso atual, troços anteriores, autocarros
  recentes). Modelos do scikit-learn: regressão linear e logística, random forest, gradient boosting
  (também por quantis, para intervalos) e Isolation Forest.
- **Validação.** Treino de 25/11 a 8/12, teste de 9 a 13/12, igual em todos os modelos.

## Limitações

- 19 dias de dados: sem tendência longa, sazonalidade semanal ou efeito da época escolar.
- O feed não dá a hora de partida (o tempo parado na paragem não se separa do tempo em andamento),
  cobre 60–85 % das viagens e não mostra atrasos acima de ~30 min.
- A simulação usa um plano fixo e trata os autocarros como independentes entre si.
- O MDP não usa o que a app mostra sobre os próximos autocarros e só foi testado com prazo às 9h00.
- Os modelos aprendidos usam hiperparâmetros fixos e foram avaliados em 5 dias de teste.

## Trabalho futuro

- **POMDP:** acrescentar ao estado do MDP a previsão da app para os próximos autocarros; uma
  recompensa que penalize os minutos a pé; testar o prazo do fim da tarde.
- Efeito do dia comum a todos os autocarros na simulação; mais estados na cadeia de Markov.
- Efeito do dia comum a todos os autocarros na simulação (a peça que falta à Markov e ao gerador aprendido).
- A\* com tempos estimados (P50/P85 por troço e franja) em vez do horário.
- Continuar a recolha nas férias escolares; pedir aos TUB dados históricos e a hora de partida.

## Estado do projeto

- [x] Proposta, PEAS e planeamento
- [x] Ambiente, repositório e recolha automática (19 dias recolhidos)
- [x] GTFS, grafo dependente do tempo e procura (A\* e variantes)
- [x] Processamento do tempo real e validação com GPS
- [x] Análise de desvios por troço e decomposição STL
- [x] Previsão do tempo de percurso
- [x] Cadeia de Markov
- [x] Simulação de Monte Carlo e validação
- [x] Relatório final e apresentação
- [x] Extensão MDP
- [x] Aprendizagem automática (previsão e deteção de desvios)
- [x] Simulação com atrasos aprendidos
- [x] Notebook de conclusões
- [x] Dashboard ao passageiro

## Agradecimentos

Aos Transportes Urbanos de Braga, pelo acesso ao feed GTFS-Realtime.
Dados meteorológicos: [Open-Meteo](https://open-meteo.com/).