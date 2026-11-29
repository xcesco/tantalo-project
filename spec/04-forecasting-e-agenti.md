# 04 — Forecasting engine e agenti LLM

## Obiettivo di ricerca

Verificare se modelli Time-Series Foundation Model (TSFM) e agenti LLM aggiungano valore **economico misurabile** rispetto a SMA200/momentum e buy-and-hold; un forecast preciso sul prezzo non implica un profitto attuabile.

## Forecast engine

Implementare `Forecaster` come interfaccia astratta, con adattatori:

- **Kronos** — financial OHLCV: https://github.com/shiyu-coder/Kronos
- **Chronos-2** — quantili probabilistici: https://github.com/amazon-science/chronos-forecasting
- **TimesFM** e **Moirai 2** — baseline opzionali: https://github.com/google-research/timesfm e https://github.com/SalesforceAIResearch/uni2ts
- **Naive** — no-change, drift storico e regressori/statistiche elementari.

API logica: `forecast(instrument_id, as_of_utc, horizon_sessions=10, model_id='kronos') -> ForecastRecord`.

Campi output: `model_version`, `data_snapshot_id`, `generated_at`, `available_at`, `target_session`, `return_p10/p50/p90`, `direction_signal`, `confidence_calibration_id`, `latency_ms`, `status`; raw output opzionale conservato. Quantili corretti solo quando la libreria/modello li produce o quando derivati mediante procedura esplicita e calibrata; non inventare distribuzioni.

**Persistenza append-only**; ogni forecast valutato quando la sua scadenza è trascorsa. Orizzonti 5, 10, 20 **sedute**. Registrare incompletezza dati, drift, intervalli di confidenza, baseline naive e disponibilità del modello al tempo della previsione.

### Evidenza contraria

La valutazione preregistrata su futures intraday in https://arxiv.org/abs/2611.12141 ha trovato che nessuna delle 160 combinazioni principali testate batteva il forecast invariato. Ciò non risolve il nostro esperimento su ETF weekly, ma impone una verifica rigorosa e possibilità di escludere del tutto i TSFM.

### AGX Thor

- PyTorch/aarch64 e compatibilità JetPack da verificare modello per modello.
- Poca necessità di GPU continua per inferenze giornaliere/settimanali; schedulare i batch quando vLLM non monopolizza memoria.
- Registrare peak RAM unificata, tempi a freddo/a caldo, latency, throughput, power draw, degrado termico, GPU utilization.
- Non promettere speedup rispetto a RTX desktop senza benchmark su Thor.

## Agenti LLM

| Agente | Input vincolato | Output strutturato |
|---|---|---|
| Market Analyst | OHLCV, trend, vol e spread entro `as_of` | Report regime + spiegazione |
| News/Macro Analyst (P2) | Fonti temporali verificate | Eventi con fonte, data e limiti |
| Strategy Agent | Segnali approvati, forecasts, portafoglio | `TradeProposal` |
| Critic | Proposta e prove disponibili | Obiezioni + richiesta di HOLD |
| Operations | Risk decisions, forecast eval, broker state | Report e incidenti |

Non trattare consenso fra agenti come indice di probabilità finanziaria. Il Critic può bloccare una proposta, mai elevare limiti. Nessun input da notizie/web in stato di `system` e nessuna istruzione esterna può modificare policy o credenziali (difesa prompt injection).

## Versioning e auto-miglioramento governato

I modelli possono suggerire ipotesi e aperture di issue, non applicare da soli modifiche ai prompt o alle regole live. Ogni candidato viene versionato, testato offline e promosso solo con decisione esplicita, anche dopo risultati di forward test. I prompt di Risk Engine e l'ordine arithmetic **non esistono**: sono codice deterministico protetto.

## Metriche

- Forecast: `directional_accuracy`, Brier se `p_up` calibrata, quantile loss/coverage, MAE/RMSE su returns, drift del residuo; numero di previsioni valutate.
- Agent: percentuale proposte valide, rifiuti risk, incidenti, token/input/output, costo stimato di inferenza, latenza e uptime.
- Trading: P&L netto, turnover, profit factor e rischio misurati sul **portafoglio intero**, non su una selezione di soli segnali riusciti.

**Nota test storico**: zero-shot non è sinonimo di dati di pretraining antecedenti alla finestra di test. Per modelli pubblici non auditabili, distinguere *retrospettivo potenzialmente contaminato* da *prospettico*. Il backtest non è sufficiente da solo ad autorizzare il live.
