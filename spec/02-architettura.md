# 02 — Architettura e responsabilità

## Schema TO-BE

```mermaid
flowchart TD
  MD[Market Data Connectors] --> VAL[Validation / PIT snapshots]
  VAL --> STORE[(PostgreSQL / Parquet)]
  VAL --> MQTT[MQTT Mosquitto: realtime events / telemetry]
  STORE --> JOBS[Postgres outbox / inbox workers]
  JOBS --> MQTT
  VAL --> SIG[Quant Strategy Engine]
  VAL --> FORE[Forecast Service: Kronos / Chronos-2]
  VAL --> ANA[Agentic Analysis: Qwen/vLLM]
  NEWS[RSS/APIs: BCE, Fed, Eurostat, GDELT] --> NORM[News Intelligence: dedup + sentiment + relevance]
  NORM --> STORE
  NORM --> DEC[System 1: action classification]
  WORLD[GDELT + ACLED/UCDP + VIEWS + IPC/FEWS + GDACS + PortWatch] --> GLOBAL[Global Risk Intelligence]
  GLOBAL --> STORE
  GLOBAL --> DEC
  FORE --> SIG
  FORE --> DEC
  SIG --> DEC
  ANA --> DEC
  DEC --> PRO[Typed proposal + Critic]
  PRO --> RISK[Risk Engine: deterministic, fail-closed]
  RISK --> EXEC[Execution Service / outbox]
  EXEC --> BA[BrokerAdapter]
  BA --> SIM[Backtest / Paper / Live]
  BA --> RECON[Broker reconciliation]
  RECON --> RISK
  RECON --> STORE
  PRO --> STORE
  RISK --> STORE
  STORE --> GRAF[Grafana / Metrics / Alerts]
```

Il **Risk Engine** è separato dagli LLM a livello di processo/container, gira su CPU e non richiede CUDA; l'unico servizio abilitato alla trasmissione di ordini è l'Execution Service. I modelli non ricevono chiavi del broker né strumenti MCP con permesso di trading.

## Agenti proposti

| Agente | Funzione | Output |
|---|---|---|
| Market Analyst | Regime, trend, volatilità, spread, liquidità | Report JSON con evidenze temporali |
| News/Macro Analyst | Notizie rilevanti e dati macro *disponibili al momento* | Eventi con fonte, `published_at`, confidenza e limite |
| Strategy Agent | Confronta segnali quant/forecast con contesto | `TradeProposal` tipizzata |
| Critic Agent | Cerca incoerenze, dati obsoleti, controargomenti | `ProposalReview` senza poteri di bypass |
| Portfolio Analyst | Spiega rischio e esposizione, propone target | Target suggerito, non ordine |
| Operations Agent | Riassume stato, incidenti, rendimento e drift | Report e diagnosi |

Il primo rilascio può includere solo **Strategy/Market + Critic + Operations**, mantenendo gli altri spenti. Più agenti non implicano maggiore affidabilità.

## Servizi e strumenti

- **Python** per pipeline dati, strategie, forecast, simulazione e rischio; FastAPI / Pydantic per schema e API.
- **vLLM + Qwen su Thor** per il livello agentico, inferenza su richiesta. Modello/config/versione e context length pin; limiti di concorrenza per non saturare la memoria unificata.
- **Forecast Service** con container Python/PyTorch aarch64 distinto, API uniforme e tempi operativi batch settimanali; accelerazione GPU da misurare.
- **News Intelligence Engine** per fonti RSS/API licenziate, deduplica eventi, sentiment multilingue e macro-eventi; produce **news features point-in-time** per System 1, mai ordini. Vedi [spec News Intelligence](./13-news-intelligence-e-sentiment.md).
- **Global Risk Intelligence Engine** per conflitti, carestie, disastri e shock commerciali tramite GDELT, ACLED/UCDP, VIEWS, ReliefWeb, FEWS/IPC, GDACS, INFORM e PortWatch; solo feature osservabili point-in-time, distinte da forecast e news. Vedi [spec Global Risk](./14-global-risk-intelligence.md).
- **PostgreSQL** per ledger transazionale, eventi, proposte e versioni. **Parquet** per dati di ricerca storici; **InfluxDB** per metriche/serie temporali; **Grafana** per lettura.
- **Prometheus** per exporter e **Loki** facoltativo per logs; **Langfuse** per tracce agentiche previa rimozione di dati sensibili.
- **Docker Compose** sull'host per MVP; **Kafka non fa parte dell'architettura** ed è stato rimosso dalle configurazioni legacy.
- **Mosquitto/MQTT** per pub/sub leggero e telemetria; **PostgreSQL transactional outbox/inbox** per eventi finanziari persistenti, con polling e `LISTEN/NOTIFY` come wake-up opzionale. **PGMQ** estensione valutabile, non dipendenza obbligatoria. Dettagli: [specifica messaggistica](./11-messaging-e-code-postgresql-mqtt.md).

## Isolamento dei privilegi

- Agenti: lettura snapshot `market/news/positions` *sanificati* e scrittura soltanto in `proposals`.
- Risk: lettura di ledger/posizioni e policy versionata; output `RiskDecision` firmata/idempotente; nessuna modifica alle policy su richiesta dell'LLM.
- Execution: invia ordini validati al broker, riconcilia `fills`, cancella ordini in emergenza, ma **non** interpreta linguaggio naturale.
- Grafana: credenziale read-only; alert non possono aggirare policy.
- Secret store/env su host protetto; mai in repo, issue, prompt, screenshot o telemetria.

## Ciclo decisionale (versione settimanale)

1. Fine seduta: watermark dei dati, verifica completezza, snapshot immutabile.
2. Segnali SMA/momentum e forecast calcolati con soli dati disponibili.
3. Agentic review opzionale; produzione di proposte senza accesso a ordini.
4. Risk Engine calcola dimensione, limiti, freschezza, commissioni, esposizione, blocchi.
5. Sessione operativa successiva: nuova quotazione, rivalutazione vincoli, ordine **limit** con scadenza.
6. Ricezione ack/fill/partial fill, riconciliazione con broker, ledger, metriche.
7. Valutazione delle previsioni solo quando la finestra si chiude; confronto Strategie Arena.

## Fault model

- GPU/LLM down: strategie deterministiche continuano a generare *proposte* ove consentito; ingressi agentici non ancora autorizzati vengono bloccati.
- Gateway broker giù: **no nuovi ordini**, stato di connessione critico; non presumere che ordini pendenti siano cancellati.
- Database/ledger non disponibile: no nuovi ordini; reconcile on recovery.
- Dati stale: no nuovi acquisti; uscite seguono playbook di emergenza separato.
- Riavvio: replay idempotente dell'outbox PostgreSQL e riconciliazione broker **prima** di processare nuove decisioni.
- MQTT non disponibile: si possono accodare e ripubblicare le notifiche; **nessun ordine finanziario dipende dalla consegna MQTT**.

## Compatibilità ARM64: rischio da risolvere

vLLM su JetPack richiede una build compatibile con Thor; i modelli TSFM dipendono da PyTorch/aarch64. **IB Gateway/TWS non va dato per supportato su Thor senza test**: se non compatibile, collocare il gateway su macchina x86_64 in rete privata, mantenendo logica e rischio su Thor. L'obiettivo single-host è desiderato, non prioritario rispetto alla sicurezza.
