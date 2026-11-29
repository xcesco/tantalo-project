# 07 — Grafana e osservabilità

## Obiettivo

Grafana deve rendere chiaro in pochi secondi se Tantalo è in modalità **SIMULAZIONE**, se il ledger è coerente, se la policy permette nuovi ingressi e se gli agenti/model forecast aggiungono valore. Non è il componente che attiva il kill switch: le regole vivono nel Risk Engine.

## Dashboard

| ID | Nome | Metriche/pannelli | Fase |
|---|---|---|---|
| 01 | Command Center | NAV, P&L netto, returns, drawdown, esposizione, cash, broker, ultimo fill, modalità PAPER/LIVE | P0 |
| 02 | Market Intelligence | Candlestick OHLC, SMA200, momentum, spread, volume, data freshness | P0 |
| 03 | Portfolio & Risk | Positions, reservations per ordini in attesa, limiti, freeze status, rischi, recon mismatches | P0 |
| 04 | Strategy Arena | Equity curve comparative, Sharpe/Calmar, returns, turnover, benchmark, costi | P0 |
| 05 | Forecast Intelligence | Predictive fan chart p10–p90, forecast vs actual, accuracy per orizzonte, coverage, drift | P0 |
| 06 | Agent Activity | Proposte, reason codes, critic review, policy reject, trace, prompt/model version, latency | P1 |
| 07 | System Health | AGX Thor GPU/CPU/RAM/power/thermals, vLLM throughput/TTFT/TPOT, service uptime, DB/broker | P1 |
| 08 | News Intelligence | Sentiment time-series, eventi deduplicati, copertura fonti, macro calendar, relevance/novelty, data lag, contribuzione alla strategia | P1 |
| 09 | Global Risk Intelligence | Geografia eventi segnalati/curati/previsti, crisi alimentari, disastri, rotte shipping, fonte, ritardi e rischio di contaminazione | P1/P2 |

## Mockup funzionale (dati illustrativi)

**Command Center top row**: capitale simulato 10.000 EUR; NAV corrente; P&L netto; massimo drawdown; esposizione vs limite; `RISK_LOCKED`; `broker_connected`; `reconciliation_age_s`. Seconda riga: equity della strategia vs ETF buy-and-hold e static 60/40. Terza: ordini aperti, proposte e ultimi blocchi.

**Strategy Arena**: curve con data di partenza identica, stessa unità valutaria; tabella per strategia/versione con `P&L`, `maxDD`, `turnover`, commissioni, `risk_policy_version`, `sample_size`. Ogni strategia dispone di ledger da 10.000 EUR **indipendente**; attenzione a non sommare come fosse un portafoglio reale da 40.000 EUR.

**Forecast Intelligence**: grafico prezzi OHLC e ribbon probabilistico, markers della data di generazione e della data target; storico dei forecast non retrodatabile; errori valutati per modello, orizzonte e regime. Mostrare `n` di osservazioni e note sul rischio di pretraining leakage.

## News Intelligence — indicatori dedicati

Visualizzare fonti attive (BCE, Fed, Eurostat, GDELT e opzionali), news/eventi distinti, **tasso duplicati**, media publication-to-ingestion lag, ultimi `first_seen_at`, errori e retry, polarità per area/settore, trend di novelty, eventi con `UNKNOWN` e segnali news in conflitto con i prezzi. Grafana non interpreta una headline positiva come ordine BUY. La dashboard confronta **Quant only vs Quant + News vs Quant + News + System 1** su NAV, drawdown e costi, con campioni adeguati. Vedi [spec news](./13-news-intelligence-e-sentiment.md).

## Global Risk Intelligence — pannelli di scenario

Per conflitti, disastri, carestie e perturbazioni economiche aggiungere una vista geografica con tipizzazione `REPORTED/CURATED/FORECAST`, time-series di severità **non commensurabili** senza unità, latenza di ingestione, qualità delle fonti, indicatori IPC/FEWS e PortWatch, e benchmark finanziario con e senza tali feature. Nessun “risk score mondiale” arbitrario guida ordini automaticamente. Vedi [spec Global Risk](./14-global-risk-intelligence.md).

## Data layer

| Sistema | Ruolo | Modalità |
|---|---|---|
| PostgreSQL | Ledger, ordini, fills, posizioni, risk decisions, forecasts, valutazioni e metadata | Fonte autoritativa e transazionale |
| Parquet | Dati storici immutabili, snapshot e backtest datasets | Riproducibilità |
| InfluxDB | Time series e telemetria di mercato/servizi | Retention configurata; non sorgente ledger |
| Prometheus | Counters/gauges/histograms di servizi, GPU/vLLM | Monitoring operativo |
| Loki (opzionale) | Log strutturati con correlation ID | Mai secrets/prompt sensibili |
| Grafana | Dashboards e alert | Credenziale **read only** |

## Metriche Prometheus proposte

```text
trading_nav_eur{account="paper-quant"}
trading_cash_eur{account="paper-quant"}
trading_exposure_ratio{account="paper-quant"}
trading_drawdown_ratio{account="paper-quant"}
trading_orders_total{status="filled|rejected|cancelled"}
risk_decisions_total{decision="allow|reduce|reject"}
risk_locked{account="paper-quant"}
broker_connected{environment="paper"}
broker_reconciliation_age_seconds
market_data_age_seconds{instrument_id="..."}
forecast_accuracy_ratio{model="...",horizon="10"}
forecast_quantile_coverage_ratio{model="...",horizon="10"}
agent_inference_duration_seconds{agent="..."}
```

Non inserire label ad altissima cardinalità (`order_id`, `proposal_id`) in metriche Prometheus: usare PostgreSQL/log per drill-down. Nelle dashboard riportare esplicitamente se i dati sono **synthetic**, **backtest**, **paper** o **live**.

## Alert iniziali (da calibrare)

- Warning drawdown al 5% e freeze ingressi all'8% (limiti di policy, non massimo perdita garantita).
- Broker disconnected, token/auth expired, quote stale, ledger mismatch, ordine in stato UNKNOWN, rischio bloccato, possibili ordini duplicati.
- Drift dell'accuratezza/calibrazione dei forecast (solo se campione sufficiente); costi fuori soglia.
- Jetson alta temperatura, throttling, memoria/esaurimento disco, assenza metriche > soglia.
- Tutti gli alert critici hanno runbook, proprietario e correlazione con l'incidente nel DB.

## Riferimenti importabili

Vedi [`../docs/progetti-correlati/dashboard-grafana.md`](../docs/progetti-correlati/dashboard-grafana.md). In particolare Grafana 14632 (Freqtrade), 15956 (portfolio), 25571 (Jetson GenAI) e le dashboard vLLM. Le dashboard Jetson pubbliche sono spesso progettate per Orin: occorre adattare exporter/metriche a **Thor**.
