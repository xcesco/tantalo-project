# Grafana: dashboard da cui prendere ispirazione

| Riferimento | Link | Pannelli da riusare |
|---|---|---|
| Freqtrade | https://grafana.com/grafana/dashboards/14632-freqtrade/ | P&L, posizioni, operazioni, commissioni |
| Stock Portfolio | https://grafana.com/grafana/dashboards/15956-stock-portfolio/ | Equity curve, patrimonio, confronto benchmark |
| Jetson GenAI Dashboard | https://grafana.com/grafana/dashboards/25571-jetson-genai-dashboard/ | CPU, GPU, RAM, temperatura, power, inferenza; **nato su Orin**, adattare a Thor |
| vLLM observability | https://github.com/vllm-project/vllm/tree/main/examples/observability/dashboards/grafana | Throughput, TTFT/TPOT, cache, concorrenti, errori |
| FunTrade | https://github.com/SpektrNO/fun-trade | Market/Model/Paper dashboards integrati |
| TradingBrain | https://github.com/tvanderb/TradingBrain | Gestione fondi, candidati, posizioni, risk metrics |
| AutoTrader | https://autotrader.readthedocs.io/en/stable/tutorials/misc/dashboarding.html | Trading dashboard e portafoglio |
| FreqDash | https://github.com/ecoppen/freqdash | Confronto di più strategie, entrate/uscite (non Grafana) |

## Sette dashboard richieste

1. **Command Center**: capitale simulato, equity, capitale investito, cash, P&L netto, drawdown, differenza benchmark, stato paper/live, ultimo aggiornamento.
2. **Market Intelligence**: candlestick, volumi, SMA200, momentum, spread, data freshness.
3. **Portfolio & Risk**: esposizione, stop/gate, drawdown, ordini pendenti, posizioni effettive e mark-to-market, alert.
4. **Strategy Arena**: più strategie con ledger virtuali indipendenti, stessi dati e costi; equity sovrapposte, Sharpe/Calmar, turnover, benchmark.
5. **Forecast Intelligence**: quantili, ribbon p10–p90, forecast vs actual, accuracy a 5/10/20 sedute, calibrazione, drift, coverage.
6. **Agent Activity**: proposte, motivazioni, policy pass/fail, risk decisions, prompt/model version, trace, incidenti e costo inferenza.
7. **System Health**: Jetson AGX Thor, GPU/memoria unificata, potenza, thermals, vLLM, broker, container, storage e restart.

## Fonti dati

- **PostgreSQL**: sorgente autoritativa per cash, ordini, fill, posizioni, proposte e previsioni append-only.
- **InfluxDB**: metriche continue e serie temporali, già usato nel vecchio Tantalo; definire retention e downsampling.
- **Prometheus**: metriche applicative (`trading_orders_total`, `risk_rejections_total`, `broker_connected`, `data_lag_seconds`, `model_inference_seconds`...).
- **Loki/Log**: eventi correlati da `correlation_id` e `proposal_id`; non salvare segreti nei log.
- **Grafana**: sola lettura sui dati di trading, alert e dashboard; un guasto a Grafana non deve interrompere Risk Engine o consentire nuovi ordini.

## Alert iniziali (da calibrare)

- `paper/live` molto visibile in ogni pannello; mai confondere un risultato simulato con denaro reale.
- Drawdown 5% warning, 8% freeze nuovi ingressi; **non sono garanzie di perdita massima**.
- Broker disconnesso, riconciliazione scaduta, posizioni sconosciute, dati obsoleti, risk reject, proposte duplicate, errore modello, esaurimento disco o temperatura eccessiva.
- Le reazioni critiche devono essere codificate **nel Risk Engine**, non affidate ai tempi di recapito di Grafana Alerting.
