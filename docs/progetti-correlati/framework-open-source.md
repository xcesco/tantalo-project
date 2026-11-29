# Framework e repository open source

| Progetto | Sorgente | Da riutilizzare | Nota |
|---|---|---|---|
| TradingAgents | https://github.com/TauricResearch/TradingAgents | Analisti di mercato/notizie, orchestrazione e report | Non assumere profittabilità dei demo |
| Steward / quant-agent | https://github.com/yebof/quant-agent | Policy invarianti, memoria, autoevoluzione governata | Verificare audit, licenze e permessi |
| FunTrade | https://github.com/SpektrNO/fun-trade | ETF, portafoglio EUR, paper trading, Grafana | La v1 è un simulatore senza broker reale |
| TradingBrain | https://github.com/tvanderb/TradingBrain | Metriche di rischio, posizioni, log e Grafana | Crypto-first; riusare i concetti, non i segnali |
| rabinovitch13/Trading | https://github.com/rabinovitch13/Trading | LLM proposal + risk deterministico + IBKR paper | Ottimo caso di *postmortem* negativo |
| ai-trading-research-lab | https://github.com/datAgent77/ai-trading-research-lab | Walk-forward, paper execution, API IBKR | Controllare manutenzione e copertura test |
| regime-trader | https://github.com/vincal848/regime-trader | Regimi HMM, playbook, hard risk limits | Referenza di architettura sperimentale |
| Freqtrade | https://github.com/freqtrade/freqtrade | Dry-run, strategie, testing, gestione ordini | Pensato per crypto |
| VectorBT | https://github.com/polakowo/vectorbt | Screening e ricerca quantitativa | Non sostituisce un simulatore event-driven |
| Backtrader | https://github.com/mementum/backtrader | Broker simulator e struttura strategia | Verificare compatibilità runtime |

## Tecnologie del broker

- Documentazione API Interactive Brokers: https://www.interactivebrokers.com/docs
- Distinguere accuratamente `BacktestBroker`, `PaperBroker` e `LiveBroker`.
- Broker adapter in **sola lettura** per agenti; invio ordini consentito solo al servizio di esecuzione, dietro policy del Risk Engine.
- Verificare IB Gateway/TWS su **Linux ARM64**: non assumere supporto ufficiale sul Jetson; prevedere gateway su host separato (x86_64) se necessario. La migrazione a live non può dipendere da workaround non verificati.

## Checklist di adozione

- Leggere la licenza e mantenere la provenienza del codice.
- Testare aarch64, versioni CUDA/PyTorch su JetPack 7, container e SDK del broker.
- Riesaminare librerie e servizi che hanno accesso alle credenziali.
- Riprodurre il risultato con dati propri e snapshot immutabili.
- Preferire componenti piccoli o reimplementazioni testabili all'integrazione indiscriminata di interi bot.
