# Casi studio: risultati e lezioni

Aggiornato al **29 novembre 2026**. Distinguiamo risultati dichiarati dagli autori e verifiche indipendenti.

| Progetto | Evidenza | Risultato pubblicato | Avvertenze |
|---|---|---|---|
| **Inside the Trading Loop** (2026) | B, conto paper | +34,5% 11/03–28/08/2026 contro SPY +14,4% | Drawdown più elevato; finestra di 5,5 mesi; contributo del solo LLM non isolato |
| **Steward** (2026) | B, paper su mercato live | 102 sedute, 1.632 chiamate LLM, protezione in un evento di calo settoriale | Non è un track record con denaro reale; dati riportati dagli autori |
| **HKU Agentic Trader** (2026) | B, simulazione FX su prezzi live | Fase pubblicata nel luglio 2026: Qwen ~+9,9%, DeepSeek ~−15,1% | FX, periodi brevi, leaderboard dinamica |
| **Alpha Arena / nof1** (2025) | A, derivati crypto con soldi reali | Stagione 1: Qwen3-Max ~+20,3% nella ricostruzione delle operazioni | Ampie perdite per molti modelli, drawdown e leva non adatti al nostro MVP |
| **TradingAgents** | C/D, ricerca e framework | Esempi positivi in backtest pubblicati dagli autori | Esistono contestazioni di riproducibilità; nessun vantaggio live dimostrato |
| **rabinovitch13/Trading** (2026) | B, paper ~10 settimane | Report del progetto: +1,24% contro S&P 500 +4,23% | Esempio di mancato vantaggio, utile come criterio di arresto |

## Inside the Trading Loop

Fonte primaria: https://arxiv.org/abs/2611.11657

Combina analisti LLM, osservazioni macro/notizie, costruzione di portafoglio basata su momentum, cash management ed esecuzione a regole. Gli autori riportano **+34,5%** su conto paper da marzo ad agosto 2026 contro **+14,4%** di SPY nello stesso periodo, con rischio di drawdown sensibilmente maggiore. Non è corretto attribuire il risultato integralmente all'LLM. **Da studiare:** test di ablazione `momentum` vs `momentum + analisti`, volumi e costi per operazione, drawdown e rischio di overfitting.

## Steward — Governed Self-Evolution

- Paper: https://arxiv.org/abs/2610.30557
- Repository: https://github.com/yebof/quant-agent

Quattro analisti, Portfolio Manager, memoria condivisa, valutazione delle decisioni e auto-evoluzione *governata*. Il nucleo deterministico delle regole sugli ordini e sul rischio è escluso dalle modifiche autonome. Gli autori riferiscono **102 giorni di attività prospettica su conto paper** e 1.632 chiamate LLM; “live deployment” non significa necessariamente capitale realmente investito. **Da studiare:** schema tipizzato delle proposte, policy immutabili, rollback, event log e approvazione delle nuove strategie.

## HKU Agentic Trader

- Rapporto istituzionale: https://www.hkubs.hku.hk/media/school-news/testing-ai-in-the-real-world-hku-business-school-released-ai-agents-trading-performance/
- Leaderboard: https://trade-agent-aiel-hku.com/

Confronta agenti LLM in un ambiente FX con dati di mercato correnti e ordini simulati. La fotografia della fase pubblicata a luglio 2026 va da circa **+9,9%** a **−15,1%** tra modelli. La classifica consultabile oggi non equivale necessariamente alla stessa finestra temporale. **Da studiare:** benchmark simultaneo, tutti gli agenti sottoposti a uguali opportunità e stesso capitale iniziale.

## Alpha Arena — nof1

- Sito: https://www.alphaarena.ai/
- Ricostruzione terza: https://tradingagentstack.com/alpha-arena-results/

Esperimento con conto reale su derivati crypto. Alcuni modelli hanno chiuso singole finestre in attivo; molti altri in perdita, spesso significativa. Ricostruzioni delle operazioni e leaderboard possono differire per date e contabilizzazione. **Per Tantalo:** non copiare leva o contratti perpetual; usare i report come riferimento per equity curve, esposizione, costi e tail-risk.

## TradingAgents

- Repository: https://github.com/TauricResearch/TradingAgents
- Issue sulla riproducibilità: https://github.com/TauricResearch/TradingAgents/issues/168

Framework con analisti specializzati e dibattito/decisione agentica. È una buona fonte di pattern software, non un rendimento verificato in produzione. **Da studiare:** orchestrazione degli specialisti e analisi di contributo di ciascun agente; evitare accesso involontario a notizie pubblicate dopo il segnale.

## Studio con risultato negativo: rabinovitch13/Trading

Repository: https://github.com/rabinovitch13/Trading

Proposta LLM -> validatori Python -> broker IBKR paper, con reporting esplicito. È notevole perché il progetto pubblica risultati inferiori al benchmark e sceglie di archiviarli. **Per Tantalo:** il “NO-GO” dev'essere un esito accettabile, non un fallimento da nascondere o una ragione per rifare ottimizzazioni sul test finale.

## Conclusione

Questi casi documentano che un agente può produrre profitti **in alcuni intervalli**, ma non dimostrano che possa “guadagnare sempre”. Il criterio centrale di Tantalo sarà il vantaggio netto **corretto per il rischio** contro strategie semplici, con valutazione prospettica e controlli operativi deterministici.
