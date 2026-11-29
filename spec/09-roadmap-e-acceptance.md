# 09 — Roadmap, issue e criteri di accettazione

Ogni fase ha un **gate**: in assenza delle prove richieste si resta nella fase precedente. Lo sviluppo non impone una data in cui versare capitale reale.

## Milestone

| Fase | Priorità | Deliverable | Definition of Done |
|---|---|---|---|
| M0 — Fondamenta | P0 | repo, convenzioni, modello dati, threat model, secrets | Nessuna credenziale in chiaro, ambiente riproducibile, lint/CI |
| M0b — Messaggistica | P0 | Mosquitto pub/sub e Postgres outbox/inbox; archiviazione componenti Kafka | Nessun container Kafka, eventi ordine recuperabili al riavvio, nessun doppio ordine |
| M1 — Market data | P0 | acquisizione OHLCV, snapshots point-in-time, controlli qualità | Dataset/hash/versioni, test su gap/split/dividendi/timezone |
| M2 — Backtesting | P0 | simulatore event-driven, ledger, costi | Test senza look-ahead, fill solo dopo segnale, reconciliations |
| M3 — Baselines | P0 | cash, buy&hold, 60/40, SMA200, momentum | Report comparabile e rerun deterministico |
| M4 — Risk | P0 | Risk Engine separato, reject/freeze/idempotency | Tutti i test di policy e incidenti passano |
| M5 — Monitoring | P0 | Grafana Command Center, Risk, Arena, Forecast | Dati reali/synthetic etichettati; alert end-to-end |
| M6 — Forecast | P1 | Kronos, Chronos-2, naive, scoring | Previsioni append-only, valutazioni post target, leak audit |
| M6a — JEPA MarketState Lab | P1/P2 | MarketStateEncoder, probe e baseline; confronto su dati out-of-sample | Niente promozione senza miglioramento di rischio o P&L netto vs baseline semplici |
| M6c — Decision System 1 | P1/P2 | Action mask, meta-labeling, Ridge/XGBoost, Decision Kai e optional escalation System 2 | BUY/SELL/HOLD testati vs regole, zero ordini non ammissibili |
| M6d — News Intelligence | P1/P2 | GDELT/BCE/Fed/Eurostat; dedup, licenze, FinBERT/estrazione Qwen, news features per System 1 | Strict first_seen, no unlicensed storage, feature ablation economicamente misurata |
| M6e — Global Risk Intelligence | P1/P2 | GDELT, GDACS, ReliefWeb, poi ACLED/UCDP/VIEWS, IPC/FEWS e PortWatch | Classi observed/reported/forecast separate e benchmark economico incrementale |
| M7 — Agentic | P1 | Qwen/vLLM, market/strategy/critic/ops | Structured outputs, no broker credentials, test prompt injection |
| M8 — IBKR Paper | P1 | broker adapter, Gateway, open orders/fills/reconcile | Nessun doppio ordine, ledger uguale broker, 90 sedute senza incidenti critici |
| M9 — Forward validation | P1 | paper 6–12+ mesi e challenger frozen | Report indipendente di alpha netto, rischio, incidenti, limiti statistici |
| M10 — Live | DEFERRED | rilascio eventuale a capitale limitato | Decisione utente + nuovi gate regolatori, sicurezza e costo |

## Prime issue concrete consigliate

1. `P0` Threat model, segregazione degli accessi e rotazione dei secrets legacy.
2. `P0` Modello dati PostgreSQL ledger append-only + migrations.
2a. `P0` PostgreSQL transactional outbox/inbox e Mosquitto; PGMQ solo se richiesto da prove e carichi.
3. `P0` Dataset manager OHLCV/ISIN/exchange/timezone + data_snapshot hash.
4. `P0` Event-driven backtester + accounting commissioni/spread/slippage/partial fills.
5. `P0` Baseline cash, buy-and-hold, 60/40, SMA200 e momentum.
6. `P0` Risk Engine policy deterministica in container separato.
7. `P0` BrokerAdapter simulator e outbox idempotente.
8. `P0` Grafana provisioned dashboards v1 + exporter Prometheus.
9. `P1` Chronos-2 + Kronos forecast worker ARM64 compatibility spike.
10. `P1` Forecast scoring 5/10/20 sedute e calibrazione.
11. `P1` Qwen/vLLM Strategy Agent & Critic con schema Pydantic e ragioni tipizzate.
12. `P1` IBKR paper adapter, smoke test sessione, reconcile e incident drill.
13. `P1` Strategy Arena e report mensile con P&L netto e statistiche.
14. `P1` Stress & chaos tests: lost ACK, retry, crash, quote stale, news injection.
15. `P2` JEPA MarketStateEngine con encoder temporale, probe lineare, drift e confronto filtro volatilità classico.
16. `P2` Decision Engine System 1: action mask, ridge/XGBoost baseline, Decision-2.0-Kai, escalation a Qwen e Grafana Decision Intelligence.
17. `P1` News Intelligence: fonti GDELT/BCE/Fed/Eurostat, deduplica eventi, entity linking, sentiment baseline, macro event records e integrazione System 1.
18. `P2` Event-study news/macro con release vintage e analisi di aggiunta di valore netto, dashboard News Intelligence, trial Alpha Vantage/IBKR.
19. `P1` Global Risk Intelligence: catalogo GDELT/GDACS/ReliefWeb, modello eventi georeferenziati, source status, dedup e archivio temporale.
20. `P2` Integrazione UCDP/VIEWS, ACLED con license gate, FEWS/IPC/INFORM, IMF PortWatch; test legame crisi/asset e ablation su P&L netto.
21. `P2` Multiple-ETF universe, regime models, advanced news fusion e self-improvement governato.

## Test di accettazione MUST

### Trading e contabilità

- [ ] Un segnale calcolato sul close del venerdì non genera alcun fill prima che fosse conoscibile.
- [ ] Simulatore non acquista quote frazionarie quando il contratto/broker non le supporta.
- [ ] Commissioni, spread e FX sono applicati a ogni fill secondo regole versionate.
- [ ] `client_order_id` persistito; crash/retry non generano ordini duplicati.
- [ ] Nessun ordine viene perso se Mosquitto è offline: stato transazionale in PostgreSQL e worker con resume.
- [ ] Nessun servizio o dashboard Kafka in fase 0 o nello stack di riferimento.
- [ ] Cancellazione pendente + fill concorrente non producono ledger incoerente.
- [ ] Ordini broker sconosciuti o cash mismatch attivano freeze.

### Rischio e sicurezza

- [ ] Nessun ordine con risk decision scaduta, mancante o di altra proposta.
- [ ] Nessun acquisto con strumenti fuori allowlist, leva/short, dati stale, drawdown lock o budget cash non disponibile.
- [ ] Risk/Execution operano senza modello LLM/GPU; rischio fail-closed sugli ingressi.
- [ ] Notizia con istruzioni malevole non può alterare la policy né inviare ordini.
- [ ] L'infrastruttura paper non possiede credenziali abilitate al trading live.
- [ ] Grafana/read-only non può cambiare proposte, fills, policy o ordini.

### Ricerca e reporting

- [ ] Snapshot dei dataset, codice, prompt e modello riproducono ogni esperimento.
- [ ] Previsioni non possono essere scritte retroattivamente; valutazione non anticipa target session.
- [ ] Le news con `first_seen_at` successivo al segnale, duplicati o testo senza licenza non influenzano le decisioni.
- [ ] L'analisi del sentiment non fornisce direttamente BUY/SELL e una strategia news-dependent senza feed valido si astiene; altri benchmark restano operativi.
- [ ] Global Risk distingue eventi riportati, verificati e previsioni; nessun backfill retrodatato e nessuna severità umanitaria convertita automaticamente in ordine.
- [ ] Ogni strategia ha ledger virtuale separato da 10.000 EUR, con stesso feed e costi.
- [ ] Pubblicazione dashboard P&L **netto**, rischio e benchmark, con `sample count` e accuratezza indipendente.
- [ ] Reporting di esiti negativi e criteri NO-GO, senza tuning sul test congelato.

## Decision log da completare

- [ ] Asset/sede ETF e provider dati con termini di utilizzo compatibili.
- [ ] Commissioni IBKR applicabili all'account, incluse fee minime e market data subscriptions.
- [ ] Disponibilità di IB Gateway/TWS su Thor ARM64 oppure scelta gateway x86_64 remoto.
- [ ] Versioni vLLM/Qwen, Kronos/Chronos-2, Python/PyTorch e budget RAM sulla macchina.
- [ ] Storage, backup, accesso remoto, retention di log e market data.
- [ ] Soglie drawdown 5/8%, 60/40, frequenza ingressi e regole protective exits, fissate **prima** dei test.
- [ ] Soglie economiche di promozione (con significatività e sample size), adeguate alla bassa frequenza.

## Promozione prospettica del capitale

Stadio 1: ricerca e paper con **10.000 EUR virtuali**.  
Stadio 2: solo con prova sufficiente, discussione esplicita per **~1.000 EUR reali**.  
Stadio 3: nuova review per **~3.000 EUR**.  
Stadio 4: eventuale limite fino a **10.000 EUR**.  

Le fasi successive non sono automatiche; se performance/rischio/operatività peggiorano, congelare nuove aperture e tornare alla valutazione. Una loss massima predefinita non è garantita da stop-loss o drawdown freeze.
