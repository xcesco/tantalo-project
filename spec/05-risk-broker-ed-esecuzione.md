# 05 — Risk Engine, broker ed esecuzione

## Invarianti (MUST)

- Nessun componente LLM può chiamare direttamente la funzione di invio ordini.
- Nessun ordine senza identificazione strumento, saldo, posizioni, prezzo e policy **freschi**.
- Nessuna leva, short, derivati, esposizione al di fuori della allowlist o cambio di broker/ambiente via testo libero.
- Ledger e broker devono essere riconciliati prima di ogni nuovo ingresso.
- La procedura di **emergency stop** è implementata fuori da Grafana e dagli agenti.
- `LIVE_ENABLED=false` non deve essere l'unica barriera: permessi broker distinti, credenziali paper separate, servizio live non distribuito prima del gate.

## Configurazione candidata da validare (non previsioni di rischio garantito)

| Policy | Valore iniziale proposto | Interpretazione |
|---|---|---|
| `max_gross_exposure` | 0.60 NAV | Importo investito max; al capitale iniziale 10k -> 6k EUR |
| `min_cash` | 0.40 NAV | Salvo variazioni di mark-to-market, riserve e commissioni |
| `max_open_positions` | 1 | ETF azionario + cash |
| `drawdown_warn` | 0.05 | Avviso, revisione e attenzione agli ordini |
| `drawdown_freeze` | 0.08 | **Blocca nuovi ingressi**, non garantisce uscita a −8% |
| `entry_frequency` | fino a 1 nuovo ingresso/mese | Uscite protettive escluse dal cap |
| `order_type` | LIMIT | Prezzo massimo/minimo e scadenza; rischio di non esecuzione |
| `stale_data_action` | REJECT_OPEN | Nessun nuovo acquisto con dati stale |
| `live_mode` | DISABLED | Paper o backtest fino a nuova autorizzazione |

Le percentuali sono ipotesi configurabili da congelare *prima* della valutazione. Non sostituiscono analisi della liquidità né una misura di rischio di mercato: perdite anche superiori all'8% sono possibili per gap, condizioni di mercato ed errori.

## Pipeline degli ordini

```mermaid
sequenceDiagram
  participant Strategy
  participant Risk
  participant Execution
  participant Broker
  participant Ledger
  Strategy->>Risk: TradeProposal + snapshot ID
  Risk->>Ledger: Check cash/positions/orders/locks
  Ledger-->>Risk: State + reconciliation watermark
  Risk-->>Execution: ALLOW / REDUCE / REJECT (signed decision)
  opt ALLOW or REDUCE
    Execution->>Broker: Submit LIMIT with clientOrderId
    Broker-->>Execution: ACK / PARTIAL / FILL / REJECT
    Execution->>Ledger: Persist event + update cash/position
    Execution->>Broker: Reconcile positions/orders/executions
  end
```

In particolare: replay e retry **non** devono mai duplicare ordini; il `client_order_id` è deterministico per intent/version, persistito nella outbox transaction prima del send. Al restart, interrogare prima broker (ordini, eseguiti e posizioni), **poi** consentire nuovi intent. Gestire stati `PENDING_SUBMIT`, `SUBMITTED`, `PARTIAL_FILLED`, `FILLED`, `CANCEL_PENDING`, `CANCELLED`, `REJECTED`, `UNKNOWN` e timeout.

## Rischio di concorrenza e partial fill

- Prenotare cash e budget d'esposizione per ordini in attesa; conteggiare già ordini attivi nella risk calculation.
- All'evento di cancel **non** assumere che sia cancellato fino alla conferma del broker; possibile fill mentre cancelliamo.
- Ricalcolare ordine residuo e commissioni per partial fills; evitare posizioni involontarie.
- Se il broker riporta una posizione sconosciuta o un mismatch, **freeze**.
- In caso di market data outage, l'uscita deve seguire un runbook separato: non sostituire automaticamente con market order senza policy e validazione.

## Interfacce Broker

```python
class BrokerAdapter(Protocol):
    async def get_account(self): ...
    async def get_positions(self): ...
    async def get_open_orders(self): ...
    async def get_quote(self, instrument_id): ...
    async def submit_limit_order(self, order_intent): ...
    async def cancel_order(self, broker_order_id): ...
    async def get_executions(self, since): ...
```

Implementazioni separate: `BacktestBroker`, `PaperBroker`, `LiveBroker` (solo scaffold non deployabile nel v0.1). Possibile backend IBKR TWS API tramite Gateway: https://www.interactivebrokers.com/docs . Verificare autenticazione periodica, costi mercato, subscription alle quote e compatibilità runtime ARM64. Se necessario, Gateway isolato su host x86, senza spostare i privilegi degli agenti.

## Kill switch e incident response

- Stato `TRADING_PAUSED` / `RISK_LOCKED` persistente con motivo e autore.
- Stop nuove aperture immediato per: DB unavailable, broker mismatch, feed stale, policy invalid, auth issue, risk limit, unknown order state.
- Cancellazione ordini pendenti *best effort* con conferma; la cancellazione non liquida né garantisce protezione di posizioni già aperte.
- Un **unfreeze** richiede riconciliazione, log d'incidente e autorizzazione manuale.
- Secret del broker mai in log, modello LLM, prompts o dashboard.
