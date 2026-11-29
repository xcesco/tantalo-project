# 08 — Modello dati, API, sicurezza e deploy

## Persistenza: schema logico minimo

- `instruments(id, isin, symbol, exchange, currency, broker_contract_id, tick_size, lot_size, allowlisted)`
- `market_bars(instrument_id, timeframe, event_ts, available_at, open, high, low, close, volume, source, quality_flags)`
- `data_snapshots(id, captured_at, cutoff_at, dataset_hash, transform_version, source_refs)`
- `strategy_runs(id, strategy_id, version, config_hash, code_commit, mode, started_at)`
- `forecast_records(id, instrument_id, model_id, model_version, as_of, generated_at, available_at, target_session, p10, p50, p90, snapshot_id)`
- `forecast_evaluations(forecast_id, observed_return, error_metrics, evaluated_at)`
- `trade_proposals(id, strategy_run_id, instrument_id, action, target_exposure, snapshot_id, reason_codes, created_at, status)`
- `risk_decisions(proposal_id, policy_version, decision, approved_quantity, risk_snapshot, reason_codes, checked_at)`
- `order_intents(id, proposal_id, client_order_id, broker_env, side, quantity, limit_price, expiry_ts, created_at)`
- `order_events(id, intent_id, broker_order_id, status, event_at, source, payload_hash)`
- `fills(id, broker_fill_id, order_intent_id, quantity, price, fee, timestamp)`
- `cash_ledger(id, account_id, event_id, amount_eur, currency, booking_ts)`
- `position_snapshots(account_id, instrument_id, quantity, market_value, as_of, source)`
- `equity_snapshots(account_id, nav, cash, invested, realized_pnl, unrealized_pnl, as_of)`
- `incidents(id, severity, code, correlation_id, state, created_at, resolved_at, action_taken)`
- `news_sources(id, provider, feed_url, license_policy_id, terms_checked_at, quota_per_day, active)`
- `news_articles(id, source_id, canonical_url, content_hash, title_hash, language, published_at, first_seen_at, ingested_at, available_at, revision_of, event_cluster_id, storage_policy)`
- `news_event_clusters(id, first_seen_at, topic, related_entities, duplicate_count, provenance_refs)`
- `news_assessments(id, cluster_id, model_id, model_version, sentiment, novelty, relevance, direction, uncertainty, source_refs, generated_at)`
- `news_feature_snapshots(id, instrument_id, as_of_utc, data_cutoff, news_source_set, feature_hash, created_at)`
- `outbox_events(id, kind, payload_ref, correlation_id, status, created_at, lease_until, attempt_count, next_attempt_at)`
- `inbox_events(id, source_event_id, producer, payload_hash, processed_at, status)`

Per la messaggistica usare [MQTT e PostgreSQL](./11-messaging-e-code-postgresql-mqtt.md): MQTT solo per notifiche/telemetria, PostgreSQL per outbox/inbox e ordini durevoli; `LISTEN/NOTIFY` come wake-up e PGMQ opzionale, mai Kafka.

Il **ledger** è append-only e transazionale, con chiavi univoche per fill ID, client order ID e proposta. Derivare saldo e posizioni da eventi, confrontare con broker. Per output forecast mantenere versione dello schema e timestamp separati (`event_at`, `available_at`, `ingested_at`). Nessuna cancellazione silenziosa della storia.

## Esempio: proposta tipizzata

```json
{
  "proposal_id": "p-2026-00128",
  "strategy_id": "sma200_hysteresis_v1",
  "instrument_id": "IE00BK5BQT80:XETRA:EUR",
  "action": "BUY",
  "target_exposure": 0.6,
  "signal_as_of": "2026-10-30T17:35:00+01:00",
  "data_snapshot_id": "snapshot-00128",
  "reason_codes": ["CLOSE_ABOVE_SMA200", "ENTRY_HYSTERESIS"],
  "model_version": null
}
```

È solo un esempio di formato, non un segnale reale. `instrument_id` interno non sostituisce il contract ID del broker. L'LLM può valorizzare solo campi ammessi dallo schema: non genera chiamate broker, sql arbitrario o nuove policy.

## Endpoint API interni proposti

| Endpoint | Accesso | Funzione |
|---|---|---|
| `GET /health` | Monitoring | Stato servizi |
| `GET /portfolio/{account}` | Read-only dashboard | Posizioni e NAV |
| `GET /strategies/{id}/metrics` | Read-only | Report benchmark |
| `GET /forecasts` | Read-only | Previsioni versionate |
| `POST /proposals` | Strategy identity | Registra proposta schema-validata |
| `POST /risk/evaluate/{proposal_id}` | Execution identity | Verifica policy/ledger; restituisce decisione |
| `POST /execution/submit/{decision_id}` | Execution identity | Invia solo con risk decision valida e quote fresche |
| `POST /ops/pause` | Operatore autorizzato | Blocca nuove aperture |
| `POST /ops/resume` | Operatore privilegiato | Solo dopo reconcile e revisione |

Nessun servizio esposto direttamente a Internet: accesso via VPN/Tailscale, tunnel SSH o reverse proxy autenticato. Separare le credenziali `paper` e `live`; il deployment `live` deve richiedere config/permessi e revisione distinti.

## Dati e licenze delle notizie

La fonte delle feature è [News Intelligence](./13-news-intelligence-e-sentiment.md): conservare per default **metadati + hash + source refs + feature derivate**, non articoli integrali senza licenza. Distingue `published_at`, `first_seen_at`, `ingested_at` e `available_at`. Identità e timestamp delle notizie sono registrati append-only; in backtest non è possibile utilizzare versioni o notizie entrate in archivio dopo il segnale. Gestire la prompt injection dalle fonti come dato non attendibile, con schema tipizzato e nessun tool broker per news/LLM.

## Sicurezza: rischio rilevato nel repository AS-IS

Nel file legacy `tantalo-server/docker-compose.yml` risultano **credenziali e token scritti in chiaro** per servizi locali. Non vengono riprodotti in questa documentazione. Prima di aprire servizi su reti non fidate: **ruotare** le credenziali, rimuoverle dal codice e dal relativo storico dove necessario, introdurre `.env`/secret store e restrizioni di rete. Anche se non sono credenziali broker, costituiscono un rischio di compromissione dell'infrastruttura.

Altri requisiti:

- Secret non stampati nei log né inseriti nei prompt LLM, notebook o screenshot Grafana.
- Portfolio/risk endpoints protetti da permessi e mTLS/rete privata o token service-to-service.
- Prompt injection: web/news sempre dati non attendibili, schema validation e allowlist dei tool.
- Version lock dei container, SBOM/scanning dipendenze, backup PostgreSQL, restore testato, policy di retention.
- Audit dei tentativi di modifica dei limiti e di abilitazione live; doppia conferma per ogni futura promozione reale.

## Deploy AGX Thor

- Runtime: Docker Compose con servizi separati; container GPU per LLM/forecast, container CPU per Risk/Execution/DB/monitoring.
- Storage SSD locale con backup esterno, log rotation, controllo dischi e UPS consigliato; rete affidabile e NTP.
- Limiti e budget GPU/RAM monitorati; preferenza per inference schedulata anziché modelli sempre residenti se non necessari.
- Broker Gateway: verificarne l'esecuzione supportata su ARM64; in alternativa usare gateway x86_64 su segmento privato controllato.
- Backup + test restore di ledger e outbox **prima** dell'uso broker paper e di qualsiasi futura modalità live.
