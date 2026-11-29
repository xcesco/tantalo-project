# 11 — Messaggistica e code: MQTT + PostgreSQL (senza Kafka)

**Decisione architetturale, 29 novembre 2026 — APPROVATA:** Kafka, ZooKeeper, Kafka UI e relativo monitoring sono esclusi dall'architettura Tantalo. Il livello eventi usa **Mosquitto (MQTT)**; tutte le operazioni finanziarie durevoli usano **PostgreSQL**, con eventuale **PGMQ** o coda SQL quando servano consumatori asincroni affidabili.

## Matrice dei casi d'uso

| Caso | Meccanismo consigliato | Motivo |
|---|---|---|
| Tick/quotazioni/telemetria non autoritativa | Mosquitto, MQTT pub/sub | Disaccoppiamento, fan-out, bassa complessità |
| Segnali analitici/forecast pronti | MQTT come notifica + stato persistito in PostgreSQL | Notifica veloce, replay da fonte durevole |
| Proposte di ordini e decisioni Risk Engine | Transazioni SQL PostgreSQL | Atomicità, audit, vincoli e controlli |
| Invio ordini broker, fill, cancellazioni, riconciliazioni | PostgreSQL **transactional outbox/inbox** e worker | Dedupe, recovery e idempotenza end-to-end |
| Lavori batch (forecast, backtest, report) | Tabella PostgreSQL + `FOR UPDATE SKIP LOCKED`, eventualmente `LISTEN/NOTIFY` | Retry, leasing e concorrenza semplici |
| Aumento del numero di worker o necessità di queue semantics | **PGMQ** come estensione opzionale | Visibility timeout, ack/delete/archive, delayed retry |
| Grafana realtime | Query PostgreSQL e time-series InfluxDB/Prometheus; MQTT solo trasporto | Grafana non è fonte di verità |

## Scelta per l'MVP

1. **Mosquitto** (già esistente in `tantalo-server/docker-compose.yml`) come bus di eventi applicativi **non critici**. Topic suggeriti: `tantalo/market/{instrument}/bar`, `tantalo/forecast/{model}/ready`, `tantalo/ops/health`. Messaggi con `event_id`, `occurred_at`, `schema_version`, `correlation_id`, `payload_ref`; non mettervi credenziali o dati non necessari.
2. **PostgreSQL** come source of truth di NAV, cassa, ordini, proposte, risk decisions, fills, posizioni, log e snapshot; usiamo `inbox_events`, `outbox_events` e unique constraints.
3. **Worker Postgres** con query `SELECT ... FOR UPDATE SKIP LOCKED` e stato `PENDING/LEASED/ACKED/FAILED`, `attempt_count`, `next_attempt_at`, `lease_until`, backoff e dead-letter table. **NOTIFY** per svegliare il worker; polling a intervalli come fallback perché la notifica non è una coda durevole.
4. **PGMQ solo se serve**: effettuare uno spike e un benchmark (supporto PostgreSQL image/aarch64, backup e ripristino, operatività, permessi, performance). Evitare l'estensione nell'MVP finché una tabella con outbox/inbox soddisfa i requisiti.
5. Nessun sistema di messaggi può approvare ordini: **Risk Engine** e Execution Service leggono dati e policy transazionali da PostgreSQL; callback MQTT non sono un percorso di invio ordini.

## Perché NOTIFY non basta per gli ordini

`LISTEN/NOTIFY` notifica le sessioni che sono in ascolto e **non** costituisce una coda applicativa persistente per consumer disconnessi. Conservare il lavoro in tabelle; notificare solo l'ID/il tipo della risorsa e rileggerla in modo transazionale. Per un ordine non usare mai la sola pubblicazione MQTT o la notifica come conferma di accettazione/esecuzione.

## Semantica di consegna e gestione errori

- MQTT **QoS 1** può effettuare retry e creare duplicati, **QoS 2** risolve il duplicato nel protocollo MQTT ma non garantisce esattamente una esecuzione economica nel broker finanziario. Applicare deduplica ai consumer.
- Per gli ordini il requisito reale è **effetto idempotente**: chiave business `client_order_id`, ledger/outbox unici, retry con riconciliazione broker prima di reinviare, lock e registrazione di errori `UNKNOWN`.
- Pubblicare eventuale evento MQTT **dopo il commit SQL**, preferibilmente con publisher outbox. Se MQTT è giù, i dati finanziari rimangono in Postgres e gli eventi possono essere ripubblicati quando il servizio riparte.
- Persistenza Mosquitto, sessioni, QoS, limiti client, autenticazione, ACL di topic e connessioni TLS da configurare e testare **prima** di accettare messaggi da altre macchine.
- Tutti i messaggi incorporano timestamp UTC e versioni schema; il consumer gestisce out-of-order, duplicate e delayed delivery.

## Estensioni e riferimenti

- **PGMQ**: https://github.com/pgmq/pgmq — queue su PostgreSQL con visibility timeout e archive/delete. Un timeout di visibilità evita il contemporaneo consumo ordinario, ma i worker devono sempre tollerare retry e duplicati.
- **PostgreSQL LISTEN/NOTIFY**: https://www.postgresql.org/docs/current/sql-notify.html
- **PostgreSQL SKIP LOCKED**: https://www.postgresql.org/docs/current/sql-select.html
- **Eclipse Mosquitto persistence/QoS**: https://mosquitto.org/man/mosquitto-conf-5.html

## Test di accettazione

- [ ] Worker offline mentre si crea evento: il record PostgreSQL persiste e viene gestito al restart.
- [ ] Doppio delivery MQTT e `NOTIFY` non causano doppio ordine, doppio fill o doppia scrittura del ledger.
- [ ] Crash dopo commit outbox e prima dell'evento produce un solo effetto economico, evento ripubblicabile.
- [ ] Timeout del broker dopo submit: lo stato UNKNOWN forza riconciliazione e blocca retry automatico non sicuro.
- [ ] PGMQ non è una dipendenza necessaria se non ne viene superato il relativo design gate.
- [ ] Nessuna credenziale hard-coded, broker MQTT non esposto senza autenticazione/ACL.
- [ ] Nessun container o dashboard Kafka residuo nello stack attivo.

## Migrazione legacy

`phase0/` e `kafka/` erano vecchie prove; rimuovere broker, ZooKeeper, UI, exporter e grafici dedicati. Conservare gli esperimenti storici non collegati a Kafka. **Il diagramma storicizzato `docs/schema.drawio` è legacy** e non costituisce documentazione autoritativa della nuova architettura: utilizzare questa specifica e `02-architettura.md`.
