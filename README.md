# Tantalo Project — Automated Trading Research & Agentic System

Tantalo evolve dalla prima sperimentazione con crawler, serie storiche e dashboard verso una **piattaforma sperimentale di trading quantitativo e agentico** su AGX Thor, con **Risk Engine indipendente**, confronto di strategie e **10.000 EUR virtuali** nel paper trading. Nessun sistema garantisce profitti.

> **Decisione infrastrutturale 2026:** Kafka è stato **rimosso**. Per pub/sub e telemetria usiamo **Mosquitto/MQTT**; per ordini, ledger, outbox, decisioni di rischio ed eventi durevoli è previsto **PostgreSQL**. Valuteremo **PGMQ** solo se necessaria una coda persistente avanzata. [Specifica comunicazione](spec/11-messaging-e-code-postgresql-mqtt.md).

## Componenti presenti (AS-IS)

- `crawler/`, `ccxt/` e notebook: prime prove di acquisizione dati e trading.
- `influxdb/`, `grafana/`, `tantalo-server/`: storage time-series, visualizzazione e stack Mosquitto già sperimentato.
- `phase0/`: infrastruttura storica di acquisizione e visualizzazione, **senza broker Kafka**.
- `engine_gandalf_wintermute.py`, `functions_gandalf_wintermute.py`: codice storico da analizzare prima di decidere il riuso.
- `docs/schema.drawio`: diagramma storico, non specifica autorevole della versione attuale.

![Schema storico del progetto](docs/schema.drawio.svg)

## Architettura proposta (TO-BE)

```mermaid
flowchart TD
  FEED[Market data / Crawler] --> PG[(PostgreSQL: snapshot + outbox + ledger)]
  FEED --> MQ[MQTT Mosquitto: events / telemetry]
  PG --> QUANT[Quant & Forecast / JEPA]
  PG --> LLM[Agentic Analysis]
  QUANT --> PROP[Typed Trade Proposal]
  LLM --> PROP
  PROP --> RISK[Independent Risk Engine]
  RISK --> EXEC[Execution Service]
  EXEC --> BROKER[Broker API: paper first]
  BROKER --> PG
  PG --> GRAF[Grafana / Risk / Strategy Arena]
  MQ --> GRAF
```

**Attenzione:** nella versione MVP, gli eventi MQTT non costituiscono autorizzazioni ad acquistare o vendere. L'esecuzione di ordini richiede la policy deterministica del Risk Engine e l'outbox transazionale PostgreSQL.

## Documentazione

- [Specifiche dell'MVP](spec/README.md)
- [Messaggistica MQTT + PostgreSQL](spec/11-messaging-e-code-postgresql-mqtt.md)
- [Rassegna progetti e lavori scientifici](docs/progetti-correlati/README.md)
- [Studio originario](STUDIO.md)
- [Crawler](crawler/CRAWLER.md)
- [Grafana](grafana/GRAFANA.md)
- [Stack Mosquitto + PostgreSQL opzionale](tantalo-server/README.md)

## Sicurezza e maturità

La vecchia configurazione Docker contiene segreti statici e Mosquitto attualmente usa una configurazione permissiva: **non esporre questi servizi su reti non fidate e non collegare un conto reale** senza il lavoro P0 di sicurezza, autenticazione, rotazione credenziali e test end-to-end.
