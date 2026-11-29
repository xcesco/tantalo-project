# Tantalo server — Mosquitto, InfluxDB, Grafana e PostgreSQL opzionale

Lo stack esistente contiene **Mosquitto/MQTT**, **InfluxDB**, **Telegraf** e **Grafana**. In data 29 novembre 2026 è stato aggiunto un servizio **PostgreSQL 17 opzionale** (profile `postgres`), destinato al ledger transazionale e alle code applicative. **Nessun servizio Kafka o ZooKeeper** è previsto.

## PostgreSQL (opzionale)

Il profilo PostgreSQL **non** viene eseguito da `docker compose up -d` senza profili. Prima di attivarlo, creare una password forte fuori dal repository:

```sh
# Esempio: eseguire dalla cartella tantalo-server dopo aver configurato
# le altre variabili richieste dalla propria installazione.
export TANTALO_DB_PASSWORD="<impostare-un-segreto-forte>"
docker compose --profile postgres up -d postgres
```

Per evitare esporre PostgreSQL alla rete, il servizio pubblica `127.0.0.1:15432` solo sulla loopback dell'host; i container nella stessa rete Docker possono usare `postgres:5432`. I dati sono persistiti nel volume nominato `tantalo_pgdata`.

Se `TANTALO_DB_PASSWORD` non è impostata, l'immagine PostgreSQL **deve rifiutare l'inizializzazione**. Non impostare `POSTGRES_HOST_AUTH_METHOD=trust`. La password non va inserita in Git o nei prompt dei modelli.

PGMQ **non è installato** con `postgres:17-alpine`. Serve un test separato dell'immagine, delle dipendenze su ARM64 e dei privilegi; la prima implementazione userà outbox/inbox SQL, `FOR UPDATE SKIP LOCKED` e `LISTEN/NOTIFY` come sveglia.

## Mosquitto

**Attenzione:** la configurazione storica `mosquitto/config/mosquitto.conf` è *per laboratorio*, con `allow_anonymous true` e persistenza disabilitata. Non esporre la porta MQTT a Internet o reti non fidate e non usarla per comandare ordini finanziari; prima delle prove distribuite abilitare autenticazione, ACL, TLS quando opportuno, persistenza/sessioni e test di disconnessione. Le credenziali storiche di InfluxDB/Grafana sono nel vecchio Compose e devono essere ruotate/spostate in un secret store prima dell'uso non-laboratoriale.

## Flusso di messaggi

- Mosquitto: topic eventi di quotazione/telemetria e segnalazioni di nuovi dataset, non source of truth degli ordini.
- PostgreSQL: proposte, policy di rischio, ordini, fill, ledger, outbox/inbox e audit.
- Risk Engine: non riceve ordini validi tramite MQTT; controlla transazionalmente il broker state e autorizza solo intent tipizzati.
- `LISTEN/NOTIFY`: semplice wake-up, **non** coda durevole.
- PGMQ: eventuale estensione post-MVP, soltanto dopo benchmark e revisione.

Vedi [`../spec/11-messaging-e-code-postgresql-mqtt.md`](../spec/11-messaging-e-code-postgresql-mqtt.md).
