# Fase 0 — Stack legacy semplificato

La fase 0 era originariamente un laboratorio con più broker di messaggistica. **Le componenti Kafka, ZooKeeper, Kafka UI e i relativi exporter e dashboard sono state rimosse**. Il file Compose di questa cartella mantiene un ambiente *legacy* minimale per **InfluxDB + Grafana**; l'architettura operativa proposta usa invece **Mosquitto/MQTT** (già presente in `../tantalo-server/`) e **PostgreSQL** per lo stato durevole e le code applicative.

Vedi: [scelta di messaggistica](../spec/11-messaging-e-code-postgresql-mqtt.md).

## Avvio del laboratorio legacy

Impostare localmente le variabili `INFLUX_USER`, `INFLUX_PASSWORD`, `INFLUX_TOKEN` e `GRAFANA_ADMIN_PASSWORD` (non committare segreti; preferire file protetti/secret store):

```sh
docker compose -f phase0/docker-compose.yml config
docker compose -f phase0/docker-compose.yml up -d
```

I servizi sono raggiungibili **solo da localhost** tramite `http://127.0.0.1:18086` (InfluxDB) e `http://127.0.0.1:13000` (Grafana). Le nuove dashboard sulla ricerca e l'agentic trading sono descritte in `../spec/07-monitoraggio-grafana.md`.

**Sicurezza:** tutti i segreti contenuti negli antichi file versionati, anche se oggi rimossi, vanno considerati compromessi e ruotati. Non esporre il laboratorio a internet né usare credenziali finanziarie reali.
