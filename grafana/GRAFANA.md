# Grafana

Serve a visualizzare i dati in modo grafico. Utile per visualizzare le candlestick recuperate dai vari exchange.

```
https://grafana.com/grafana/
https://logz.io/blog/grafana-vs-kibana/
https://grafana.com/docs/grafana/latest/setup-grafana/installation/docker/
https://logz.io/blog/prometheus-vs-graphite/
https://hub.docker.com/r/grafana/grafana-oss
```

Per scaricare grafana
```shell
docker pull grafana/grafana-oss:9.2.3
```

Per eseguire grafana

```shell
docker run -d
-v "${PWD}/grafana/data:/data"
-e "GF_INSTALL_PLUGINS=grafana-clock-panel,grafana-simple-json-datasource,marcusolsson-csv-datasource"
--name=grafana -p 3000:3000 grafana/grafana-oss:9.2.3
--volume "<your volume mapping here>" grafana/grafana-enterprise:8.2.0

```

npm install --global http-server
http-server grafana/data/

## Monitoraggio di Tantalo (2026)

Grafana visualizza equity, drawdown, risk decisions, strategie, forecast, salute di AGX Thor e stato dei servizi. Il trasporto applicativo fa uso di **Mosquitto/MQTT** per eventi e telemetria; **PostgreSQL** è la sorgente autoritativa per ordini, fill, ledger e audit.

- [Specifica monitoraggio Grafana](../spec/07-monitoraggio-grafana.md)
- [Specifica messaggistica](../spec/11-messaging-e-code-postgresql-mqtt.md)
- [Dashboard e riferimenti](../docs/progetti-correlati/dashboard-grafana.md)

**Non** usare la presenza di un evento MQTT come conferma dell'esecuzione di un ordine. Grafana deve accedere in sola lettura ai dati finanziari; alert di sicurezza e freeze operativi sono implementati dal Risk Engine indipendente.
