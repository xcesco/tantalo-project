# Crawler
Tratto da [wikiepdia](https://it.wikipedia.org/wiki/Crawler):

Un crawler (detto anche web crawler, spider o robot), è un software che analizza i contenuti di una rete (o di un database) in un modo metodico e automatizzato, in genere per conto di un motore di ricerca. Nello specifico, un crawler è un tipo di bot (programma o script che automatizza delle operazioni), che solitamente acquisisce una copia testuale di tutti i documenti presenti in una o più pagine web creando un indice che ne permetta, successivamente, la ricerca e la visualizzazione.

## Alphavantage
![](../images/crawler01-alpha-vantage.png)   

[https://www.alphavantage.co/](https://www.alphavantage.co/ )

We are pleased to provide free stock API service for our global community of users for up to 5 API requests per minute and 500 requests per day. If you would like to target a larger API call volume, please visit premium membership.

Stock data APIs

## Binance
Client in Java per le API (con Retrofit ed OkHttp). Nato da una competizione indetta da Binance stessa.

```text
https://binance.zendesk.com/hc/en-us/articles/115002294131-Java-Winner-of-Binance-API-Competition

https://github.com/binance-exchange/binance-java-api
https://github.com/xcesco/binance-java-api
```

## Impostazione del progetto (2026)

Il crawler acquisisce dati di mercato dai provider e li invia alla pipeline di validazione. **Kafka non è più previsto**.

- **MQTT / Mosquitto**: pubblica eventi e notifiche realtime (topic, timestamp, schema version, correlation ID). Usare credenziali e ACL, e QoS adeguato alla telemetria.
- **PostgreSQL**: salva snapshot, metadati, proposte e ordini. Per i job affidabili utilizzare `outbox/inbox` con worker; `LISTEN/NOTIFY` può accelerare il risveglio ma non sostituisce una coda persistente.
- **PGMQ**: eventuale estensione PostgreSQL se servono retry avanzati, visibility timeout e più worker.
- **InfluxDB**: archiviazione time-series e metriche di mercato; **Grafana**: osservabilità.

Gli ordini non devono viaggiare come messaggi MQTT che, da soli, ne autorizzano l'esecuzione. Fare riferimento alle [specifiche dell'MVP](../spec/README.md) e alla [scelta di messaggistica](../spec/11-messaging-e-code-postgresql-mqtt.md).
