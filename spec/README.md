# Tantalo — Specifica dell'MVP agentico per il trading

**Versione:** `0.1-draft` — **Data:** 29 novembre 2026  
**Stato:** proposta architetturale, **non implementazione** e **non raccomandazione di investimento**.  
**Repository di destinazione:** https://github.com/xcesco/tantalo-project

## Visione

Sistema di ricerca e trading agentico autonomo **con un Risk Engine deterministico indipendente**, eseguito prevalentemente su NVIDIA Jetson AGX Thor. Prima fase interamente **paper**, con portafoglio virtuale da **10.000 EUR**; possibilità futura, non obbligo, di assegnare fino a **10.000 EUR di denaro reale**, **solo** dopo prove robuste. Nessun sistema garantisce profitti costanti o l'assenza di perdite.

## Stato delle decisioni

| Tema | Decisione / ipotesi | Stato |
|---|---|---|
| Hardware | AGX Thor come host di ricerca, forecasting e agenti | Scelta di indirizzo |
| Capitale | 10.000 EUR virtuali per ogni strategia di confronto | Scelta di indirizzo |
| Capitale reale iniziale | 0 EUR; rilascio eventuale e graduale | Vincolo |
| Mercati MVP | ETF UCITS liquidi in EUR, uno alla volta + liquidità | Ipotesi da validare |
| Primo strumento | VWCE (IE00BK5BQT80) come candidato, non prescrizione | Da verificare sul broker |
| Broker | IBKR paper, API/TWS o Gateway | Da verificare su ARM64 e conto |
| Strategie | Buy & Hold, portafoglio statico, SMA200, momentum, forecast, agente completo | Esperimenti |
| TSFM | Kronos e Chronos-2, poi TimesFM/Moirai come baseline | Esperimenti |
| JEPA | MarketStateEncoder latente per volatilità, correlazioni e regimi; non sostituisce forecasting o Risk Engine | Ricerca P1/P2 |
| System 1 | Decision Engine BUY/SELL/HOLD dai segnali; regole/XGBoost vs Decision-2.0-Kai; escalation System 2 | Ricerca P1/P2 |
| News Intelligence | BCE/Fed/GDELT/Eurostat; dedup, rilevanza, sentiment, macro-eventi e news features | Ricerca P1/P2 |
| Global Risk Intelligence | Conflitti, previsioni VIEWS, carestie, disastri, migrazioni e shock shipping tramite fonti strutturate | Ricerca P1/P2 |
| Messaging | Mosquitto/MQTT per eventi non critici; PostgreSQL outbox/inbox per eventi finanziari; PGMQ opzionale. Kafka escluso | Decisione approvata |
| Risk | Servizio CPU separato, fail-closed sugli ingressi | Vincolo di architettura |
| UI | Grafana, 7 dashboard + allarmi | Scelta di indirizzo |
| Deployment live | Disabilitato finché non soddisfa tutti i gate | Vincolo |

## Documenti

1. [Obiettivi, mercato e vincoli](./01-obiettivi-e-scope.md)
2. [Architettura e responsabilità](./02-architettura.md)
3. [Strategie quantitative e universo](./03-mercati-e-strategie.md)
4. [Forecasting e agenti](./04-forecasting-e-agenti.md)
5. [Risk Engine, broker ed esecuzione](./05-risk-broker-ed-esecuzione.md)
6. [Backtest, simulazione e validazione](./06-simulazione-e-valutazione.md)
7. [Grafana e osservabilità](./07-monitoraggio-grafana.md)
8. [Modello dati, API e sicurezza](./08-data-api-e-sicurezza.md)
9. [Roadmap, test e Definition of Done](./09-roadmap-e-acceptance.md)
10. [JEPA e stati latenti di mercato](./10-jepa-latent-market-states.md)
11. [Messaggistica MQTT, PostgreSQL e code opzionali](./11-messaging-e-code-postgresql-mqtt.md)
12. [System 1 Decision Engine — segnali a BUY/SELL/HOLD](./12-system1-decision-engine.md)
13. [News Intelligence Engine e analisi del sentiment](./13-news-intelligence-e-sentiment.md)
14. [Global Risk Intelligence — geopolitica, carestie e disastri](./14-global-risk-intelligence.md)

## Etichette

- **MUST**: requisito richiesto per la sicurezza o correttezza dell'MVP.
- **SHOULD**: scelta desiderata, soggetta a proof of concept.
- **EXPERIMENT**: ipotesi da testare, non autorizza il trading autonomo reale.
- **DEFERRED**: esplicitamente fuori dalla prima release.

## Relazione con il codice esistente

Il repository ha `crawler/`, `ccxt/`, `influxdb/`, `grafana/`, `tantalo-server/` e notebook storici. Le vecchie configurazioni Kafka sono state rimosse; lo stack storico e stato semplificato, mentre Mosquitto è già disponibile in `tantalo-server/`. Non considerare questi componenti pronti per un broker azionario reale: la nuova specifica distingue **AS-IS** (legacy) e **TO-BE** (proposta 2026). Non sono stati verificati test, sicurezza o compatibilità runtime del codice attuale. Tutto ciò che non è realizzato va tracciato come attività nuova.

Vedi anche la rassegna in [`../docs/progetti-correlati/`](../docs/progetti-correlati/).
