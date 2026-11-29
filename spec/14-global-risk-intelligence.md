# 14 — Global Risk Intelligence Engine

**Revisione:** 29 novembre 2026  
**Stato:** EXPERIMENT / paper only. Il sistema analizza rischi geopolitici, climatici e umanitari; non negozia autonomamente e non trasforma l'impatto su persone in segnali economici in assenza di prove.  
**Fonti:** [catalogo geopolitica, guerre, carestie e disastri](../docs/progetti-correlati/fonti-crisi-globali-geopolitica.md).

## Visione

Aggiungere al [News Intelligence Engine](./13-news-intelligence-e-sentiment.md) un *ramo strutturato* di global risk: non solo polarità di notizie ma **eventi geocodificati**, **conflitti**, **food security**, **disastri**, **shipping disruptions**, **sanzioni** e **forecast del rischio esterno**. Il motore genera feature temporali (anche su 1/5/10/20 sedute) per [System 1 BUY/SELL/HOLD](./12-system1-decision-engine.md) e per il [MarketStateEngine JEPA](./10-jepa-latent-market-states.md). Tutte le proposte sono soggette al Risk Engine indipendente.

**Nessuna necessità di Kafka:** Mosquitto MQTT per notifica di arrivo dati; PostgreSQL con outbox/inbox e storage time series per eventi, snapshot e job idempotenti. Per il paper test l'aggiornamento orario o giornaliero è sufficiente; evitare ingest indiscriminata ad alta frequenza.

## Architettura

```mermaid
flowchart TD
  A[GDELT events + official macro] --> N[Ingest and canonicalize]
  B[GDACS + ReliefWeb + HDX] --> N
  C[ACLED + UCDP + VIEWS] --> N
  D[FEWS NET + IPC + INFORM + ACAPS] --> N
  E[IMF PortWatch + sanctions releases] --> N
  N --> F[(PostgreSQL append-only events + snapshots)]
  F --> G[Event normalizer, geo-clusters and dedup]
  G --> H[Global Risk Feature Engine]
  H --> I[Market State JEPA / Quant research]
  H --> J[News + GlobalRisk DecisionSnapshot]
  J --> S[System 1 BUY/SELL/HOLD + optional Qwen review]
  S --> R[Independent Risk Engine]
  R --> PAPER[Broker: PAPER first]
  H --> GRAF[Grafana: Global Risk Intelligence]
```

## Source classes, access and trust

| Class | Provider | Data meaning | Frequency / issue |
|---|---|---|---|
| `MEDIA_EVENT_CANDIDATE` | GDELT | CAMEO-coded *reported* world news and coverage | ~15 minutes; media bias, duplicates, geocoding uncertainty |
| `CURATED_CONFLICT_EVENT` | ACLED | Human-reviewed violent/protest events | Weekly, API OAuth; **commercial license required** for commercial entities |
| `RESEARCH_CONFLICT_EVENT` | UCDP GED/Candidate | Curated conflict records/fatalities | Final annual vs monthly candidate; revisions and late availability |
| `CONFLICT_FORECAST` | VIEWS | Model-predicted conflict outcomes, 1–36 months | Monthly; forecast release time must be preserved |
| `HUMANITARIAN_REPORT` | ReliefWeb | Assessments and situation reports | Publication-time, changing country and source coverage |
| `HUMANITARIAN_INDICATOR` | HDX HAPI, ACAPS | Displacement, food security, needs, crisis severity | Uneven geo+temporal coverage |
| `FOOD_INSECURITY_CLASSIFICATION` | FEWS NET, IPC/CH | Food risk classification and projections | Periodic, not event-stream; FEWS IPC-compatible != IPC consensus |
| `DISASTER_ALERT` | GDACS | Natural hazard early alerts, estimated impact | Near-real-time varies by hazard, later revisions |
| `STRUCTURAL_RISK` | INFORM Risk/Warning/Severity | Long/medium-term risk, current severity and forward warning | Index-specific releases, not breaking news |
| `MARITIME_ACTIVITY` | IMF PortWatch | Observed chokepoint/port activity, disruption proxy | AIS limitations, variable reporting lag |
| `OFFICIAL_POLICY_EVENT` | European Commission sanctions and acts | Official trade/economic measures | Event driven, releases and effective dates can differ |

**Non trattare lo stesso evento giornalistico e la sua ripubblicazione come due conferme indipendenti.** Qualità, ruolo e tipo dei provider rimangono nel dato.

## Dato tipizzato / PostgreSQL

### `GlobalEventRecord`

```json
{
  "event_id": "global-risk-001",
  "source_id": "gdacs",
  "source_event_id": "provider-id",
  "event_type": "FLOOD",
  "source_class": "DISASTER_ALERT",
  "status": "REPORTED",
  "country_iso3": "XXX",
  "geo": {"lat": 0.0, "lon": 0.0, "precision_km": 50},
  "event_at": "2026-11-27T10:00:00Z",
  "published_at": "2026-11-27T10:10:00Z",
  "first_seen_at": "2026-11-27T10:12:00Z",
  "available_at": "2026-11-27T10:12:00Z",
  "source_version": "v1",
  "confidence": null,
  "severity": {"value": null, "scale": null},
  "impact_hypothesis": [],
  "source_refs": ["gdacs:event-url"],
  "revision_of": null
}
```

È un **esempio sintetico**, non un evento reale. `severity` è *domain-specific*: IPC 5, GDACS red e fatalities UCDP non sono intercambiabili. `available_at` deve essere conservativamente mai precedente a `first_seen_at`; per le serie storiche scaricate oggi non si può fingere che fossero state ingerite ieri.

Tabelle proposte:
- `global_sources`: endpoint, condizioni d'uso/licenza, last-successful-ingestion, quota, lag.
- `global_events`: tipi, date e stato append-only, provenance, source revision, geolocalizzazione.
- `global_event_clusters`: raggruppamento multi-provider **time-bounded** con riferimenti e versioni.
- `global_forecasts`: VIEWS e INFORM warning, publication date, horizon, geography, model version, target.
- `global_activity_series`: chokepoint activity, food price/food-security index, disaster observations.
- `global_risk_features`: `as_of_utc`, window, source masks, features, `data_snapshot_id`, feature hash.
- `global_market_linkages`: eventi -> regioni, commodity/sector exposure e tradable proxy, metodologia/versione.

## Feature candidates — non un sentiment aggregato unico

### Geopolitical/Conflict

- `conflict_events_count_7d`, `conflict_event_count_growth_30d`, `violent_event_intensity`, `reported_escalations`, `civilian_impact`, `protest_count`.
- `conflict_forecast_level_country`, `forecast_change_3m` da VIEWS, **se** esiste release point-in-time.
- `sanctions_event_flag`, `trade_restriction_exposure` da fonti ufficiali.

### Food Security / Humanitarian

- `ipc_phase_area_weighted`, `population_in_ipc_3plus`, `food_security_deterioration`, `humanitarian_needs_trend`, `displacement_change`.
- `crop_hazard`, `rainfall_anomaly`, `food_market_price_inflation` solo se dataset copre regione ed epoca richieste.

### Natural / Economic

- `disaster_alert_severity`, `hazard_distance_to_supply_chain_asset`, `disaster_recovery_status`.
- `hormuz_transit_anomaly`, `suez_transit_anomaly`, `maritime_bottleneck_activity_zscore` **solo** se la serie PortWatch è recente e comparabile.
- `energy_exposure`, `trade_route_exposure`, `agricultural_sector_exposure` come ipotesi **da testare**, non probabilità di rendimento.

### Missingness and reliability

- `source_coverage_mask`, `staleness_seconds`, `reporting_density`, `first_seen_delay`, `revision_rate`, `duplicate_story_ratio`, `geocode_precision`, `human_verified_flag`.

## Dal rischio globale al Decision Engine

Non utilizzare un generico `geopolitical_risk_score > 70 => SELL`. Separare sempre:

1. **Event evidence** (che cosa sappiamo sia avvenuto, con quale ritardo e qualità).
2. **Exposure mapping** (se l'asset ETF/settore risulta esposto a regione, commodity o rotta).
3. **Financial impact hypothesis** (es. disruption shipping -> supply costs -> inflazione -> equities; catena causale **ipotetica**, versione e lag).
4. **Quant evidence** (prezzo/volatilità già mossi? cosa segnala Kronos/Chronos e quale probabile costo di turnover?).
5. **Decision System 1** produce BUY/SELL/HOLD *solo* nello stato consentito; Qwen System 2 può esaminare conflitti/ambiguità, con fonte citata.
6. **Independent Risk Engine** decide se una proposta è eseguibile; le notizie non possono mai bypassare cash limits, stale flags, stop su nuove aperture o idempotency.

La gravità delle sofferenze umanitarie non determina direttamente segno e dimensione del trade; evitare analogie semplicistiche o speculazioni su ogni crisi.

## MVP e integrazione su AGX Thor

**P0 (ingestion e dati di controllo):** GDELT, ReliefWeb, GDACS, e fonti macro già previste; collector CPU in Docker, batch/stream parsimoniosi, normalizzazione Python, PostgreSQL, Mosquitto per notifiche.  
**P1 (reporting e forecast di rischio):** UCDP, VIEWS, INFORM, FEWS NET/IPC, HDX HAPI, IMF PortWatch; ACLED solo dopo verifica licenza.  
**P2 (modello e strategia):** Event embedding, region/sector exposures, dedup multi-provider, selective Qwen explainability, backtest e paper shadow.

Qwen può creare sintesi e interpretazioni **con fonti**, ma non decidere fatti non verificati né generare ordini broker; priorità a feature strutturate semplici su CPU. Nessun requisito di eseguire un modello aggiuntivo 24/7 se non giustificato.

## Test e benchmark obbligatori

- [ ] Un evento non può influenzare il segnale prima di `available_at` e del cutoff temporale della strategia.
- [ ] Ingestion dopo un blackout non retrodata eventi; gli storici backfilled sono marcati `BACKFILL` e non usati come osservazioni disponibili nel passato senza snapshot originale.
- [ ] ACLED/UCDP/FEWS ecc. hanno licenze verificate per la **finalità d'uso**; nessuna chiave o articolo non licenziato nei log/LLM.
- [ ] GDELT story flood non crea artificialmente escalation di 100x: clustering, source diversity e provenance misurati.
- [ ] Forecast VIEWS con data di pubblicazione ed orizzonte leggibili, senza etichettare eventi previsti come eventi avvenuti.
- [ ] Distinguere fase IPC/FEWS, danni GDACS, fatalities UCDP e indices INFORM (unità e definizioni).
- [ ] Quant-only vs Quant+News vs Quant+Geopolitics vs Quant+Shipping vs Quant+All in Strategy Arena su periodi e costi comparabili.
- [ ] Misurare **P&L netto, turnover, Sharpe/Calmar, drawdown e sample size**; mantenere NO-GO se nessuna evidenza fuori campione.
- [ ] Missing feed, API quota o disaccordo tra fonti -> `UNKNOWN`/degraded e default non-operativo per strategie geo-dependent; le baseline quantitative indipendenti continuano.
- [ ] Incident e prompt injection da descrizioni/rapporti esterni non possono modificare policy o avviare tool.

## Dashboard Grafana — Global Risk

- Mappa dei **soli eventi realmente acquisiti** e tipizzati, con etichetta `reported/curated/forecast` e data; nessuna intensità inventata.
- Alerting geografico/eventi per conflitti, disastri e food risk; timeline `first_seen` vs `event_at`.
- Stato feed per fonte: quota, polling, lag, errori, revisioni, conflitti di classificazione, copertura e costo.
- PortWatch: transiti chokepoint osservati vs baseline stagionale, data di rilevazione.
- VIEWS vs UCDP: forecast per Paese confrontato con actual disponibili, non mischiare target.
- **Financial ablation**: ETF performance con/senza GlobalRisk, costo del segnale, esposizione, giorni in `UNKNOWN`.

## Dipendenze e riferimenti

- [News Intelligence](./13-news-intelligence-e-sentiment.md)
- [System 1](./12-system1-decision-engine.md)
- [Market State JEPA](./10-jepa-latent-market-states.md)
- [Risk/Broker](./05-risk-broker-ed-esecuzione.md)
- [Dataset e API globali](../docs/progetti-correlati/fonti-crisi-globali-geopolitica.md)
