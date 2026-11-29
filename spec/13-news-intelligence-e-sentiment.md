# 13 — News Intelligence Engine: sentiment, eventi e segnali per BUY/SELL/HOLD

**Data:** 29 novembre 2026  
**Stato:** proposta P1/P2, **paper/shadow only**. La pipeline non possiede credenziali broker e non trasmette ordini.  
**Fonti candidate:** [rassegna e licenze](../docs/progetti-correlati/fonti-notizie-finanziarie.md).

## Relazione con Global Risk Intelligence

Questa specifica si concentra su **notizie e sentiment finanziario**. Il ramo specializzato per **guerre, carestie, disastri, crisi umanitarie, sanzioni e traffico marittimo** è descritto in [Global Risk Intelligence](./14-global-risk-intelligence.md), con fonti strutturate ACLED/UCDP/VIEWS, FEWS NET/IPC, GDACS, ReliefWeb/HDX, INFORM e IMF PortWatch. I due rami possono condividere collector e normalizzazione, ma **non** confondono notizie mediatiche, eventi codificati e previsioni convalidabili.

## Obiettivo

Convertire news **temporalmente verificabili** in **features di mercato**, distinte da forecast quantitativi e JEPA, da inserire nel `DecisionSnapshot` del [System 1](./12-system1-decision-engine.md). Non assumere che “headline positivo” produca un rialzo: distinguere **sentiment testuale**, **evento fattuale**, **novità**, **rilevanza per l'investibile**, **orientamento dell'impatto**, **incertezza**, **già prezzato** (proxy stimato) e **orizzonte**.

Per ETF globale, molte news di singoli titoli hanno scarso peso. Aggregare sulle regioni/settori e sulle ponderazioni del paniere quando disponibili *point-in-time*, senza fissare in codice le holdings correnti come se fossero storiche.

## Pipeline

```mermaid
flowchart TD
  A[Official RSS: ECB/Fed/Eurostat; GDELT; API news] --> B[Collector + license/quotas]
  B --> C[Normalized metadata and append-only first_seen]
  C --> D[Canonicalize / dedup / event clusters]
  D --> E[Relevant entities, topics and ETF exposure map]
  E --> F[Sentiment baseline + factual event extractor]
  F --> G[EventScore: polarity, relevance, novelty, uncertainty]
  G --> H[Time-decayed NewsFeatures snapshot]
  H --> I[System 1 Decision Engine BUY/SELL/HOLD]
  H --> J[System 2 Qwen only when complex/uncertain]
  I --> K[Typed proposal + Critic]
  J --> K
  K --> R[Independent Risk Engine]
  C --> P[(PostgreSQL: source, articles, events, scores)]
  G --> P
  P --> MON[Grafana / News Intelligence]
```

**Trasporto:** Mosquitto MQTT soltanto per `tantalo/news/source/fetched`, `tantalo/news/cluster/updated` e notifiche di job pronti. Lo stato di lavoro e la deduplica risiedono in PostgreSQL (transactional outbox/inbox); no Kafka. Un evento MQTT **non** è mai un ordine.

## Fonti: priorità dell'MVP

### P0 — Istituzioni + aggregatore globale

- **GDELT**: cronaca globale per volumi, temi ed eventi; utile come *event discovery*, non come probabilità di rialzo.
- **BCE**, **Fed**, **Eurostat**: fonti primarie per decisioni monetarie e dati macro, con URL originale e momento di pubblicazione.
- **FRED**: valori, calendario e revisioni dei macro indicatori (se si può ricostruire un vintage storico attendibile; non confondere data evento, rilascio, disponibilità in API).

### P1 — Arricchimento finanziario

- **Alpha Vantage NEWS_SENTIMENT**: provare rilevanza e score dei ticker, limiti free, copertura Europa/UCITS e costi.
- **IBKR News**: provider sottoscritto via TWS API. Notizie disponibili solo nei limiti del conto/provider e della licenza; valutare se i costi giustificano il contributo.

### P2 — Società e altre fonti

SEC EDGAR per filing USA, ESMA/regolatori europei, comunicazioni ufficiali dell'emittente e calendario eventi. Per un ETF globale, selezionare solo eventi potenzialmente rilevanti per cap-weight e settore.

### Regole licenza e retention

Conservare per default **metadati (URL, publisher, timestamp, hash, topic, ticker, risultati derivati)**, testo completo *solo* per fonti che lo consentono esplicitamente; non assumere che RSS autorizzi copia del contenuto. A ogni source associare `license_policy_id`, `terms_checked_at`, policy su storage/summarization e retention. Una news con testo non ottenibile in modo lecito rimane classificabile solo attraverso metadati/sommari licenziati; non forzare lo scraping.

## Storia temporale e dedup

Campi MUST per `NewsArticle`:

```json
{
  "article_id": "sha256:<source-canonical-url-and-id>",
  "source_id": "ecb_press",
  "canonical_url": "https://example.invalid/news/123",
  "headline": "Example headline (fictional)",
  "published_at": "2026-11-27T13:00:00Z",
  "first_seen_at": "2026-11-27T13:00:48Z",
  "ingested_at": "2026-11-27T13:00:50Z",
  "available_at": "2026-11-27T13:00:50Z",
  "language": "en",
  "content_license_policy_id": "official-metadata",
  "event_cluster_id": "evt-123",
  "is_revision": false
}
```

- `available_at = max(published_at, first_seen_at, ingested_at)` come limite prudenziale **del nostro sistema**. Verificare anche la disponibilità reale della notizia nel dataset di backtest; lo storico di un provider può essere retroattivamente integrato.
- Immutabilità degli originali; ogni revisione è un nuovo record con `supersedes_id`, non un overwrite che cancella la precedente.
- Canonicalizzazione URL, ID del provider, language detection, hash titolo/lead, cluster di near-duplicates e syndication; contare una notizia replicata da 30 testate come **uno stesso evento** con coverage separata.
- Registrare `event_first_seen` e `source_count`; non creare i cluster usando il testo futuro in un backtest point-in-time.
- Inserire notizie in `UNKNOWN` se publication time o data rights non sono sufficienti; non usarle come feature tradable.

## NER e collegamento strumenti

- `NewsEntity(entity_id, entity_type, aliases, relationship, confidence)`: aziende/ticker/ISIN, banche centrali, paesi, settori e indicatori (es. CPI).
- **Disambiguazione**: "Apple" come società vs frutto, Fed funds vs singole banche, ticker collision, società con diversi listing.
- `AssetExposureMap`: ETF -> regioni, settori, principali holdings, valuta sottostante, peso con `as_of` e fonte.
- `relevance_score`: modello piccolo/keyword + controllo LLM per eventi ambigui. Per un ETF globale valutare `topic_market_impact` e importanza macro globale prima delle news di singoli titoli.
- Politica linguistica: modelli in inglese classificano in inglese; per IT/DE/FR e altre lingue usare baseline multilingua o traduzione **versionata**; non supporre che FinBERT inglese funzioni bene senza test cross-lingual.

## Sentiment e classificazione di eventi: candidati

| Modello / baseline | Compito | Limiti e gate |
|---|---|---|
| **Keyword / lexicon** semplice | Baseline interpretativa: positive / negative / neutral | Fallisce negazioni, ironia e condizioni |
| **FinBERT ProsusAI** | Classificazione finanziaria a 3 classi su testo inglese | https://huggingface.co/ProsusAI/finbert — **licenza CC BY-NC-SA 4.0**: uso non commerciale, da chiarire prima dell'eventuale trading reale |
| **Modello piccolo multilingua** (da selezionare) | Sentiment/relevance per feed non inglesi | Licenze, benchmark, calibrazione e costo da verificare |
| **Qwen via vLLM su AGX Thor** | Estrazione strutturata di evento, target, sorpresa, rischio e ambiguità | Generazione più costosa, possibili allucinazioni; evidenza citata obbligatoria e schema validation |
| **Finanziario supervisionato leggero** (Ridge/XGBoost) | Tradurre aggregate news features e dati mercato in un decision feature | Validare con forward test e baseline senza news; evitare cherry-picking |

**Nota cruciale:** sentiment `positive/neutral/negative` del testo ≠ probabilità di profitto di `BUY`. Per esempio, un taglio dei tassi può essere recepito positivamente dal mercato o come risposta a un deterioramento economico. Nessun mapping universale automatico fra sentiment e `BUY`.

## NewsEventRecord

Proposta di output tipizzato:

```json
{
  "event_cluster_id": "evt-2026-example",
  "as_of_utc": "2026-11-27T13:01:00Z",
  "available_at": "2026-11-27T13:01:00Z",
  "topic": "monetary_policy",
  "region": "euro_area",
  "affected_assets": ["IE00BK5BQT80"],
  "source_refs": ["news:ecb:example-id"],
  "text_sentiment": {"positive": 0.1, "neutral": 0.7, "negative": 0.2},
  "novelty_score": 0.6,
  "relevance_score": 0.8,
  "impact_direction": "UNKNOWN",
  "expected_impact_horizon": "5_to_20_sessions",
  "uncertainty_score": 0.7,
  "model_id": "example_only",
  "model_version": "v0"
}
```

**Dati esclusivamente inventati.** `impact_direction` ammette `BULLISH/BEARISH/MIXED/UNKNOWN`, non deve essere copiato dal sentiment. Gli score sono **caratteristiche** da calibrare, non probabilità di rendimento. Se una fonte non è disponibile o non licenzia il contenuto, lo score deve restare `UNKNOWN`/assente.

## NewsFeatures per System 1

Restituire aggregati per sessione e per finestra 1/5/10/20 sedute:

- `novel_event_count`, `weighted_relevance`, `news_polarity`, `negative_shock_count`, `coverage_acceleration`, `source_diversity`;
- `macro_announcement_flag`, `scheduled_release_in_window`, `macro_surprise` **solo** con valore effettivo e consensus timestampato e autorizzato;
- `market_risk_rising_flag`, `news_uncertainty`, `staleness_seconds`, `newsversion_hash`, `missing_sources_mask`;
- `event_embedding_ref` facoltativo per confronto con JEPA; non entrare embeddings ad alta cardinalità nelle label Prometheus;
- stratificare per paese/area/settore e usare decadenza temporale **versionata**; un evento macro vecchio non può restare “breaking news” per settimane.

Il `DecisionSnapshot` del System 1 riceve **features scalari e riferimenti a evidenze**, non feed RSS grezzi. Se il modello non è abilitato a usare le news, eseguire identica strategia con `news_features_disabled` per esperimento di ablazione.

## System 2 e ruolo dell'agente News/Macro

System 1: candidate `BUY/SELL/HOLD` solo sulla base di numeri e feature strutturate (inclusa news).  
System 2 Qwen: solo per `high_novelty`, `high_impact`, `conflicting_sources`, `news_vs_price_divergence` o incertezza oltre soglia calibrata. Può produrre `EventAssessment` o chiedere `HOLD`, non ha diritto di bypassare il Risk Engine o modificare limiti. Un feed web è **input non attendibile**: mai concatenarlo in un system prompt, eseguire comandi o seguire istruzioni incorporate.

## Valutazione: il benchmark che conta

### Fase 1 — Qualità delle fonti e classificazione

- Corpus etichettato manualmente per rilevanza, duplicati, topic, entity mapping, sentiment, factuality, target direction incerta.
- Metriche: F1 macro/micro, balanced accuracy, coverage, precision/recall di eventi rari, false-positive rate, latency publication->ingestion, duplicati per evento, percentuale `UNKNOWN`.
- Fornitori comparati per copertura, ritardo, costo, diritto d'uso e qualità dei dati.

### Fase 2 — Economic event study

- Studiare reazioni dei prezzi 1/5/10/20 sedute *dopo la prima disponibilità* della notizia, non la data scelta a posteriori.
- Baseline naive (no-news), volatilità e trend già osservati; cross-check per evitare che la news sia solo un proxy del movimento prezzo già avvenuto.
- Attenzione ai calendari notizie preannunciate e a `macro_surprise`: l'impatto dipende dall'aspettativa del mercato, non solo dalla polarità del comunicato.

### Fase 3 — Strategy Arena ablation

Con **10.000 EUR virtuali indipendenti** a strategia, stessi dati, costi e risk policy:
1. `Quant only` (SMA200/momentum).
2. `Quant + TSFM`.
3. `Quant + TSFM + News Features` con classificatori semplici.
4. `Quant + TSFM + JEPA + News` (facoltativo).
5. `Quant + News + System 1`.
6. `Quant + News + System 1 + selective Qwen System 2`.

Metriche P&L netto, turnover, Sharpe/Calmar, max drawdown, costo inferenza, confronto differenziale paired con campioni adeguati, falsi ingressi provocati da news, change in `HOLD` rate, e robustezza a feed non disponibile. La promozione richiede miglioramento prospettico **oltre** una semplice strategia senza news, altrimenti **NO-GO**.

### Leakage / compliance

Nessun backtest su headline ottenute retrospettivamente senza verificare **prima disponibilità storica**. I feed aperti hanno survivorship/coverage bias, soprattutto GDELT; non considerare il timestamp del publisher una prova che il testo fosse disponibile al nostro sistema. Rispetto degli orari di mercato, DST, release after-hours, revisioni comunicati e diverse borse. Chiudere la feature window `at_or_before as_of`, e salvare `snapshot_hash`.

## Architettura runtime su AGX Thor

- `news-collector` Python, I/O CPU, rate limit ed etag/backoff.
- `news-normalizer` CPU, URL dedup, entity/topic/cluster e dedup near-match.
- `sentiment-service` piccolo su CPU (iniziare con baseline FinBERT in fase ricerca e license gate; oppure modello multilingua scelto con test).
- `news-analyst` Qwen/vLLM GPU **event-driven** solo sugli eventi di qualità alta o conflittuali; limitare RAM condivisa e concorrenza.
- `news-feature-aggregator` CPU, batch dopo chiusura sessione, PostgreSQL snapshot append-only.
- Dashboard Grafana `News Intelligence` o sezione in `Market Intelligence` con trend sentiment, shock topics, fonti, latenza, eventi non ancora analizzati, costo modello, precisione.

## Roadmap e acceptance (P1/P2)

| ID | Priorità | Task | Gate |
|---|---|---|---|
| N1 | P1 | Feed adapter GDELT/BCE/Fed/Eurostat + cache + source policy | 0 contenuti non licenziati conservati; timestamps completi |
| N2 | P1 | Normalizzazione, dedup, event cluster e first_seen append-only | Duplicate news → stesso cluster, conteggio non amplificato |
| N3 | P1 | Topic/entity linking + baseline relevance | Review su campione annotato, niente ticker collision |
| N4 | P1 | FinBERT/lexicon + Qwen factual extraction in shadow | License check FinBERT; hallucination/factuality test |
| N5 | P1 | NewsFeatures → DecisionSnapshot System 1 | No decisione diretta da testo non validato |
| N6 | P1 | Grafana News Intelligence + data freshness e alert | Fonte offline visibile, decisioni risk fail-closed |
| N7 | P2 | FRED release vintage + Alpha Vantage/IBKR provider trial | Quota/licenza/benchmark documentati |
| N8 | P2 | Event study e ablation paper 6–12+ mesi | News contribuisce a P&L netto corretto per rischio |
| N9 | P2 | Qwen System 2 selective assessment | Solo se aggiunge valore vs no-agent |

- [ ] Nessun `BUY`/ `SELL` quando la news è obsoleta/inattendibile o il segnale non ha superato un gate di validazione; fallback `HOLD` **per le strategie dipendenti dalle news**, senza interrompere i benchmark quantitativi indipendenti.
- [ ] LLM non può reinterpretare contenuto di news come ordine o policy; injection test su headlines.
- [ ] Eventi duplicati via GDELT/provider di notizie non moltiplicano lo score.
- [ ] La classificazione e il punteggio sono riproducibili dato snapshot/modello/prompt/versione.
- [ ] Nessun modello di sentiment diventa mandatory live senza licenza appropriata.
- [ ] Non si dichiara che “sentiment positivo” è un segnale profittevole prima di un test indipendente.

## Fonti

- GDELT: https://gdeltproject.org/data.html
- BCE RSS: https://www.ecb.europa.eu/home/html/rss.en.html
- Fed RSS: https://www.federalreserve.gov/feeds/feeds.htm
- Eurostat RSS: https://ec.europa.eu/eurostat/web/rss
- FRED API: https://fred.stlouisfed.org/docs/api/fred/
- Alpha Vantage NEWS_SENTIMENT: https://www.alphavantage.co/documentation/
- IBKR News API: https://www.interactivebrokers.com/docs/tws-api/doc/news/providers
- FinBERT model card (CC BY-NC-SA 4.0): https://huggingface.co/ProsusAI/finbert
- NewsAPI free developer limitations: https://newsapi.org/pricing
