# Fonti di notizie finanziarie e macroeconomiche per Tantalo

**Ricognizione:** 29 novembre 2026  
**Ambito:** laboratorio di trading quantitativo/agentico su AGX Thor, principalmente ETF UCITS globali/mercato in EUR, paper trading.  
**Stato:** ricognizione di fonti verificabili, **non** contratti stipulati, chiavi API attivate o test di connettività dalla macchina Thor.

Per i sistemi specialistici di **conflitti, guerre, carestie, disastri, rischi strutturali e traffico marittimo**, vedere [Fonti globali di geopolitica e crisi](./fonti-crisi-globali-geopolitica.md) e la [specifica Global Risk Intelligence](../../spec/14-global-risk-intelligence.md). Questo catalogo resta focalizzato su comunicati economici e news finanziarie.

## Criteri di selezione

1. **Point-in-time**: fonte, `published_at`, `first_seen_at`, `ingested_at`, `available_at`, `event_at` (ove pertinente) verificabili. Il timestamp del publisher può essere inesatto, retrodatato o revisionato; ai fini del backtest conservare sempre la **prima osservazione locale**.
2. **Provenienza e credibilità**: fonte primaria (autorità, società, borse) separata da notizia ripubblicata, opinione o social.
3. **Rilevanza per l'investibile**: per un ETF globale contano shock macro USA/UE, politica monetaria, rischio sistemico, settori e paesi **pesati** sui componenti del fondo; la news di una società minuscola può essere irrilevante.
4. **Licenza**: lettura automatica, memorizzazione, riuso, ridistribuzione e invio di testo a modelli sono diritti diversi. Registrare `license_policy_id` e conservare solo metadati/sommari consentiti. RSS e feed pubblici **non** attribuiscono automaticamente il diritto a ripubblicare articoli integrali.
5. **Costi e mantenibilità**: preferire fonti ufficiali e API sostenibili per la bassa frequenza settimanale; evitare scraping di paywall e feed non autorizzati.

## Shortlist

| Fonte | Tipo | Utilità per Tantalo | Accesso e limitazioni | Priorità |
| --- | --- | --- | --- | --- |
| [GDELT Project](https://gdeltproject.org/data.html) — [DOC 2.0](https://blog.gdeltproject.org/gdelt-doc-2-0-api-debuts/) | Aggregatore globale, eventi e tono mediatico | Geopolitica, risk-off, topic volume, novità e copertura internazionale | API aperta, DOC ricerca recente; dati storici da GKG/raw/BigQuery. URL/metadati NON significano diritti sul testo dell'editore; campionamento e bias fra fonti | **P0** |
| [BCE — feed RSS](https://www.ecb.europa.eu/home/html/rss.en.html) | Autorità monetaria, discorsi, decisioni, comunicati | Rates EUR, comunicazione della banca centrale, rischio di mercato | RSS istituzionale; distinguere calendario e comunicazione effettivamente pubblicata | **P0** |
| [Federal Reserve — feed RSS](https://www.federalreserve.gov/feeds/feeds.htm) | Autorità monetaria USA | Rates USD, comunicati FOMC e guidance Fed | RSS ufficiale; usare timestamp effettivamente osservato e zona di mercato | **P0** |
| [Eurostat — RSS](https://ec.europa.eu/eurostat/web/rss) — [updates API](https://ec.europa.eu/eurostat/en/web/user-guides/data-browser/api-data-access/api-detailed-guidelines/catalogue-api/rss) | Statistiche economiche e pubblicazioni | CPI, GDP, employment, revisioni macro UE | RSS/API ufficiali; versionare il dato *as-released*, non usare revisioni future nel backtest | **P0** |
| [FRED — API](https://fred.stlouisfed.org/docs/api/fred/) — [release calendar](https://fred.stlouisfed.org/releases/calendar) | Serie macro e calendario | Tassi, inflazione, occupazione, growth e risk regime | Richiede key secondo API; calendario futuro e disponibilità del dato non coincidono sempre; per dati vintage valutare ALFRED | **P0** |
| [Alpha Vantage — NEWS_SENTIMENT](https://www.alphavantage.co/documentation/) — [limiti](https://www.alphavantage.co/support/) | Feed aggregato finanziario con sentiment e rilevanza ticker | Baseline già arricchita con ticker/topic/score | La documentazione indica 25 chiamate/giorno nel piano free ordinario; copertura e condizioni d'uso da testare per ETF europeo | **P1** |
| [IBKR TWS — news providers](https://www.interactivebrokers.com/docs/tws-api/doc/news/providers) — [historical headlines](https://www.interactivebrokers.com/docs/tws-api/doc/news/historical-headlines) | News dei provider sottoscritti dal conto | Integrazione co-locata al broker; query per contratto e provider | Richiede sottoscrizione API di ogni provider; termini e redistribuzione dipendono da provider; supporto IB Gateway/ARM64 da verificare | **P1** |
| [SEC EDGAR API](https://www.sec.gov/search-filings/edgar-application-programming-interfaces) | Filing societari USA | Earnings, material events, rischi aziendali per sottostanti USA | Accesso pubblico JSON senza chiave; rispettare limiti, user agent e sicurezza del sito; utilità indiretta per ETF globale | **P2** |
| [ESMA](https://www.esma.europa.eu/) | Autorità europea mercati | Eventi normativi e rischi sistemici | News e comunicazioni istituzionali; verificare endpoint RSS e condizioni prima di automatizzare | **P2** |
| [NewsAPI](https://newsapi.org/pricing) | Aggregatore di notizie web | Copertura opzionale e benchmark provider | **Free solo sviluppo**: vietato uso staging/production anche interno nel piano developer. Nessun testo integrale con gli ordinari piani; licenza da verificare | **P2** |

## Approccio consigliato in tre livelli

### Livello A — Fonti istituzionali ad alta affidabilità

**BCE, Fed, Eurostat, FRED e eventualmente SEC**: usare un `InstitutionalFeedConnector` con i campi `published_at`, `first_seen_at`, `source_id`, `release_type`, `region`, `link`. Per indicatori macro misurare il **valore pubblicato** rispetto a previsione/consensus *solo se esiste fonte licenziata e temporalmente corretta*; senza consensus non inventare un “surprise”.

### Livello B — Aggregazione globale per eventi

**GDELT**: query mirate (`ECB OR FOMC`, `oil supply`, `trade tariffs`, `bank stress`, `geopolitical escalation`) e `volume/tone` come feature di **copertura mediatica**, non rendimento atteso. Deduplicare racconti della stessa agenzia e distinguere la fonte originale dalla sindacazione. GDELT DOC 2.0 è soprattutto una ricerca **recente**, per backtest storici occorre studiare GKG e gli archivi.

### Livello C — Arricchimento finanziario licenziato

**Alpha Vantage** per valutare endpoint `NEWS_SENTIMENT` in trial e, in alternativa, **IBKR News** se esiste un provider sottoscritto economicamente sensato. Verificare quota, licenza, lingua, time-lag e qualità *prima* di sviluppare un adapter completo. Non dipendere da un solo provider commerciale.

## Ordine di implementazione

| Sprint | Connector | Obiettivo del test |
|---|---|---|
| 1 | ECB, Fed, Eurostat e GDELT | 100+ record con `available_at`, dedup e mapping macro per ETF |
| 2 | FRED e metadata macro revisionati | Event study con release lag e controllo “future information” |
| 3 | Alpha Vantage `NEWS_SENTIMENT` trial | Verificare copertura e rilevanza per strumenti UCITS |
| 4 | IBKR news via API | Verificare providers attivi, costo, diritto d'uso, latenza e rate limit |
| 5 | SEC, ESMA e altre fonti | Solo se l'ablazione prova contributo incrementale |

I numeri dello sprint sono **target interni**, non volumi garantiti dalle fonti.

## Tracciamento requisiti di licenza

Per ogni `news_source` registrare:
- `license_url`, `terms_checked_at`, `allow_fetch_metadata`, `allow_store_fulltext`, `allow_derived_features`, `allow_send_to_local_llm`, `retention_max_days`, `redistribution_prohibited`;
- `quota_daily`, `quota_per_minute`, `estimated_cost_monthly`, `requires_api_key`, `requires_market_data_subscription`;
- `time_resolution`, `coverage_languages`, `historical_backfill`, `provider_sla`, `publication_lag_estimate` (misurato e non presunto).

**Copyright e database rights:** conservare URL, titolo/estratti solo nei limiti del provider, classificazioni, timestamp, hash, eventi e riferimenti. Non scaricare/copiare sistematicamente il full text senza permessi. Nessun feed viene passato senza sanificazione direttamente come istruzioni all'LLM.

## Riferimenti ufficiali principali

- GDELT raw/GKG: https://gdeltproject.org/data.html
- BCE RSS: https://www.ecb.europa.eu/home/html/rss.en.html
- Federal Reserve RSS: https://www.federalreserve.gov/feeds/feeds.htm
- Eurostat RSS: https://ec.europa.eu/eurostat/web/rss
- FRED API: https://fred.stlouisfed.org/docs/api/fred/
- IBKR News API: https://www.interactivebrokers.com/docs/tws-api/doc/news/providers
- Alpha Vantage API: https://www.alphavantage.co/documentation/
- SEC EDGAR: https://www.sec.gov/search-filings/edgar-application-programming-interfaces
