# Fonti globali: geopolitica, guerre, carestie, disastri e commercio

**Ricognizione:** 29 novembre 2026. **Ambito:** Global Risk Intelligence per Tantalo (ricerca e paper trading).  
Questa pagina distingue **osservazioni**, **valutazioni** e **previsioni**; una crisi umanitaria non è di per sé un segnale finanziario né una misura della probabilità di rendimento.

## Inventario verificato

| Fonte | Copertura | Tipo | Cadenza e API/dati | Priorità Tantalo |
| --- | --- | --- | --- | --- |
| [GDELT Project](https://gdeltproject.org/data.html) | Notizie ed eventi mondiali, proteste, conflitti, diplomazia, eventi geolocalizzati e GKG | Segnali **media-derived** (non fatti indipendentemente confermati) | Export Events/GKG ogni ~15 minuti, BigQuery e API DOC/GEO secondo disponibilità | **P0**, early signal |
| [ACLED](https://acleddata.com/acled-api-documentation) | Violenza politica, scontri armati e proteste, con coordinate, attori e caratteristiche evento | Eventi **codificati** e revisionati | Dataset aggiornati circa settimanalmente; API **OAuth** con account | **P1**, corroboration + regime |
| [UCDP](https://ucdp.uu.se/apidocs/) | Conflitti organizzati, eventi geolocalizzati, attori e stime morti | Dataset di ricerca, geocoded | Serie GED definitive annuali e **Candidate Events mensili**; REST API | **P1**, backtest/validazione |
| [VIEWS](https://viewsforecasting.org/data/) | Previsioni di violenza organizzata, probabilità/intensità a livello paese/subnazionale | **Forecast di conflitto**, NON osservazione | **Mensile**, orizzonte 1–36 mesi; REST API e dataset pubblici | **P1**, external risk forecast |
| [ReliefWeb / UN OCHA](https://apidoc.reliefweb.int/) | Rapporti umanitari, situazioni d'emergenza, disastri e aggiornamenti degli operatori | Report istituzionali e di agenzie, con metadati/fonti | JSON API `/v2/reports` e `/v2/disasters`; autenticazione/rate limits da verificare prima del deployment | **P0**, reporting |
| [HDX Humanitarian API — HAPI](https://hdx-hapi.readthedocs.io/en/latest/) | Food security, sfollati, popolazione colpita, humanitarian needs, rainfall e prezzi alimentari | Indicatori strutturati multi-sorgente | REST API, copertura e granularità cambiano per paese e indicatore | **P1**, confluenza dataset |
| [FEWS NET](https://help.fews.net/fde/v3/fews-net-api) | Sicurezza alimentare, classificazioni IPC-compatibili, prezzi, agroclima | Dati e **proiezioni** di food insecurity | API Data Warehouse, dati GeoJSON/CSV; non tutte le regioni del mondo sono monitorate con lo stesso dettaglio | **P1**, carestie / food |
| [IPC/CH](https://docs.api.ipcinfo.org/) | Classificazione severità dell'insicurezza alimentare acuta: fasi IPC 1–5 | Analisi e classificazione per area/popolazione, anche proiezioni | Public API e dataset scaricabili; aggiornamenti a tornate, non feed minuto-per-minuto | **P1**, corroboration |
| [GDACS (UN/JRC)](https://www.gdacs.org/gdacsapi/swagger/index.html) | Allerte globali per terremoti, alluvioni, cicloni, vulcani e altri disastri | Alert disaster, geospatial e impatto stimato | API JSON + feed RSS/GeoRSS, eventi aggiornati con frequenze variabili | **P0**, natural hazards |
| [INFORM Risk](https://drmkc.jrc.ec.europa.eu/inform-index/INFORM-Risk/Results-and-data) | Rischio strutturale di crisi su base nazionale | Indice di vulnerabilità/esposizione, **non** breaking-news | Rilasci periodici (es. 2026) | **P1**, rischio di fondo |
| [INFORM Warning](https://drmkc.jrc.ec.europa.eu/inform-index/inform-warning-tool/) | Segnali e scenari di crisi a 1–12 mesi | Warning / projection | Aggiornamenti periodici; disponibilità download/automazione da verificare | **P1**, forward regime |
| [INFORM Severity](https://drmkc.jrc.ec.europa.eu/inform-index/INFORM-Severity/Results-and-data) | Gravità delle crisi umanitarie | Indice crisi **correnti** | Pubblicazioni periodiche | **P1**, conferma / contestualizzazione |
| [ACAPS](https://api.acaps.org/) | Global humanitarian datasets, severity, scenari, accesso umanitario e situazioni | Assessment/dati compilati | REST API documentata, termini per dataset da verificare | **P1**, scenario analysis |
| [IMF PortWatch](https://portwatch.imf.org/) | Porti e choke points marittimi; Suez, Hormuz, Bab el-Mandeb, Panama etc. | **Effetti economici osservabili**: transiti, capacità, congestione | Dati AIS/satellite e servizi geospaziali; reporting non sempre immediato, copertura e qualità variabili | **P1**, market relevance |
| [EU sanctions resources](https://finance.ec.europa.eu/eu-and-world/sanctions-restrictive-measures/overview-sanctions-and-related-resources_en) | Sanzioni economiche internazionali, misure UE, atti ufficiali | Atti legali / policy events | Documenti ufficiali e risorse pubbliche; frequenza event-driven | **P1**, official trade policy |

## Accesso, diritti e limitazioni

### GDELT (P0)

- Export del **GDELT Project** e infrastruttura **GDELT Cloud** sono prodotti distinti; non dare per scontate API, costi, caratteristiche o licenze equivalenti.
- GDELT è modellato su copertura giornalistica: **mention intensity != intensity degli eventi**. Rumore, errori geolocation, bias di lingua, ridondanza e reporting disomogeneo sono da quantificare.
- La presenza di più articoli sulla stessa guerra **non** rappresenta necessariamente più scontri.
- Il feed identifica potenziali **eventi da verificare**; una replica da ACLED/UCDP o una fonte ufficiale costituisce evidenza differente, non “più voti” dello stesso segnale.

### ACLED (P1, licenza sensibile)

- [Getting started](https://acleddata.com/api-documentation/getting-started): accesso registrato con OAuth.
- [EULA (novembre 2026)](https://acleddata.com/eula): l'uso da parte di **entità commerciali** richiede licenza corporate, e gli agenti/crawler devono usare l'API designata nel rispetto di limiti e policy. Non trasformare il carattere gratuito di alcune registrazioni in un'autorizzazione implicita all'uso commerciale.
- Dataset settimanali: utili per trend/ground-truth proxy, non per intervenire nei minuti di un evento. Gli eventi sono soggetti a correzioni.

### UCDP e VIEWS (P1)

- UCDP dati definitivi annuali, **Candidate Events mensili**: distinguere il timestamp di evento da **pubblicazione** del file/versione. Nessuna conoscenza retroattiva nel backtest.
- VIEWS offre **previsioni di conflitti** fino a 36 mesi e pubblica mensilmente snapshot/versioni. Il rilascio del modello del mese deve essere utilizzabile **solo dopo publication timestamp**; i forecast non predicono automaticamente ETF o materie prime.
- Fonte: https://viewsforecasting.org/faq/ e https://ucdp.uu.se/downloads/

### FEWS NET / IPC (P1)

- FEWS NET copre aree e Paesi selezionati; **IPC-compatible** non significa coincidente con le analisi **IPC consensus**. Mantenere `classification_system` e `model_source` diversi.
- Le fasi IPC (1–5) riguardano il grado di insicurezza alimentare in un'area/popolazione, **non** il prezzo futuro del grano. Classificazioni e proiezioni vengono pubblicate a frequenza inferiore rispetto al mercato.
- [FEWS NET API](https://help.fews.net/fde/v3/fews-net-api), [IPC Public API](https://docs.api.ipcinfo.org/), [IPC/CH dashboard](https://www.ipcinfo.org/ipcinfo-website/ipc-dashboard/).

### GDACS, ReliefWeb, HDX HAPI, ACAPS (P0/P1)

- GDACS è un **sistema di alert**: rischio stimato non equivale a perdita economica confermata. Registrare revisioni, coordinate e passaggio da early warning a post-event.
- ReliefWeb raccoglie **report di operatori**; il ritardo fra evento sul territorio e pubblicazione può essere significativo.
- HDX/HAPI e ACAPS aggregano fonti differenti con granularità, copertura, latenza e condizioni d'uso non uniformi.

### IMF PortWatch (P1, trasferimento al mercato)

- PortWatch usa dati navali/AIS e satellitari per misurare variazioni di traffico e stimare impatti commerciali; non misura il prezzo del petrolio. Segnali possono riflettere deviazioni, stagionalità, GPS jamming e ritardo di pubblicazione.
- [World Bank: esempi API/serie PortWatch](https://worldbank.github.io/alternative-data-for-crisis/notebooks/disruptions-business-trade/chokepoints-monitor.html).
- Per trading, confrontare con **prezzi e volatilità già osservati**, oltre che con news sullo stesso evento.

## Raccomandazione di integrazione a Tantalo

### MVP P0 (quattro ingressi)

1. **GDELT**: eventi dal flusso globale -> `GlobalEventCandidate` (non confermato).
2. **ReliefWeb**: report su crisi -> `HumanitarianReport` (autore/data/tipo).
3. **GDACS**: disastri -> `DisasterAlert` (tipo/severità/stato).
4. **Informazione da fonti macro già previste** (BCE/Fed/Eurostat) -> `OfficialMacroEvent`.

### P1 (conflitti, rischi strutturali, food security e commercio)

- **ACLED** (dopo gate licenza), **UCDP**, **VIEWS** per il conflitto; **FEWS NET**, **IPC/CH**, **HDX** e **INFORM** per vulnerabilità e crisi alimentari; **IMF PortWatch** per lo shock su shipping e trade; **ACAPS** per contesto umanitario.
- Mappe di rischio separate da score “bullish/bearish”. Un conflitto e una carestia sono fatti/valutazioni su comunità umane, non etichette da trasformare automaticamente in BUY.

## Indicazioni di priorità economica

Tantalo inizialmente tratta ETF azionario globale: non è plausibile che **ogni** evento geolocalizzato abbia impatto misurabile sul valore del fondo. Prima dei layer LLM, filtrare solo eventi potenzialmente rilevanti:

- shock energia (produzione/importazione petrolio-gas, rotte shipping, corridoi critici);
- shock alimentari (agroclima, raccolti, fertilizzanti, esportazioni, food commodities);
- supply chain (porti, interruzione logistica, fabbriche significative);
- sanzioni/trade policy/tariffe/cambio di regime monetario;
- conflitti con coinvolgimento di grandi economie o supply chains internazionali.

Un *impact hypothesis* non è una previsione finanziaria certificata; collegare scenario e geografia a proxy di mercato **misurabili**, poi testare l'incremento rispetto alle baseline senza il dato.

## Dati e validazione

Ogni evento ha `event_at`, `published_at`, `first_seen_at`, `available_at`, `geo`, `country_iso3`, `source_id`, `source_event_id`, `revision_id`, `source_confidence`, `status: REPORTED/ASSESSED/CONFIRMED/FORECAST`, `hazard_type`, `severity`, `affected_sector` (opzionale). **Mai retrodatare la prima osservazione del nostro sistema.**

- Normalizzare ISO3 + coordinate (eventi geo diversi possono sovrapporsi); usiamo cluster con dedup **point-in-time**.
- Reporting bias, conflation fatality estimates, false positives e ritardi vanno esposti in Grafana.
- Separare `severity_humanitarian` dalla `financial_relevance`; i due score non hanno la stessa unità o significato.
- Provenienza di un numero: campo e versione del dataset (un valore revisionato non sovrascrive i risultati dei backtest storici).
- Se si prova un indice aggregato di *Global Risk*, definire pesi **prima** del test e confrontarlo con feature macro standard, VIX/volatility proxy e random/no-news.
- Per l'ETF, benchmarkizzare `Quant only`, `Quant+News`, `Quant+Geopolitics`, `Quant+Shipping`, `Quant+All`; stesso capitale e stessi costi, con risultati NO-GO se nessun vantaggio robusto.

## Risorse ufficiali

- GDELT https://gdeltproject.org/data.html
- ACLED https://acleddata.com/acled-api-documentation
- UCDP https://ucdp.uu.se/apidocs/
- VIEWS https://viewsforecasting.org/data/
- ReliefWeb https://apidoc.reliefweb.int/
- GDACS https://www.gdacs.org/gdacsapi/swagger/index.html
- HDX HAPI https://hdx-hapi.readthedocs.io/en/latest/
- FEWS NET https://help.fews.net/fde/v3/fews-net-api
- IPC https://docs.api.ipcinfo.org/
- INFORM https://drmkc.jrc.ec.europa.eu/inform-index/
- ACAPS https://api.acaps.org/
- PortWatch https://portwatch.imf.org/
