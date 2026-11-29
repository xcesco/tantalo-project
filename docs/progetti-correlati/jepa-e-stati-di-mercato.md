# JEPA, previsione latente e stati di mercato — Ricerca per Tantalo

**Revisione:** 29 novembre 2026  
**Stato:** rassegna scientifica e software; non risultati economici di Tantalo.  
**Sigla:** JEPA = **Joint-Embedding Predictive Architecture**. Nelle conversazioni precedenti è comparso anche "JEV", interpretato qui come riferimento alla famiglia JEPA; non risulta una famiglia standard di forecasting finanziario denominata JEV.

## Perché JEPA è diversa da un forecaster classico

I forecast model (es. Kronos, Chronos-2) cercano di prevedere prezzi, OHLCV o distribuzioni dei rendimenti futuri. Un modello JEPA **impara a predire rappresentazioni latenti** di periodi mancanti/futuri, confrontando i vettori previsti con quelli calcolati da un target encoder. Può diventare utile per:

- **market regime / state embedding**: trend persistente, alta/bassa volatilità, correlazioni, concentrazione del rischio, liquidità;
- **regime change e anomaly detection**: variazioni del mercato, non necessariamente anticipazione degli shock;
- **risk conditioning**: scegliere se diminuire esposizione o sospendere nuove operazioni; NON sostituire hard limits;
- **features per altre strategie**: embeddings usati da un semplice regressore classificatore/probe oppure in Strategy Arena.

Un embedding ben formato non equivale automaticamente a prevedere una direzione, né a generare alfa netto.

## Lavori e implementazioni pertinenti

| Riferimento | Tipo / fonti | Cosa rende interessante | Risultati / limiti |
|---|---|---|---|
| **Joint-Embedding Predictive Learning of Latent Market States in U.S. Equities**, Mahns, Balestriero, Assran, ICML 2026 | Paper peer-reviewed https://proceedings.mlr.press/v306/mahns26a.html | Tokenizer permutation-invariant per basket di titoli + temporal JEPA, embeddings giornalieri di stato mercato | Embeddings legati a volatilità, concentrazione correlazioni e dimensione fattoriale; **associazione debole con la direzione**; rileva riprese graduali meglio degli onset di stress |
| **Market-Conditioned JEPA (MC-JEPA)**, novembre 2026 | Preprint https://arxiv.org/abs/2611.13572 | Apprende risk/exposure/liquidità/return representations usando shock comuni osservati **in training** | Autori riferiscono migliori RankIC e portfolio backtest su A-shares cinesi; non prova profitti europei; futuro fattore di mercato in training è **privileged information**, non disponibile come input nel live |
| **Fin-JEPA** (2026) | Paper/preprint https://papers.ssrn.com/sol3/papers.cfm?abstract_id=6855118 ; repo https://github.com/cedricwyh/fin-jepa | Encoder/predictor ridotto, rappresentazione di serie finanziarie | Secondo gli autori, la sorpresa/errore latente ha segnale azionario **debole o nullo** (AUC ~0,49 e rank correlation ~0); non promette trading redditizio |
| **Does JEPA Find Alpha?** (Bryan Vine, giugno 2026) | Ricerca indipendente https://bryanvine.github.io/jepa-trader/ | LOB, OHLCV, sentiment e carry, protocolli anti-leakage e walk-forward | Rappresentazioni apprendono struttura ma **non** superano robustamente modelli lineari semplici e costi di esecuzione |
| **TS-JEPA** / *Joint Embeddings Go Temporal* | Paper https://arxiv.org/abs/2509.25449 ; codice https://github.com/Sennadir/TS_JEPA | Adatta JEPA alla rappresentazione di serie temporali, classification e forecasting | Benchmark generici, da validare sul mercato; non prova un vantaggio economico |
| **TimeJEPA** | Codice/prototipo https://github.com/IUseAMouse/TimeJEPA | Modelli univariati JEPA, quantile forecasting e prove su GIFT-Eval | Paper indicato come *in preparation* dal repository; non è un track record di trading |
| **FI-JEPA** | Prototipo https://github.com/btatum26/FI-JEPA | Market-state embedding con dati asset, mercati e macro, frozen probes walk-forward | Autore esplicitamente distingue rappresentazioni da profittabilità |
| **Does JEPA Pretraining Help Time Series Forecasting?** (2026) | Studio https://arxiv.org/abs/2609.31680 | Nove backbone e undici benchmark forecasting | Miglioramenti **dipendono dall'architettura**, talvolta peggioramenti: non aggiungere JEPA senza controlli |

## Come trasformare JEPA in una prova Tantalo

**Priorità P1/P2 (dopo baseline e risk engine, non come prerequisito del primo paper trading):**

1. Costruire `MarketStateEncoder` che estrae embedding da `MarketWindow` con timestamp, snapshot, versioni e quality flags.
2. Partire da un esperimento **semplice, non supervisionato**: encoder TS-JEPA / FI-JEPA su finestre daily OHLCV + volatilità, *con un pannello di più asset*, perché da un solo ETF i fattori cross-sectional risultano poco identificabili.
3. Congelare l'encoder, addestrare una **probe lineare/ridge** per tre target: volatilità futura, regime alta/bassa volatilità, drawdown/proxy rischio; solo in seconda istanza return direction.
4. Testare `SMA200` vs `SMA200 + filtro JEPA` vs `SMA200 + filtro ATR/volatilità convenzionale`. Uguali asset, date, fill assumptions, capitale virtuale, costi e risk policy.
5. Introdurre stato `UNKNOWN` se embedding fuori distribuzione, modello non calibrato, dati mancanti o salti di regime non verificati: niente ampliamento esposizione.
6. Valutare turnover, rendimento netto, max drawdown e errori di regime, non soltanto la reconstruction/prediction loss del JEPA.

## Anti-leakage specifico JEPA

- La costruzione di feature, standardizzazione, scelta del pannello di titoli e training split sono **point-in-time**, evitando survivorship bias. Alcuni paper usano il fattore di mercato futuro nel *training*: assicurarsi che l'inferenza non lo utilizzi.
- Se si prova un market-conditioner, documentare cosa era conoscibile in inferenza: nessun fattore futuro può essere ricostruito con dati del giorno di test già concluso.
- Autoencoder/JEPA su tutte le date prima di una valutazione storica può contaminare il test anche senza label: fare retraining solo sui blocchi passati in un walk-forward oppure segnare lo studio come retrospettivo potenzialmente contaminato.
- Imputazione dei missing values e costruzione di universi solo con informazioni conosciute allora; evitare di stabilire il campione futuro ex post.
- Nessun `MarketRegime` applicato a un ordine live se lo stesso regime non è stato registrato prima del momento d'azione.

## Compatibilità AGX Thor

Training JEPA potenzialmente economico rispetto a un grande LLM, ma stimare *dopo benchmark* tempo, consumo e RAM: aarch64/PyTorch/CUDA/JetPack e checkpoint dei singoli progetti vanno verificati. In fase di produzione un **encoder congelato** leggero può produrre embeddings giornalieri e girare in parallelo al processo quantitativo, senza tenere una GPU interamente occupata.

## Criterio di promozione

Il JEPA entra nella policy operativa **solo** se migliora una metrica pre-registrata (per esempio stabilità del drawdown o rendimento netto corretto per il rischio) rispetto alle baseline, su forward test davvero nuovi, con costi e intervalli di confidenza. Un regime score non può mai bypassare il Risk Engine.

## Fonti e letture tecniche

- ICML 2026, Mahns et al.: https://proceedings.mlr.press/v306/mahns26a.html
- MC-JEPA: https://arxiv.org/abs/2611.13572
- Fin-JEPA: https://github.com/cedricwyh/fin-jepa
- Does JEPA Find Alpha?: https://bryanvine.github.io/jepa-trader/
- TS-JEPA: https://github.com/Sennadir/TS_JEPA
- TimeJEPA: https://github.com/IUseAMouse/TimeJEPA
- FI-JEPA: https://github.com/btatum26/FI-JEPA
- JEPA pretraining review: https://arxiv.org/abs/2609.31680
