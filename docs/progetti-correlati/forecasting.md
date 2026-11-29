# Time-Series Foundation Models e mercato finanziario

## Candidati

| Modello | Fonte | Esperimento |
|---|---|---|
| Kronos, modello finanziario OHLCV | https://github.com/shiyu-coder/Kronos | Previsione OHLCV/ritorni su ETF azionari |
| Chronos-2 (Amazon) | https://github.com/amazon-science/chronos-forecasting | Forecast probabilistico e quantili |
| TimesFM (Google) | https://github.com/google-research/timesfm | Baseline TSFM generalista; **controllare licenza dei pesi di ogni versione** |
| Moirai 2 (Salesforce) | https://github.com/SalesforceAIResearch/uni2ts | Modello generalista alternativo |
| XGBoost / regressione Ridge | Implementazione locale | Baseline supervisionata semplice su feature OHLCV, trend e volatilità |
| No-change / random walk | Implementazione locale | Baseline: prezzo futuro invariato |
| SMA200 / momentum | Implementazione locale | Baseline strategica non-ML |

## Ramo separato: previsione in spazio latente JEPA

Gli approcci **TS-JEPA, Fin-JEPA, MC-JEPA** non equivalgono a forecast probabilistici di prezzo. L'obiettivo principale può essere una rappresentazione latente del **regime di mercato**, della volatilità o della struttura del rischio, da usare come filtro. Per studi, fonti, limiti e protocolli di validazione vedere [JEPA e stati latenti di mercato](./jepa-e-stati-di-mercato.md) e [specifica JEPA](../../spec/10-jepa-latent-market-states.md).

## Evidenza negativa da considerare

- https://arxiv.org/abs/2611.12141 — *Do Time-Series Foundation Models Forecast Index-Futures Returns?* (2026): nello specifico test preregistrato e cieco su futures intraday **0 delle 160 combinazioni principali** ha battuto un baseline no-change. Non generalizzare il risultato a ETF a 5, 10 e 20 sedute.
- https://arxiv.org/abs/2606.27100 — *Pretrained Time-Series Foundation Models for Financial Return Forecasting* (2026): i modelli preaddestrati sono prior utili, ma non una garanzia di alfa finanziario.
- https://arxiv.org/abs/2608.31041 — survey sul trading quantitativo agentico: il forecasting non si traduce automaticamente in P&L reale.

## Contratto di previsione di Tantalo

Input: `instrument_id`, `as_of_utc`, `available_at`, `data_snapshot_id`, `model_id`, `model_version`, `horizon_sessions` ∈ {5, 10, 20}. Output: quantili del rendimento (`p10`, `p50`, `p90`), probabilità direzionale **solo se calibrata**, dati di provenance e `target_session`.

- Persistenza **append-only** delle previsioni emesse; no backdating.
- La valutazione è consentita dopo l'orizzonte `target_session`.
- Ricerca: forecast MAE/quantile loss/coverage/directional accuracy, confronto naive; traduzione in strategia, performance **netta** con costi e slippage.
- Evitare contaminazione temporale: il pretraining dei modelli pubblici può includere dati del periodo su cui si vuole fare backtest. Per dimostrazioni solide, usare anche forward test genuinamente nuovi.
- Nessun ensemble adottato solo perché “tre modelli concordano”: provarlo con ablazione e split out-of-sample.
- CPU/GPU, batch e RAM su AGX Thor vanno **misurati**; non dichiarare benchmark di inferenza finché non esistono test sulla specifica configurazione.
