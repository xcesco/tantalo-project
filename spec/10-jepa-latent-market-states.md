# 10 — JEPA / latent market-state research track

**Stato:** EXPERIMENT; non è una strategia pronta per il live e **non** cambia le policy di rischio.  
**Riferimento scientifico:** [rassegna JEPA](../docs/progetti-correlati/jepa-e-stati-di-mercato.md).

## Decisione architetturale

Aggiungere un possibile `MarketStateEngine`, **distinto** da `ForecastService`, `StrategyEngine`, agenti LLM, `RiskEngine`.

```mermaid
flowchart TD
  A[Point-in-time OHLCV + market breadth + macro] --> F[Feature pipeline and data snapshot]
  F --> J[MarketStateEncoder JEPA]
  J --> E[(Append-only market state embeddings)]
  E --> P[Simple frozen probes: vol/regime/risk]
  P --> S[Quant Strategy / Policy inputs]
  S --> R[Independent Risk Engine]
  R --> X[Execution adapter: paper only]
  E --> G[Grafana: Regime and Representation Drift]
```

**Non** inserire JEPA nel motore di esecuzione e non permettere che il modello imposti limiti di rischio, ordini o credenziali.

## Contratti

```python
class MarketStateEncoder(Protocol):
    def encode(self, window: MarketWindow) -> MarketStateRecord: ...

class MarketStateRecord(BaseModel):
    instrument_universe_id: str
    as_of_utc: datetime
    generated_at_utc: datetime
    data_snapshot_id: str
    model_id: str
    model_version: str
    embedding_ref: str              # puntatore a tensore/versione, non Prometheus label
    regime_id: str | None           # UNKNOWN finché non calibrato
    ood_score: float | None
    status: Literal["VALID","UNKNOWN","FAILED"]
```

Ogni output include `available_at`, policy/model/code hash e id esperimento. Il latente non è una probabilità di rialzo. Le classificazioni di regime sono output di probe, non proprietà garantite da JEPA.

## Experiments (in ordine)

| ID | Ipotesi | Modelli | Baseline obbligatoria | Metriche e gate |
|---|---|---|---|---|
| JEPA-01 | L'embedding cattura regime volatility/correlation meglio di feature semplici | TS-JEPA o FI-JEPA | ATR, realized vol, PCA, HMM su feature deterministiche | Out-of-sample risk/vol calibration + drift |
| JEPA-02 | Una probe lineare su embedding migliora la previsione del rischio a 5/10/20 sedute | Frozen encoder + ridge/logistic | Ridge/XGBoost su feature tradizionali | MAE/Brier/accuracy e intervalli |
| JEPA-03 | Filtro di regime riduce drawdown senza annullare rendimento netto | SMA200 + score JEPA | SMA200, SMA200 + realized vol gate | P&L netto, turnover, drawdown, exposure |
| JEPA-04 | Embedding + Chronos/Kronos aggiungono valore | TSFM + JEPA | TSFM, JEPA-alone, SMA, benchmark statico | Ablation con dati e costi identici |
| JEPA-05 | MC-JEPA cross-sectional generalizza a ETF europei | Implementazione research gated | Modello per-asset; fattori tradizionali | Data availability, survivorship e rischio leakage |

**JEPA-01/02 prima**, JEPA-05 solo quando avremo pannello multi-strumento con dati puliti e controlli anti-survivorship. Il single-ETF VWCE non consente di riprodurre in modo fedele paper basati su 512 azioni. Nessuna strategia JEPA nel paper trading principale fino a superamento del test.

## Data readiness

- Una sola serie ETF è sufficiente per testare un encoder temporale univariato; **non** per ricostruire risultati di fattori cross-sectional.
- Iniziare con dati giornalieri di ETF/indici, ritorni, volatilità realizzata, log-volume; disambiguare `event_ts` e `available_at`.
- Regimi sono altamente non stazionari: fissare la definizione dei target **prima** di vedere i risultati finali.
- Se utilizziamo notizie o macro, rispettare data/ora di pubblicazione e revisioni successive; no future target factors in inference.

## Valutazione e vincoli

- Walk-forward con pretraining/training di JEPA, normalizzazione e probe **fit solo sul passato**, più un periodo paper prospettico congelato.
- Classificazione di regimi: stabilità fra campioni, OOD detection, accuracy per volatilità e rischio, lead time verso cambi strutturali (senza promettere previsione di shock).
- Beneficio di trading: differenza di rendimento netto/risk-adjusted vs baseline con distribuzione dei risultati e stress test.
- È un **NO-GO** se il JEPA migliora solo loss latente ma non rischio, forecast o P&L netto.

## Osservabilità Grafana proposta

Ottava vista opzionale **Market State Lab**, oppure pannelli integrati in Forecast Intelligence:

- timeline dei regimi (LOW_VOL / HIGH_VOL / TRANSITION / UNKNOWN) con legenda di *modello e versione*;
- volatilità prevista vs realizzata, probabilità calibrate, drift/score OOD;
- regime vs drawdown/exposure/turnover, numero di eventi per stato;
- confronto ablation quant-only, quant+vol-gate, quant+JEPA-gate;
- latenze batch su AGX Thor, GPU peak RAM, costo del worker.

Grafana *non* abilita trading e non può aggiornare i pesi JEPA o la policy di rischio.

## Milestone

- **M6a/P1:** integrazione `MarketStateEncoder`, baseline economiche e probe su dati puntuali.
- **M6b/P2:** JEPA-01/02 offline, TS-JEPA, regime metrics, report reproducibility.
- **M9+/P2:** JEPA-03/04 shadow paper (non ordini reali); MC-JEPA solo come ricerca avanzata.
- **M10/DEFERRED:** eventuale promozione subordinata agli stessi gate live già definiti in `09-roadmap-e-acceptance.md`.

## Note di evidenza

ICML 2026 sul mercato USA trova associazione fra stato latente, volatilità e struttura correlativa, ma debole segnale sulla **direzione**. MC-JEPA dichiara risultati migliori in backtest sul mercato cinese, non verificati su ETF UE. Uno studio indipendente (*Does JEPA Find Alpha?*) trova **nessuna** edge robusta netta vs regressioni semplici e costi. Pertanto JEPA è **strumento di ricerca**, non sostituto del risk gate o promessa di rendimento.
