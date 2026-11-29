# 12 — System 1 Decision Engine: segnali → BUY / SELL / HOLD

**Data:** 29 novembre 2026  
**Stato:** EXPERIMENT / paper only. Non abilita ordini reali.  
**Contesto:** System 1 = modelli decisionali rapidi e specializzati, non JEPA: quelli discussi per routing erano `Decision-2.0-Kai-0.6B`, `Vela` di vLLM Semantic Router e `LiteLLM /v1/systemone`.

## Obiettivo

Costruire un *decision layer* intermedio fra modelli di mercato (`Kronos`, `Chronos-2`, `JEPA MarketStateEngine`, **News Intelligence Engine**, indicatori, costi e stato del portafoglio) e la generazione di una `TradeProposal`. È un problema diverso dal *prevedere il prezzo*: decidere se cambiare la **posizione corrente**, considerando alternative e costo di non agire.

La pipeline è:

```mermaid
flowchart TD
  A[TSFM + JEPA + validated news features + signals + portfolio] --> B[Point-in-time SignalSnapshot]
  B --> C[Action Mask: position and session state]
  C --> D[System 1 / Baseline classifier]
  D -->|clear admissible candidate| E[Typed TradeProposal]
  D -->|uncertain/disagreement| F[System 2 Qwen critic or ABSTAIN]
  F --> E
  E --> R[Independent deterministic Risk Engine]
  R --> X[Execution adapter paper]
```

Il modello **non** decide la dimensione finale dell'ordine né può derogare a policy, cash e risk budget.

## Semantica delle azioni

Le azioni sono **stato-dipendenti**, non semplicemente etichette di sentiment:

| Stato portafoglio | Azioni candidate | Significato |
|---|---|---|
| `FLAT` | `BUY`, `HOLD` | Entrare long (entro cap) oppure restare cash |
| `LONG` | `SELL`, `HOLD` | Ridurre/chiudere posizione oppure mantenerla |
| `PENDING_ORDER`, `RISK_LOCKED`, `STALE_DATA` | `HOLD` o processo di emergenza separato | Non creare nuovo intent speculativo |
| Altro / unknown | `HOLD` + alert | Fail-safe |

**SELL non significa short** nell'MVP. La selezione di azione e il *sizing* sono separati. Un eventuale `CANCEL` o protective exit usa un percorso operativo dedicato, non l'etichetta SELL generica. `HOLD` significa **nessun ordine**, non chiudere ogni posizione.

## Input e output

`DecisionSnapshot` *immutabile*, con:
- `instrument_id`, `as_of_utc`, `available_at`, `data_snapshot_id`, `portfolio_state`, `cash_eur`, `current_exposure`, `pending_orders`;
- `features`: trend, SMA200 gap, momentum 3m/6m, volatilità, ATR/spread, costi stimati e soglie;
- `forecasts`: Kronos/Chronos-2, rendimenti ai 5/10/20 giorni e quantili realmente supportati;
- `market_state`: embedding JEPA *via ref*, regime/volatility probe, OOD flag e versi/capacità di valutazione;
- `news_features`: relevance/novelty/sentiment/event counts e source quality **solo** da snapshot news point-in-time con `available_at <= signal_as_of`; fonti non disponibili esplicitamente marcate `MISSING`, non imputate come sentiment neutro;
- `global_risk_features`: conflitti osservati/previsti, eventi meteorologici/disastri, crisi alimentari, indicatori marittimi e policy sanctions **solo** se temporalmente disponibili e legati ad esposizioni dell'asset; gli indicatori umanitari non sono automaticamente segnali direzionali; vedi [Global Risk Intelligence](./14-global-risk-intelligence.md).
- `policy_context`: valid actions mask, max allowed exposure, ledger/broker reconciliation freshness (recheck in Risk Engine obbligatorio).

`DecisionRecord`: `strategy_id`, `model_id`, `model_version`, `prompt_version`, `as_of_utc`, `snapshot_id`, `action in BUY/SELL/HOLD`, `raw_model_probabilities`, `calibration_version`, `abstained`, `escalated`, `reason_codes`, `created_at`.

*Probabilità System One* rappresentano la distribuzione delle opzioni **secondo il modello**, **non** probabilità calibrate di profitto/rendimento. Non applicare soglie numeriche arbitrarie come `0.8 = 80% di operazioni vincenti`.

## Tecnologie in confronto

| Candidato | Funzione | Motivo / limite |
|---|---|---|
| **Regole deterministiche**: SMA200 + costi + hysteresis | Baseline P0 | Explainable, riproducibile, spesso più difficile da battere del previsto |
| **Ridge/logistic/XGBoost/LightGBM** | Classificatore supervisionato su feature strutturate | La baseline ML principale, soglie calibrabili; richiede labeling robusto e data sufficiente |
| **Decision-2.0-Kai-0.6B** | `choice` zero-shot su *testo sintetico* dello snapshot | Repo https://huggingface.co/vllm-sr/Decision-2.0-Kai-0.6B ; ~0.6B, CPU possibile, minimo di catalogo 4 GiB; **non addestrato per alpha finanziario** |
| **Vela 3.0/3.1** | Router/selector rapido per scelta del caso e supervisione | Ottimizzato per segnali del router; non assumere qualità finanziaria; varianti e memoria da misurare |
| **System 2 Qwen su vLLM** | Analisi approfondita del conflitto tra segnali | Più costoso, meno verificabile: non ha privilegio di scavalcare Risk o costi |
| **Lettura da JEPA** | Input di stato, non un modello BUY/SELL/HOLD pre-validato | Più utile per regime/rischio che per direzione, secondo studi ICML 2026 |

API System One: https://vllm-sr.ai/docs/system-one/use/api/ ; supporto modelli: https://vllm-sr.ai/docs/model-runtime/supported-models/overview/ ; LiteLLM: https://docs.litellm.ai/docs/decisions ; guida Decision Kai: https://vllm-sr.ai/docs/model-runtime/supported-models/decision-2/kai-0-6b/ .

### Esempio concettuale di richiesta (solo simulator)

```json
{
  "model": "vllm-sr/Decision-2.0-Kai-0.6B",
  "state": {
    "request": "Interpreta esclusivamente i segnali quantitativi disponibili alla data indicata; non assumere dati mancanti o notizie future. Strumento long-only.",
    "context": "portfolio=FLAT; sma200_gap=+1.9%; forecast_p50_10sessions=+1.0%; p10=-3.0%; regime=HIGH_VOL; estimated_roundtrip_cost=0.25%; dataset=example-only"
  },
  "questions": {
    "action": {
      "type": "choice",
      "instructions": "Seleziona la più prudente fra le azioni ammissibili per lo stato FLAT. HOLD è appropriato quando il vantaggio rispetto ai costi e al rischio non è convincente.",
      "criteria": {
        "BUY": "Aprire una nuova posizione long solo con dati coerenti e vantaggio netto robusto.",
        "HOLD": "Restare liquidità: non aprire posizioni se segnali contraddittori o benefici insufficienti."
      }
    }
  }
}
```

**Non aggiungere SELL fra le opzioni quando il portafoglio è FLAT.** Validare input e output, evitare decisioni da testo libero non strutturato. Il valore della risposta in questo esempio è ipotetico e non giustifica un ordine.

**News sentiment non è un ordine:** positiva/negativa è polarità testuale, non rendimento atteso. Includere il percorso **quant-only** come alternativa indipendente, non bloccarlo se il feed news è temporaneamente indisponibile. Per le strategie che dipendono da news incomplete il default è `HOLD`. Vedi [News Intelligence](./13-news-intelligence-e-sentiment.md).

## Policy per escalation e astensione

- **Default = HOLD** se score non calibrato, dati incoerenti, richiesta malformata, OOD elevato, indisponibilità o timeout del modello.
- Il System 1 può produrre una proposta **solo se** l'azione è permessa dall'azione mask; un conflitto fra `QuantSignal`, JEPA e TSFM può aprire `System2Review`, non abilitare l'ordine.
- Il System 2 può proporre `HOLD` o chiarire un dossier, ma non modificare vincoli. Se gli esiti sono divergenti o la probabilità non è affidabile, **astenersi**.
- Threshold e temperature/procedure di calibrazione devono essere selezionati su validation set e congelati prima di ogni forward test.
- Per bassa frequenza settimanale, la velocità di System 1 è utile per contenere costo/consumo, ma **non** un vantaggio economico di per sé: il tempo di risposta non è il collo di bottiglia delle operazioni.

## Labeling e benchmark

Evitare un'etichetta `BUY` se l'ETF sale il giorno dopo e `SELL` altrimenti: incoraggia churn e non considera posizione, volatilità e frizioni. Usare:

1. **Meta-labeling** su eventi prodotti da SMA/momentum: `TAKE` / `SKIP`, con risultato netto e orizzonte predefinito.
2. **Triple barrier** come esperimento di costruzione label (profit-take, stop-loss, time limit), con attenzione a bias per barrate OHLC in cui si toccano entrambe le soglie.
3. **Expected utility** / cost-sensitive policy rispetto a HOLD: commissioni, slippage, rischio, posizione attuale e cash drag.
4. **Purged walk-forward / embargo** se etichette e segnali hanno finestre future sovrapposte; prove realmente out-of-sample, non random train/test split.
5. Confronto `Rules`, `Ridge`, `XGBoost`, `System1`, `System1+System2` su date, dati e costi identici; esperimenti paper shadow.

Metriche: rendimento netto, max drawdown, Sharpe/Calmar con limiti campionari, trade count, turnover, profit per trade e costi, decision agreement con baseline, percentuale HOLD, falsi ingressi, missed opportunities, calibrazione, probabilità di escalation, latenza/peak RAM/consumo.

**Gate fondamentale:** il System 1 non entra nei segnali operativi se non dimostra *valore incrementale* contro baseline regole e XGBoost/Ridge sui dati indipendenti. Nessuna prova del genere esiste ancora per Tantalo.

## Deployment AGX Thor

Primo test: Decision-2.0-Kai CPU/aarch64; documento del runtime indica `~0.2 s` per due domande su 16 core CPU **di riferimento**, non un benchmark Thor. La documentazione include CPU e GPU NVIDIA, ma non certifica la configurazione JetPack Thor specifica: verificarla nel POC. Se il modello CPU interferisce con il broker o il Risk Engine, usare CPU limits / scheduling e isolamento di cgroup; il rischio ha priorità su inferenza. Confrontare anche il costo di non tenere un altro grande LLM residente.

## Roadmap e acceptance

- **D1/P1**: implementare schema `DecisionSnapshot` e action mask basata su posizione/pending orders.
- **D2/P1**: policy deterministica BUY/SELL/HOLD e meta-labeling con test anti-leakage.
- **D3/P2**: adapter `SystemOneDecisionModel` per Decision-2.0-Kai, vLLM Semantic Router/LiteLLM; primo benchmark CPU ARM64 Thor.
- **D4/P2**: confrontare regole, XGBoost, System 1 e System 1+System 2 in Strategy Arena.
- **D5/P2**: aggiungere a Grafana Decision Intelligence: matrici azioni, coverage HOLD, threshold/calibration, decision quality, ragioni e incidenti.
- **D6/DEFERRED**: qualunque promozione oltre paper subordinata a `spec/06-simulazione-e-valutazione.md` e al Risk Engine.

- [ ] `FLAT` non genera `SELL`; `LONG` non apre posizioni short.
- [ ] Stale/invalid/timeout/unknown => `HOLD` e alert, non ordine.
- [ ] Nessun modello modifica o bypassa Risk policy/ledger; i candidati senza permission non possono inviare ordini.
- [ ] Zero duplicati dopo retry, riavvio, duplicate MQTT e Postgres event.
- [ ] Decisioni e snapshot sono append-only e disponibili in Grafana con versione e timestamp.
- [ ] Confronto accettato anche se il risultato indica **NO-GO** per System 1.

## Fonti metodologiche

- System One typed choice: https://vllm-sr.ai/docs/system-one/use/api/
- Decision-2.0-Kai model card: https://vllm-sr.ai/docs/model-runtime/supported-models/decision-2/kai-0-6b/
- Meta-labeling / triple barrier su mercati: https://link.springer.com/article/10.1186/s40854-025-00866-w
- Studio su astensione in ML finanziario: https://livrepository.liverpool.ac.uk/3182263/1/201282530_Jun2024.pdf
