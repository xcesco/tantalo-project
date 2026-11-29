# 03 — Mercati e strategie quantitative

## Universo di ricerca

**MVP:** un ETF azionario UCITS ad accumulazione, liquido, negoziato in EUR, con possibilità di restare in cash. Candidate iniziale: VWCE. Confrontare mercato di quotazione, IBKR contract ID, spread, costo minimo, corporate actions e lotti; non fissare lo strumento senza verifiche.

**Fasi successive:** 2–5 ETF diversificati (azionario globale, obbligazionario di qualità, monetario) e eventualmente azioni singole. Non introdurre 20 asset contemporaneamente: ogni nuovo strumento crea nuove opportunità di tuning.

## Strategia 0 — Baseline

- **Cash only** a rischio basso (tiene conto di eventuali interessi applicabili al saldo, se effettivamente ottenibili).
- **Buy & Hold** al 100% dell'ETF per misurare il mercato; benchmark senza vincolo di rischio, non necessariamente eseguibile sotto la policy del bot.
- **Static 60/40 ETF/cash**, con ribilanciamento a calendario e stessi vincoli di negoziazione del bot.
- **No-change** per valutare forecast.

## Strategia A — SMA200 con isteresi (candidata MVP)

Segnali **settimanali**, generati dopo che la chiusura del venerdì è disponibile:

- Calcolare SMA su **200 sedute** di mercato, non 200 giorni di calendario.
- Se **flat**, entrare quando `close > 1.01 * SMA200` e i check sono superati.
- Se investito, uscire quando `close < 0.99 * SMA200` (salvo blocchi protettivi più restrittivi).
- Se il segnale non cambia, mantenere la posizione; no churn.
- Target candidato: max **60% del NAV**, con quote intere e liquidità minima **40%**.
- Il segnale del venerdì può generare **solo un ordine nella seduta successiva**, con prezzo eseguibile e costi realistici.

La soglia 1% è un'ipotesi da congelare prima dei test; non affermare che riduce sempre il turnover. Non utilizzare il prezzo di chiusura per un fill già noto al momento della decisione.

## Strategia B — Momentum / volatility targeting

- Lookback candidati **3 e 6 mesi**; testare molto poche combinazioni per contenere multiple testing.
- Filtro di regime e massima volatilità, dimensionamento inferiore in condizioni instabili.
- Nessun obbligo di operare con segnale debole; output cash è valido.
- Confrontare il contributo di volatilità-target rispetto a momentum puro.

## Strategia C — Forecast-guided

- Usa forecast Kronos o Chronos-2 a 5/10/20 sedute; non tratta `p_up` come probabilità calibrata senza verifica.
- Opera solo se il vantaggio netto previsto, con margine prudenziale, supera commissioni, spread e slippage e se la policy consente l'ordine.
- Determinare la soglia del segnale su sviluppo/validazione, non sul test finale.
- Abilitarla come strategia shadow fino a comprovato vantaggio.

## Strategia D — Full agentic

- Strategy quantitativa + model forecast + analisi news/macro + Critic.
- L'LLM non può inventare strumenti, bypassare lo stato broker o espandere la dimensione massima; propone `target_exposure` entro cap.
- Testare ablazioni: `Quant`, `Quant+TSFM`, `Quant+LLM`, `Quant+TSFM+LLM`, mantenendo invariate policy/costi.
- Nessun online fine-tuning o autoselezione dinamica delle strategie in produzione nella v0.1.

## Controllo costi

Per ogni decisione calcolare: commissioni effettive e minime, exchange fees, spread bid-ask (al timestamp eseguibile), slippage stimato, eventuale valuta, costo opportunità del cash e costo di ri-entrata. Per 10.000 EUR e 60% di allocazione massima la posizione teorica massima è **6.000 EUR**, ma quote, liquidità e rischio possono ridurla ulteriormente.

## Condizioni di esclusione universali

Strumenti non quotati/accessibili, dati mancanti o non timestampati, prezzi non recenti, spread anomalo, mercato chiuso, asset non in allowlist, short/leverage/derivati o violazione dei limiti = **non aprire nuove posizioni**.
