# 06 — Backtesting, paper trading e criteri economici

## Principi scientifici

1. Pipeline *point-in-time*: nessun valore, news, revisione di dataset o prezzo noto solo nel futuro può influenzare la decisione a `t`.
2. Dataset e trasformazioni versionati con hash; campione iniziale/documentazione delle fonti, corporate actions, calendari e FX.
3. Commissioni di broker, exchange fees, spread bid/ask, slippage, possibilità di mancati fill e ordini limit con scadenza.
4. Fills **alla seduta successiva** per segnali derivati dalla chiusura del venerdì, o al primo tick realmente disponibile dopo il segnale.
5. Quote intere e saldo reale del simulatore, non capitale virtuale illimitato offerto dal broker paper.
6. Nessun tuning sul test finale; congelare modelli/parametri/prompts/policy e registrare esattamente quando sono stati scelti.
7. Confronti *paired* con stessi periodi, dati, universo, budget (ledger separato), regime di rischio e costi per tutte le varianti.
8. Risultati sfavorevoli sono risultati validi da conservare.

## Dataset

Per VWCE (lanciato nel 2019) possiamo **proporre**, in base a dati effettivamente ottenibili e puliti:

- `2019–2022`: sviluppo;
- `2023–2024`: validazione;
- `2025–2026-10`: test finale storico congelato;
- dopo il cutoff: test prospettico su dati mai osservati.

La storia è corta per inferenze affidabili su molti regimi. Aggiungere ETF o indici con storie più lunghe solo in una valutazione *separata*, etichettando esplicitamente le differenze di tradabilità, costi e corporate actions. Per TSFM la presenza di dati nel pretraining pubblico può contaminare anche uno split apparentemente corretto; ciò riduce il peso probatorio del backtest.

## Strategy Arena

Portafogli virtuali **separati** da 10.000 EUR ciascuno, eseguiti con lo stesso feed e gli stessi costi, con 4 classi minime:

1. Cash / Buy & Hold ETF / static 60/40 (benchmark).
2. SMA200 e momentum deterministici.
3. Quant + Kronos o Chronos-2.
4. Quant + TSFM + agenti LLM e Critic.

La selezione delle varianti finali è fissata prima del forward test, non cambiata continuamente in risposta ai risultati del medesimo periodo. Eventuali strategie aggiuntive entrano come **nuovi challenger** con data di partenza propria, non vengono retroattivamente “promosse” a vincitrici.

## Metriche di valutazione

| Dominio | Metriche |
|---|---|
| Rendimento | NAV/equity curve, P&L realizzato e mark-to-market, CAGR (su periodo adeguato), rendimenti netti di costi |
| Rischio | Maximum drawdown, volatilità, Sharpe/Sortino/Calmar con limiti di campione, worst month, exposure |
| Trading | Turnover, numero operazioni, commissioni, spread e slippage realizzati/stimati, fill ratio |
| Forecast | Accuracy direzionale, MAE/quantile loss, calibration/coverage, bias, drift, sample count |
| Qualità operativa | Rate di reconciliation, dup orders, data freshness, freeze events, uptime, incident response |
| Benchmark | Excess return, tracking error, downside risk, incremental value delle feature AI |

**No scorciatoie**: una win rate alta non prova profittabilità, la migliore strategia in backtest non vince necessariamente in live, il numero di osservazioni indipendenti è spesso inferiore al numero di previsioni sovrapposte.

## Test di stress

- Episodi storici di caduta, gap di prezzo, mercati laterali, spike volatilità e spread.
- Slippage/commissioni x2 e x3, quote stale, assenza di liquidità, limiti di size, multiple partial fills.
- Kill del processo strategia, LLM timeout, Risk Engine crash, DB timeout, disco pieno, broker disconnected, order ack lost.
- Riavvio con ordine già inviato ma evento locale mancante; riconciliazione corretta e nessuna duplicazione.
- Prompt injection in notizie; tool/model error, schema output invalido, forecast NaN e date impossibili.

## Paper trading prospettico

- Ledger interno rigorosamente limitato a **10.000 EUR** anche se il conto paper IBKR mette a disposizione importi diversi.
- Registrare snapshot, proposte e decisioni **prima** dell'esito del trade.
- Valutazione iniziale di stabilità dopo almeno 90 sedute; per giudicare una strategia settimanale richiedere **6–12 mesi** o più, soprattutto se pochi ordini.
- Le 90 sedute non certificano la profittabilità, ma misurano affidabilità operativa.

## Gate all'attivazione reale

**GO** solo se: assenza di incidenti critici non risolti, riconciliazione e idempotenza dimostrate, performance netta ragionevole fuori campione e prospettica, stress test non catastrofici, costi realistici, vantaggio quantificabile rispetto al benchmark, disponibilità dell'utente a sopportare l'intera perdita possibile, verifica fiscale/legale, approvazione umana esplicita. **NO-GO** altrimenti.

Se autorizzato in una *fase futura*: iniziare con capitale limitato (ad esempio 1.000 EUR), poi 3.000 EUR, fino a massimo 10.000 EUR solo dopo rivalutazioni documentate; importi indicativi, mai automatizzati. Nessuna garanzia che la performance paper trasferisca al reale.
