# 01 — Obiettivi e perimetro MVP

## Obiettivo di prodotto

Tantalo è un laboratorio autonomo di trading quantitativo e agentico che: acquisisce dati; genera segnali; valida ordini tramite risk policy indipendente; simula esecuzioni realistiche; misura rendimento, rischio e affidabilità; registra ogni motivazione e decisione; presenta i risultati in Grafana. Il sistema può scegliere **HOLD/CASH**. Non ha un target di profitto garantito.

### Due gate distinti

1. **Affidabilità operativa:** nessuna evasione delle policy, ledger riconciliato, errori gestiti, incidenti visibili.
2. **Validità economica:** almeno una strategia mostra valore netto, riproducibile, prospettico e confrontabile con baseline semplici in condizioni adeguate di mercato.

Passare il primo non implica il secondo.

## Risorse e vincoli

- Host target: **Jetson AGX Thor**, Linux ARM64 / JetPack 7, GPU Blackwell, 128 GB di memoria unificata; possibile concorrenza con vLLM e TSFM.
- Conto **virtuale** per il sistema operativo e conti ombra indipendenti da 10.000 EUR per Strategy Arena.
- Capitale reale **iniziale = zero**. Massimo di 10.000 EUR considerato in un futuro e progressivo rilascio, mai impegnato automaticamente.
- Operatività bassa frequenza: segnali settimanali, trading prevalentemente ETF liquidi; nessuno scalping, HFT o millisecond trading.
- Nessuna leva, CFD, opzione, future, vendita allo scoperto o perpetual nell'MVP.
- Una posizione ETF azionaria + liquidità, poi eventualmente ETF difensivi e un piccolo universo multi-ETF.
- Rendimento *netto* da costi e, separatamente, valutazione del netto fiscale in funzione dell'intermediario e regime italiano.
- Senza accesso alla rete o broker: bloccare ingressi; continuare audit locale e ripristino controllato.

## Mercato e selezione strumenti

- **Candidato**: VWCE (Vanguard FTSE All-World UCITS ETF Acc), ISIN IE00BK5BQT80, ma da verificare KID/PRIIPs, quotazione su mercato europeo, contratto broker, liquidità, lotti e spread.
- Non assumere che due ticker su sedi diverse rappresentino contratti intercambiabili. Contratto normalizzato = ISIN + borsa + valuta + currency conversion + identificativo broker.
- Evitare cambi di divisa inutili; quotazione in EUR non significa assenza di esposizione valutaria del sottostante.
- Universi più ampi e azioni singole **DEFERRED** per limitare degrees of freedom e rischio di overfitting.

## Trade-off capitale/costi

A 1.000 EUR la tariffa minima pesa molto sulle operazioni piccole; a 10.000 EUR, con posizione teorica massima del 60% (=6.000 EUR), le commissioni minime sono meno dominanti. Verificare sempre il tariffario effettivo IBKR per **exchange, piano tariffario, instradamento, commissioni di borsa e valuta**; nessun costo fisso hard-coded come dato universale.

Confrontare rendimento del portafoglio **intero** e non soltanto rendimento della parte investita. Riportare cash drag, costi del broker e dell'inferenza, tassazione separata e costo dell'hardware (come costo di ricerca, non necessariamente operativo marginale).

## Success metrics

- Saper ricostruire qualunque decisione senza interrogare di nuovo il modello.
- Stesse proposte quantitative dati snapshot e versioni identiche.
- Nessun ordine reale senza approvazione esplicita di una *nuova fase* (non basta cambiare una variabile `.env`).
- Evidenza che l'aggiunta degli agenti/TSFM migliora il risultato netto corretto per il rischio oppure **conclusione negativa documentata**.
