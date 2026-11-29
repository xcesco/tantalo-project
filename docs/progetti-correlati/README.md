# Progetti correlati a Tantalo

> Revisione: 29 novembre 2026. **Questa rassegna non documenta alcun sistema capace di garantire profitti continuativi.** Un risultato positivo nel paper trading o in un backtest non è un track record reale pluriennale. Tutte le percentuali riportate sono attribuite alle fonti, non convalidate autonomamente.

## Indice

- [Casi studio e risultati](./casi-studio.md): esperimenti proficui, controversi e negativi.
- [Framework open source](./framework-open-source.md): componenti riutilizzabili e architetture.
- [Modelli e ricerca sul forecasting](./forecasting.md): Kronos, Chronos-2, TimesFM, Moirai e baseline.
- [JEPA e stati latenti di mercato](./jepa-e-stati-di-mercato.md): TS-JEPA, ICML 2026, MC-JEPA, Fin-JEPA, limiti empirici e schema sperimentale.
- [Fonti di notizie finanziarie e macroeconomiche](./fonti-notizie-finanziarie.md): BCE, Fed, GDELT, Eurostat, FRED, Alpha Vantage, IBKR, SEC e licenze.
- [Fonti globali di geopolitica e crisi](./fonti-crisi-globali-geopolitica.md): guerre (ACLED/UCDP), conflitti previsti (VIEWS), carestie (FEWS NET/IPC), emergenze (GDACS/ReliefWeb/HDX), PortWatch, INFORM.
- [Dashboard Grafana](./dashboard-grafana.md): riferimenti per osservabilità e monitoraggio.

## Classificazione delle evidenze

| Livello | Prova | Limiti |
|---|---|---|
| A | Trading con capitale reale, ordini e risultati verificabili | Brevità e rischio possono comunque rendere irripetibili i risultati |
| B | Paper trading prospettico su dati live | Esecuzione, spread e slippage possono non corrispondere al reale |
| C | Backtest con costi e rigorosa separazione temporale | Non prova il comportamento futuro; possibili contaminazioni |
| D | Codice/prototipo/documentazione | Non è evidenza di profittabilità |

**Non confrontare percentuali di rendimento senza normalizzare orizzonte, benchmark, commissioni, rischio, leva, capitale e regime di mercato.**

Il progetto Tantalo esistente in `xcesco/tantalo-project` ha già crawler, InfluxDB, Grafana, Mosquitto e sperimentazioni crypto/CCXT. Le prove Kafka storiche sono state eliminate dal repository. La proposta 2026 in [`../../spec/`](../../spec/) è una possibile evoluzione e non sostituisce retroattivamente quanto già presente.
