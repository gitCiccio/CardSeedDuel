# CardSeedDuel – Resoconto esperimenti (26–28 novembre 2026)

Documento di riepilogo sugli esperimenti finali eseguiti: cosa è stato lanciato, dove sono salvati i risultati, come sono stati ottenuti e quali conclusioni emergono per la discussione finale.

- Riferimento del codice: branch **main**, commit **d85d477** ("correzioni").
- Nessun file del progetto è stato modificato durante questi run.

## 1. Stato in breve

- **Approccio A – DeepProbLog**: completato. 3 seed (0, 1, 2) × 3 percentuali di training (20/50/100%) = 9 run, tutti con valutazione sul test set.
- **Approccio B – Baseline neurale**: completato. 3 seed × 3 percentuali, con valutazione sul test set (run del 28/11). Esistono anche i run del 26/11 solo-validazione, identici ma senza test.
- La consegna (punto 4 "Experiments & Comparison") chiede accuracy e F1 sul test set per entrambi i modelli, confronto dei tempi di training/efficienza e ripetizione con 20/50/100% del training tenendo fissi validation e test. Tutti i numeri necessari sono disponibili e aggregati in `results/comparison/20261203T112448Z_test_d60bd8e6/`.
- **Prossimo passo**: preparazione delle slide (8–12) entro il 18 dicembre.

## 2. Dove sono i risultati

> **Attenzione**: la cartella `results/runs/` è esclusa da git, quindi chi fa solo pull del repository **non** ha i pesi e i `summary.json` grezzi dei singoli run (condivisi separatamente tramite archivio `CardSeedDuel_results_2026-11-28.zip`). Le tabelle e i grafici aggregati del confronto finale sono invece versionati in `results/comparison/20261203T112448Z_test_d60bd8e6/`.

Percorsi relativi alla root del repository:

- `results/runs/deepproblog/` – una cartella per run DeepProbLog, con `summary.json`, `best_model.pt` e `checkpoints/epoch_NNN.pt` (un checkpoint per epoca).
- `results/runs/baseline/` – una cartella per percentuale (multi-seed), con `summary.json` aggregato e sottocartelle `seed_0/`, `seed_1/`, `seed_2/` con il `summary.json` di ogni seed.
- `results/runs/logs/` – log testuali di ogni lancio.
- `results/pipeline_output/preparation/20261116T234548Z_35065d09/` – preparazione dati (`01_validation`, `02_filtering`, `03_deduplication`, `04_pairs`, `05_subsets`) usata da tutti i run.

### 2.1 Run DeepProbLog (`results/runs/deepproblog/`)

| Cartella run | Train % | Seed | Log | Note |
| :---- | :---- | :---- | :---- | :---- |
| `20261126T200616Z_p20_77510d01` | 20 | 0 | `dpl_p20_seed0.log` | |
| `20261126T205044Z_p20_570b1d5c` | 20 | 1 | `dpl_p20_seed1.log` | |
| `20261126T213439Z_p20_663f2d35` | 20 | 2 | `dpl_p20_seed2.log` | |
| `20261126T221826Z_p50_20a35e98` | 50 | 0 | `dpl_p50_seed0.log` | |
| `20261127T001002Z_p50_43fe8afa` | 50 | 1 | `dpl_p50_seed1.log` | |
| `20261127T014552Z_p50_af8700b1` | 50 | 2 | `dpl_p50_seed2.log` | |
| `20261127T031905Z_p100_74296a66` | 100 | 0 | `dpl_p100_seed0.log` + `dpl_p100_seed0_resume.log` | Interrotto dopo l'epoca 3 e ripreso dal checkpoint |
| `20261127T105559Z_p100_c3552a57` | 100 | 1 | `dpl_p100_seed1.log` | |
| `20261127T135521Z_p100_4d9d1a07` | 100 | 2 | `dpl_p100_seed2.log` | |

### 2.2 Run Baseline (`results/runs/baseline/`)

| Cartella run | Train % | Seed | Test valutato | Log |
| :---- | :---- | :---- | :---- | :---- |
| `20261128T115545Z_p20_47bfac81` | 20 | 0, 1, 2 | Sì | `baseline_test_p20.log` |
| `20261128T120700Z_p50_6a3a6851` | 50 | 0, 1, 2 | Sì | `baseline_test_p50.log` |
| `20261128T123217Z_p100_4e775754` | 100 | 0, 1, 2 | Sì | `baseline_test_p100.log` |
| `20261126T174413Z_p20_bbdab007` | 20 | 0, 1, 2 | No (solo validazione) | `baseline_valid_p20.log` |
| `20261126T175925Z_p50_8c17efb8` | 50 | 0, 1, 2 | No (solo validazione) | `baseline_valid_p50.log` |
| `20261126T183111Z_p100_0c82ba8c` | 100 | 0, 1, 2 | No (solo validazione) | `baseline_valid_p100.log` |

I run del 26/11 e del 28/11 hanno Valid Macro-F1 ed epoca migliore identici seed per seed: il training della baseline è riproducibile. Per il confronto finale usare i run del **28/11** (quelli con il test).

## 3. Procedimento

### 3.1 Dati

- Dataset Kaggle "Cards Image Dataset – Classification": tenuti solo Hearts, Clubs, Spades (esclusi Diamonds e Joker); il rank è ignorato.
- Pipeline di preparazione: validazione → filtraggio → deduplicazione (6071 immagini) → generazione coppie → sottoinsiemi di training.
- Coppie ordinate, etichettate con l'oracolo delle regole del gioco, bilanciate per esito e per combinazione di semi; split originali di Kaggle preservati.

| Split | Coppie | Uso |
| :---- | :---- | :---- |
| Train | 30 000 (10 000 per esito); sottoinsiemi 20% = 6 000, 50% = 15 000, 100% = 30 000 | Addestramento |
| Validation | 3 000, fisse | Solo per scegliere l'epoca migliore (best checkpoint) |
| Test | 3 000, fisse | Misura finale, usata una sola volta |

Il test set ha 1 000 coppie per esito e ~333 per combinazione di semi, costruite da 195 immagini della cartella test originale di Kaggle (mai viste in training), seed di generazione 44.

### 3.2 Configurazione comune

- Immagini 64×64, batch 64, learning rate 1e-3, 30 epoche, nessun early stopping, seed 0, 1, 2.
- Selezione del modello: epoca con il miglior Valid Macro-F1; quel checkpoint viene valutato sul test.
- Statistiche sui seed: media ± deviazione standard **campionaria** (n−1) sui 3 seed (convenzione del gruppo, vedi §4.1).
- Hardware: solo CPU (Intel, 8 core, 4 thread torch), Windows 11, Python 3.13, torch 2.15 CPU. Nessuna GPU.
- DeepProbLog: ExactEngine, SuitNet come predicato neurale `suit/2`, programma logico `src/card_suit_duel/logic/card_duel.pl`; 44 131 parametri allenabili.
- Baseline: rete puramente neurale sulle due immagini; 74 851 parametri allenabili.

### 3.3 Comandi usati (dalla root del repo, PowerShell)

DeepProbLog, un run per seed (`P` = 20/50/100, `S` = 0/1/2):

```powershell
.venv\Scripts\python -B scripts\train_deepproblog.py --percentage P --epochs 30 --seed S --evaluate-test *> results\runs\logs\dpl_pP_seedS.log
```

Baseline, tutti e tre i seed in un lancio:

```powershell
.venv\Scripts\python -B scripts\train_baseline.py --percentage P --epochs 30 --seeds 0 1 2 --evaluate-test *> results\runs\logs\baseline_test_pP.log
```

- Il flag `--evaluate-test` è spento di default per scelta: il test si valuta una sola volta, a configurazione bloccata. Senza il flag il campo `test` del `summary.json` è vuoto.
- L'avviso `NativeCommandError` / "PySwip could not be found" all'inizio dei log è innocuo (riguarda l'ApproximateEngine, non usato).

## 4. Risultati

### 4.1 Confronto sul test set (media ± deviazione standard campionaria su 3 seed)

| Train % | Baseline Test Macro-F1 | DeepProbLog Test Macro-F1 | Baseline Valid Macro-F1 | DeepProbLog Valid Macro-F1 |
| :---- | :---- | :---- | :---- | :---- |
| 20 | 0.6956 ± 0.0696 | **0.8607 ± 0.0082** | 0.7402 ± 0.0278 | 0.8694 ± 0.0268 |
| 50 | 0.8538 ± 0.0337 | **0.8741 ± 0.0069** | 0.8957 ± 0.0271 | 0.9109 ± 0.0100 |
| 100 | **0.8790 ± 0.0186** | 0.8728 ± 0.0174 | 0.9174 ± 0.0045 | 0.9207 ± 0.0251 |

- Test Accuracy e Test Macro-F1 coincidono alla terza cifra (test bilanciato sui tre esiti).
- **Deviazione standard – convenzione adottata: campionaria (n−1)**, da usare ovunque (tabelle, barre d'errore dei grafici, testo delle slide). Con 3 seed è la stima corretta della variabilità.
- Attenzione: i log e il `summary.json` aggregato della baseline riportano invece quella di popolazione (n), più piccola di circa il 18% (es. Valid ±0.0227 invece di ±0.0278 a p20). Lo script `scripts/compare_results.py` ricalcola tutto dai `summary.json` dei singoli seed secondo la convenzione campionaria.

### 4.2 Tempi e costo computazionale (media su 3 seed)

| Train % | Baseline training | DeepProbLog training |
| :---- | :---- | :---- |
| 20 | ~176 s (3 min) | ~1 933 s (32 min) |
| 50 | ~455 s (8 min) | ~5 241 s (87 min) |
| 100 | ~910 s (15 min) | ~9 940 s (166 min) |

Inferenza sul test: baseline ~0.46–0.50 ms per coppia; DeepProbLog ~7.1–8.3 ms per coppia (un run, p50 seed 0, ha misurato 11.9 ms, probabilmente rumore di sistema).

### 4.3 Dettaglio per seed – DeepProbLog

| Train % | Seed | Best epoch | Valid Macro-F1 | Test Acc | Test Macro-F1 | Training (s) | Acc. seme test (a meno di rotazione) |
| :---- | :---- | :---- | :---- | :---- | :---- | :---- | :---- |
| 20 | 0 | 24 | 0.8517 | 0.8513 | 0.8514 | 1955 | 0.923 |
| 20 | 1 | 22 | 0.8563 | 0.8633 | 0.8633 | 1919 | 0.928 |
| 20 | 2 | 16 | 0.9003 | 0.8673 | 0.8673 | 1925 | 0.933 |
| 50 | 0 | 22 | 0.9203 | 0.8817 | 0.8817 | 5836 | 0.938 |
| 50 | 1 | 23 | 0.9003 | 0.8727 | 0.8726 | 5011 | 0.933 |
| 50 | 2 | 20 | 0.9120 | 0.8680 | 0.8680 | 4875 | 0.928 |
| 100 | 0 | 30 | 0.8923 | 0.8913 | 0.8913 | 9861 | 0.944 |
| 100 | 1 | 23 | 0.9297 | 0.8567 | 0.8567 | 10020 | 0.923 |
| 100 | 2 | 28 | 0.9400 | 0.8703 | 0.8703 | 9938 | 0.933 |

"Acc. seme a meno di rotazione" è una diagnostica: le etichette di seme non sono mai usate per il training né per la selezione del modello.

### 4.4 Dettaglio per seed – Baseline (run del 28/11)

| Train % | Seed | Best epoch | Valid Macro-F1 | Test Acc | Test Macro-F1 | Training (s) |
| :---- | :---- | :---- | :---- | :---- | :---- | :---- |
| 20 | 0 | 28 | 0.7625 | 0.7303 | 0.7305 | 166 |
| 20 | 1 | 27 | 0.7090 | 0.6157 | 0.6155 | 176 |
| 20 | 2 | 29 | 0.7491 | 0.7417 | 0.7409 | 185 |
| 50 | 0 | 21 | 0.9187 | 0.8893 | 0.8893 | 451 |
| 50 | 1 | 28 | 0.9026 | 0.8223 | 0.8221 | 460 |
| 50 | 2 | 19 | 0.8657 | 0.8500 | 0.8501 | 453 |
| 100 | 0 | 25 | 0.9223 | 0.8647 | 0.8646 | 918 |
| 100 | 1 | 22 | 0.9164 | 0.8723 | 0.8723 | 890 |
| 100 | 2 | 28 | 0.9136 | 0.9000 | 0.8999 | 920 |

## 5. Osservazioni per la discussione

- **Pochi dati → DeepProbLog nettamente meglio**: a 20% circa +16 punti di Test Macro-F1 e molto più stabile tra i seed (dev. std 0.008 contro 0.070). Conoscendo già le regole, deve imparare solo a riconoscere il seme.
- **Più dati → il vantaggio si annulla**: a 50% DeepProbLog è ancora leggermente avanti e meno variabile; a 100% i due approcci sono equivalenti (0.879 vs 0.873, entro la variabilità).
- **Costo**: DeepProbLog è circa 10 volte più lento in training e circa 15 volte in inferenza, per la valutazione logica (inferenza esatta) di ogni query.
- **Valid vs test**: DeepProbLog non migliora sul test da 50% a 100% (~0.87) e il seed migliore in validazione non è il migliore sul test; il test ha solo 195 immagini distinte, quindi poche immagini difficili pesano molto.
- DeepProbLog p100 seed 0 ha l'epoca migliore all'ultima (30): poteva forse migliorare ancora con più epoche.

## 6. Riepilogo completamento

- [x] Condividere lo zip della cartella `results/` con il gruppo (non è nel repository).
- [x] Produrre tabella e grafici finali del confronto (`scripts/compare_results.py`, `scripts/plot_comparison.py`) in `results/comparison/20261203T112448Z_test_d60bd8e6/`.
- [x] Convenzione per la deviazione standard: campionaria (n−1).
- [ ] Preparare le slide (8–12): teoria DeepProbLog, metodi, risultati, confronto. Scadenza consegna e presentazione: **18 dicembre**.
