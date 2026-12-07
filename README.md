# CardSeedDuel — Card Suit Game con DeepProbLog

Progetto di **Foundations of Neurosymbolic AI** (A.A. 2026/2027).  
**Gruppo:** Cozza Simone, Foti Sofia, Gligora Ernesto, Tartaglia Francesco.  
**Traccia ufficiale:** [docs/CardSeedDuelAssignment_DeepProbLog.pdf](docs/CardSeedDuelAssignment_DeepProbLog.pdf)

---

## 1. Obiettivo e Regole del Gioco

Date due immagini di carte da gioco $(I_1, I_2)$, il sistema deve predire l'esito del duello tra **3 classi** (`p1_win`, `p2_win`, `draw`) basandosi **solo sul seme** (ignorando il rango):

- **Hearts > Clubs > Spades > Hearts** (dominanza ciclica)
- Semi uguali $\implies$ **Draw**
- Esclusi `Diamonds` e `Joker`

Il progetto confronta due approcci addestrati con la stessa supervisione (solo l'esito finale `(I1, I2, outcome)`, mai l'etichetta del singolo seme) su **20%**, **50%** e **100%** delle coppie di training, mantenendo `valid` e `test` invariati:

1. **Approccio A — DeepProbLog (Neuro-Simbolico):** una CNN `SuitNet` (`44.131` parametri) predice la distribuzione `Softmax` sui 3 semi per ciascuna immagine; il predicato neurale `suit/2` alimenta le regole esatte in [src/card_suit_duel/logic/card_duel.pl](src/card_suit_duel/logic/card_duel.pl) tramite `ExactEngine` (compilazione SDD).
2. **Approccio B — Baseline Neurale (End-to-End):** una rete siamese `BaselineDuelNet` (`74.851` parametri) condivide lo stesso `CardEncoder` visivo di A sui due rami, concatena le feature `[x1, x2]` (`512` dim.) e predice direttamente i 3 esiti con `CrossEntropyLoss`.

Entrambi gli approcci condividono identico preprocessing (`64×64`), `CardTensorCache` pre-caricata in RAM fuori dai tempi di training e stesse metriche di valutazione.

---

## 2. Dataset e Pipeline di Preparazione

Fonte: [Cards Image Dataset - Classification (Kaggle)](https://www.kaggle.com/datasets/gpiosenka/cards-image-datasetclassification), collocato in `data/raw/` (`8.154` immagini valide, scartata la riga mancante `train/ace of clubs/output` presente in `cards.csv`).

La pipeline riproducibile (`configs/preparation.json`) esegue in sequenza:

1. **Validazione** dei percorsi e dei metadati;
2. **Filtraggio** dei soli 3 semi ammessi (`6.072` carte);
3. **Deduplicazione esatta** (`6.071` carte uniche, 0 duplicati cross-split);
4. **Generazione coppie** bilanciate per esito e combinazione di semi (`30.000` train, `3.000` valid, `3.000` test);
5. **Sottoinsiemi annidati** di training (`seed=123`): **20%** (`6.000`), **50%** (`15.000`), **100%** (`30.000`).

L'output canonico utilizzato di default dagli script di training si trova in `results/pipeline_output/preparation/20261116T234548Z_35065d09/`.

---

## 3. Struttura della Repository

```text
CardSeedDuel/
|-- README.md
|-- pyproject.toml                       # Dipendenze e extra opzionali (neural, neurosymbolic, plots)
|-- requirements.txt                     # Installazione editable del package locale
|-- configs/
|   |-- preparation.json                 # Configurazione riproducibile preparazione dataset
|   `-- duplicate_review_decisions.json  # Decisioni di revisione duplicati
|-- data/
|   `-- raw/                             # Dataset originale (train/, valid/, test/, cards.csv)
|-- src/card_suit_duel/
|   |-- data/                            # Validazione, filtro, deduplicazione, pair loader, preprocessing
|   |-- game/oracle.py                   # Oracolo deterministico delle regole del duello
|   |-- logic/card_duel.pl               # Programma ProbLog (suit/2, beats/2, outcome/3, duel/3)
|   `-- models/                          # CardEncoder, SuitNet, BaselineDuelNet, trainer A/B, metriche
|-- scripts/
|   |-- prepare_dataset.py               # Esegue l'intera pipeline dati end-to-end
|   |-- train_baseline.py                # Training & valutazione Approccio B
|   |-- train_deepproblog.py             # Training & valutazione Approccio A
|   |-- compare_results.py               # Aggregazione multi-seed (media ± std campionaria n-1)
|   `-- plot_comparison.py               # Generazione grafici per le slide
|-- tests/                               # Suite di test unitari (252 test)
|-- results/
|   |-- pipeline_output/preparation/...  # CSV e manifest canonici usati dal training
|   `-- comparison/20261203T112448Z_test_d60bd8e6/  # Tabelle e grafici del confronto finale
`-- docs/
    |-- CardSeedDuelAssignment_DeepProbLog.pdf
    |-- CardSeedDuel_resoconto_esperimenti.md
    |-- DEEPPROBLOG_APPROACH_A.md
    |-- BASELINE_APPROACH_B.md
    `-- dataset_schema.md
```

---

## 4. Installazione ed Esecuzione

Richiede **Python >= 3.11**. Dalla root del repository:

```bash
# Ambiente base + pipeline dati
python -m pip install -r requirements.txt

# Extra per Baseline B (PyTorch), DeepProbLog A e grafici
python -m pip install -e ".[neurosymbolic,plots]"
```

*(Per eseguire soltanto la Baseline B e il confronto senza DeepProbLog è sufficiente `pip install -e ".[neural,plots]"`).*

### Comandi principali

```bash
# 1. Test unitari completi (252 test; i 7 test DeepProbLog vengono saltati se il pacchetto non è installato)
python -B -m unittest discover -s tests -p "test_*.py"

# 2. Rigenerazione completa degli indici e delle coppie dal dataset raw
python scripts/prepare_dataset.py --config configs/preparation.json

# 3. Training + valutazione finale Approccio B (seed 0, 1, 2 su CPU)
python -B scripts/train_baseline.py --percentage 20 --epochs 30 --seeds 0 1 2 --device cpu --evaluate-test

# 4. Training + valutazione finale Approccio A (ripetere per --seed 0, 1, 2)
python -B scripts/train_deepproblog.py --percentage 20 --epochs 30 --seed 0 --evaluate-test

# 5. Aggregazione risultati e generazione grafici
python scripts/compare_results.py
python scripts/plot_comparison.py results/comparison/<cartella_generata>
```

> **Nota sul Test Set:** in entrambi gli script di training `--evaluate-test` è disattivo di default per impedire tuning sul test set; le scelte sperimentali (`64×64`, `batch_size=64`, `lr=1e-3`, `30` epoche) sono state fissate su `valid` e il test è stato valutato una sola volta.

---

## 5. Risultati Finali sul Test Set (20% / 50% / 100%)

Configurazione comune su CPU (`30` epoche, `64×64`, `batch_size=64`, `lr=1e-3`, media ± deviazione standard campionaria $n-1$ sui seed `0, 1, 2`):

| % Train | A · DeepProbLog Test Macro-F1 | B · Baseline Test Macro-F1 | $\Delta$ Macro-F1 (A − B) | Training A / B | Inferenza A / B (ms/coppia) | Semi latenti A (rotazione) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **20%** (`6k`) | **0.8607 ± 0.0082** | 0.6956 ± 0.0696 | **+0.1650** | 1933.2 s / 175.7 s (`11.00×`) | 7.43 / 0.46 (`15.98×`) | 0.9282 ± 0.0051 |
| **50%** (`15k`) | **0.8741 ± 0.0069** | 0.8538 ± 0.0337 | **+0.0203** | 5240.6 s / 454.8 s (`11.52×`) | 8.89 / 0.48 (`18.69×`) | 0.9333 ± 0.0051 |
| **100%** (`30k`) | 0.8728 ± 0.0174 | **0.8790 ± 0.0186** | -0.0062 | 9939.7 s / 909.7 s (`10.93×`) | 7.67 / 0.49 (`15.56×`) | 0.9333 ± 0.0103 |

### Principali evidenze

- **Data efficiency e stabilità:** con il 20% dei dati DeepProbLog supera la baseline di **+16.5 punti** di Macro-F1 con varianza ~8.5× inferiore e ~41% di parametri in meno (`44k` vs `75k`).
- **Convergenza al 100% e collo di bottiglia visivo:** con tutto il dataset la baseline colma il divario; l'analisi per combinazione di semi mostra che l'errore residuo di entrambi gli approcci si concentra sui semi neri (`clubs` vs `spades`, `79–82%`), mentre `hearts_vs_hearts` sfiora il `99%`.
- **Simmetria ciclica dei semi:** conoscendo solo l'esito del duello, `SuitNet` apprende la classificazione dei semi con accuratezza `92.8%–93.3%` *a meno della rotazione ciclica* (`Hearts → Clubs → Spades → Hearts`).
- **Trade-off computazionale:** l'inferenza esatta via ProbLog/SDD comporta un costo ~11× maggiore in training e ~16× in inferenza rispetto alla rete puramente neurale.

### Grafici Principali

![Macro-F1 sul test vs dati di training](results/comparison/20261203T112448Z_test_d60bd8e6/figures/macro_f1_vs_percentage.png)

![Tempo di training (30 epoche)](results/comparison/20261203T112448Z_test_d60bd8e6/figures/training_time.png)

![Accuracy per combinazione di semi](results/comparison/20261203T112448Z_test_d60bd8e6/figures/per_suit_combination.png)

Per tabelle complete, grafici aggiuntivi (`inference_time.png`, `learning_curves_*.png`) e dettagli per seed vedere:

- [results/comparison/20261203T112448Z_test_d60bd8e6/comparison.md](results/comparison/20261203T112448Z_test_d60bd8e6/comparison.md)
- [docs/CardSeedDuel_resoconto_esperimenti.md](docs/CardSeedDuel_resoconto_esperimenti.md)
- [docs/DEEPPROBLOG_APPROACH_A.md](docs/DEEPPROBLOG_APPROACH_A.md) | [docs/BASELINE_APPROACH_B.md](docs/BASELINE_APPROACH_B.md) | [docs/dataset_schema.md](docs/dataset_schema.md)
