# Quantum machine learning for semiconductor wafer defects

A hybrid quantum-classical classifier for the WM-811K wafer map dataset, compared with
classical models trained on the same inputs. It covers two tasks:

1. **Detection:** is a wafer normal or defective?
2. **Determination:** which of eight defect types does a defective wafer have?
   (Center, Donut, Edge-Loc, Edge-Ring, Loc, Near-full, Random, Scratch)

## How it works

1. `src/wafer/data.py` reads the raw dataset with a loader that blocks code execution.
2. `src/wafer/features.py` turns each wafer map into 28 numbers describing failure rate,
   position and shape.
3. `src/wafer/tasks.py` splits wafers 60/20/20 into training, validation and test sets.
   Wafers from one production lot always stay in the same set.
4. The features are scaled and compressed to 8 values, one per qubit.
5. `src/wafer/quantum.py` encodes those values as qubit rotations, applies three trainable
   circuit layers, and converts the measurements into class scores.

The quantum circuit runs on a simulator, not on quantum hardware.

## Setup (Windows, Python 3.13)

```powershell
py -3.13 -m venv .venv
.venv\Scripts\pip install -r requirements.txt
$env:PYTHONPATH = "src;scripts"
```

Download http://mirlab.org/dataSet/public/MIR-WM811K.zip and extract it into
`data/raw/extracted`. Allow about 6 GB of disk space.

## Run

```powershell
.venv\Scripts\python -m pytest                  # automated checks
.venv\Scripts\python scripts\prepare_data.py    # extract features, about 2 minutes
.venv\Scripts\python scripts\train_compare.py   # train and compare all models
```

Scores are written to `results/comparison.json`.

## 3D interface

The `ui` folder holds a 3D inspector built with Three.js. It shows a real test wafer as a
3D die map, sends its 8 encoded values through the trained circuit, and draws each qubit's
state as an arrow in a Bloch sphere. The circuit is simulated in the browser with the trained
weights, and the page checks its answer against PennyLane's. A second view compares every
model's scores.

```powershell
.venv\Scripts\python scripts\export_ui.py    # after training: export wafers and weights
.venv\Scripts\python scripts\serve_ui.py     # opens http://127.0.0.1:8000
node tests\check_ui_simulator.mjs              # browser simulator vs PennyLane
```

Use `serve_ui.py` rather than `python -m http.server`, which can stall on large files on Windows.
Three.js is included under its MIT licence in `ui/vendor`.

## Dataset citation

The dataset licence requires both citations:

- Ming-Ju Wu, Jyh-Shing Roger Jang, and Jui-Long Chen, "Wafer Map Failure Pattern Recognition
  and Similarity Ranking for Large-Scale Data Sets," IEEE Transactions on Semiconductor
  Manufacturing, vol. 28, no. 1, pp. 1-12, Feb. 2015, doi: 10.1109/TSM.2014.2364237.
- MIR-WM811K: Dataset for wafer map failure pattern recognition, 2015,
  http://mirlab.org/dataset/public/
