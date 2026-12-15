# Quantum Eyes on Silicon

A hybrid quantum-classical classifier for semiconductor wafer defects, trained on the WM-811K
wafer map dataset and compared with classical models on the same inputs. It has a 3D web
interface and a web API, and both take your own wafer maps as input.

**Live site:** https://quantum-eyes-on-silicon.vercel.app · **Web API:** https://quantum-eyes-on-silicon.vercel.app/api/predict

It answers two questions about a wafer:

1. **Detection:** is the wafer normal or defective?
2. **Determination:** which of eight defect types does it have?
   (Center, Donut, Edge-Loc, Edge-Ring, Loc, Near-full, Random, Scratch)

The quantum circuit runs on a simulator, not on quantum hardware.

## Results

Averaged over 3 runs, each with a different split by production lot. Test wafers come from
lots that were never seen in training. The score is macro F1, where 1.0 is perfect. Every model
except the last row sees the same 8 inputs as the quantum circuit.

| Model | Detection | Determination | Trainable parameters |
|---|---|---|---|
| Logistic regression | 0.889 ± 0.002 | 0.785 ± 0.011 | |
| SVM (RBF kernel) | **0.917 ± 0.003** | **0.843 ± 0.012** | |
| Random forest | 0.914 ± 0.004 | 0.828 ± 0.011 | |
| Small neural net | 0.913 ± 0.003 | 0.802 ± 0.012 | 112 / 161 |
| **Quantum circuit, 8 qubits** | **0.917 ± 0.003** | 0.763 ± 0.029 | 114 / 168 |
| Random forest on all 28 features | 0.944 ± 0.002 | 0.879 ± 0.010 | |

- **Detection:** the quantum circuit ties the best classical model. It finds 81% of defective
  wafers, and 91% of its alarms are real defects.
- **Determination:** the quantum circuit scores lowest. Its weakest class is Loc, which it
  recognises 59% of the time, against 70% for the SVM.
- **Inputs matter more than the model:** every model does better with all 28 features than with
  the 8 that fit on the qubits.
- **Training cost:** about 8 minutes per quantum run on a laptop CPU, against seconds for the classical models.

## How it works

1. `src/wafer/data.py` reads the raw dataset with a loader that blocks code execution.
2. `src/wafer/features.py` turns each wafer map into 28 numbers describing failure rate,
   position and shape.
3. `src/wafer/tasks.py` splits wafers 60/20/20 into training, validation and test sets.
   Wafers from one production lot always stay in the same set.
4. The features are scaled and compressed to 8 values, one rotation angle per qubit.
5. `src/wafer/quantum.py` encodes those angles into 8 qubits, applies three trainable
   entangling layers, and turns the measurements into class scores.
6. A wafer is first checked for any defect. Only a defective wafer goes on to the defect-type circuit.

## Give the model your own wafer

A wafer map is a grid with **0 for no die, 1 for a passing die and 2 for a failing die**.
For example, as CSV:

```
0,1,1,1,0
1,1,2,1,1
1,2,2,2,1
1,1,2,1,1
0,1,1,1,0
```

There are three ways to use it. All three run the same trained model and give the same answer.

**1. The website.** Open the **Your wafer** tab. Paint failing dies, start from a pattern,
or upload a CSV, text or JSON file. The verdict and defect type update as you draw, and the
3D view shows your wafer going through the circuit.

**2. The web API.** Send the map as JSON, as one string per row
or as lists of numbers:

```bash
curl -X POST https://quantum-eyes-on-silicon.vercel.app/api/predict \
  -H "Content-Type: application/json" \
  -d '{"map": ["0111110", "1122111", "1222211", "1122111", "0111110"]}'
```

The answer is JSON. This one is for `examples/center_wafer.csv`, rounded:

```json
{
  "verdict": "defect",
  "defect_probability": 0.996,
  "alarm_threshold": 0.73,
  "defect_type": "Center",
  "defect_type_probabilities": {
    "Center": 0.972, "Donut": 0.008, "Edge-Loc": 0.002, "Edge-Ring": 0.000,
    "Loc": 0.011, "Near-full": 0.000, "Random": 0.006, "Scratch": 0.000
  },
  "wafer_size": [25, 27]
}
```

A GET request to the same address returns these instructions. CSV text in the request body also works.

**3. Python, on your computer:**

```powershell
.venv\Scripts\python scripts\predict.py examples\center_wafer.csv
```

`examples/center_wafer.csv` is a real test wafer that the model classifies correctly.
`examples/scratch_wafer_missed.csv` is a real scratch that it misses: faint scratches are its weakest case.

## Host it on Vercel

The project is live at https://quantum-eyes-on-silicon.vercel.app. The site is static files
in `ui/`, and the API is one Node function in `api/`. The quantum
circuit is small enough to simulate in JavaScript, so no Python runs on Vercel.

To deploy your own copy:

1. Sign in at https://vercel.com with your GitHub account.
2. Choose **Add New → Project** and import this repository.
3. Leave every setting as it is: `vercel.json` already sets them. Click **Deploy**.

Or from a terminal, in the project folder:

```powershell
npx vercel          # sign in when asked, accept the defaults
npx vercel --prod
```

## Run locally

Setup (Windows, Python 3.13):

```powershell
py -3.13 -m venv .venv
.venv\Scripts\pip install -r requirements.txt
$env:PYTHONPATH = "src;scripts"
```

Download http://mirlab.org/dataSet/public/MIR-WM811K.zip and extract it into
`data/raw/extracted`. Allow about 6 GB of disk space.

```powershell
.venv\Scripts\python -m pytest                  # Python tests
.venv\Scripts\python scripts\prepare_data.py    # extract features, about 2 minutes
.venv\Scripts\python scripts\train_compare.py   # train and compare all models, about 45 minutes
.venv\Scripts\python scripts\export_ui.py       # write the model and demo wafers for the site
.venv\Scripts\python scripts\serve_ui.py        # open the site at http://127.0.0.1:8000
npm test                                        # JavaScript pipeline and API vs Python
```

Use `serve_ui.py` rather than `python -m http.server`, which can stall on large files on Windows.

## Project layout

| Path | Contents |
|---|---|
| `src/wafer/` | Data loading, features, splits and the quantum model |
| `scripts/` | Data preparation, training, export, prediction and the local server |
| `models/wafer_qml.json` | The trained model used by the site, the API and `predict.py` |
| `ui/` | The 3D interface, with JavaScript versions of the features and the circuit |
| `api/predict.js` | The Vercel web API |
| `results/` | Scores, training log and trained weights |
| `tests/` | Python tests, and checks that JavaScript matches Python |

Three.js is included under its MIT licence in `ui/vendor`.

## Dataset citation

The dataset licence requires both citations:

- Ming-Ju Wu, Jyh-Shing Roger Jang, and Jui-Long Chen, "Wafer Map Failure Pattern Recognition
  and Similarity Ranking for Large-Scale Data Sets," IEEE Transactions on Semiconductor
  Manufacturing, vol. 28, no. 1, pp. 1-12, Feb. 2015, doi: 10.1109/TSM.2014.2364237.
- MIR-WM811K: Dataset for wafer map failure pattern recognition, 2015,
  http://mirlab.org/dataset/public/
