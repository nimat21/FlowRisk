# FlowRisk

**FlowRisk: Flow-Based Representation Learning for Health Risk Prediction under Non-Random Missingness**

Anonymous submission - WSDM 2027.

---

## 1. Installation

```bash
git clone <repo>
cd FlowRisk
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Python 3.10+ with CUDA-enabled PyTorch is recommended.  
Key dependencies: `torch==2.10.0`, `scikit-learn==1.8.0`, `numpy==2.3.5`, `pandas==3.0.0`.

---

## 2. Data Preprocessing

> **Note:** Preprocessed `.pkl` files are **not included** due to file size constraints.  
> Follow the steps below to generate them before running experiments.

### PhysioNet Challenge 2019 (Sepsis)

1. Download the dataset from https://physionet.org/content/challenge-2019/1.0.0/
2. Place the raw files under `data/Challenge2019/`.
3. Open `data/Challenge2019/preprocess_sepsis.ipynb` and run all cells.
4. The notebook saves the preprocessed `.pkl` file to `data/Challenge2019/`.

### MIMIC-III (IHM, Decompensation, Phenotyping, LOS)

Requires a PhysioNet credentialed account and a signed Data Use Agreement.

1. Download MIMIC-III from https://physionet.org/content/mimiciii/1.4/
2. Place the raw data under `data/`.
3. Open `data/MIMIC-III/preprocess_mimiciii.ipynb` and run all cells.
4. Place the generated `.pkl` files in the corresponding subdirectories:
   - `data/in-hospital-mortality/`
   - `data/decompensation/`
   - `data/phenotyping/`
   - `data/length-of-stay/`

---

## 3. Run Experiments

```bash
python main.py --dataset <dataset> [options]
```

Example:

```bash
python main.py --dataset mimic_mortality --epochs 50 --seed 42
```


---

## Acknowledgements

We thank the authors of the following works for making their code and datasets publicly available.

- *SMART: Towards Pre-trained Missing-Aware Model for Patient Health Status Prediction*  
  https://github.com/yzhHoward/SMART

- *RAINDROP: Graph-Guided Network for Irregularly Sampled Multivariate Time Series*  
  https://github.com/mims-harvard/Raindrop

- *CSDI: Conditional Score-based Diffusion Models for Probabilistic Time Series Imputation*  
  https://github.com/ermongroup/CSDI