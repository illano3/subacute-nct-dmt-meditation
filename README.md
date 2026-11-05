Steps to reproduce results from "Exploring subacute effects of a DMT and harmine meditation retreat on the brain's control energy landscape"

(v1.0.0)
Last edited Nov 5 2026

### Pre-requirements

#### Install dependencies:

```
pip install -r requirements.txt
```
#### Get Structural Connectivity Matrices
The structural connectivity matrices used come from the ENIGMA toolbox which you can access here: <https://github.com/MICA-MNI/ENIGMA?tab=readme-ov-file>
Navigate to: `enigmatoolbox/datasets/matrices/hcp_connectivity`

The code assumes this data is located in `data/structural`
You will need the files titled `strucMatrix_ctx_Schaefer100.npy`, `strucMatrix_ctx_Schaefer200.npy` and `strucMatrix_ctx_Schaefer400.npy` which contain the structural connectivity data. And the corresponding label files: `strucLabels_ctx_Schaefer100.npy`, `strucLabels_ctx_Schaefer200.npy` and `strucLabels_ctx_Schaefer400.npy`

### 1. Get the Data from OpenNeuro

Download the dataset into `data/` via datalad:

```
datalad install -d . https://github.com/OpenNeuroDatasets/ds006644.git data/ds006644
datalad get data/ds006644/derivatives/fmriprep
```

### 2. Compute

Compute control energy and information content (all parcellations):

```
python src/compute.py
```

### 3. Analyze

Run the analysis and generate figures:

```
python src/figures.py
Rscript src/mixed_model.R
```

Psychometric data cannot be directly shared due to data use agreements, but the psychometrics analysis code is included here for completeness. The psychometric figures (S4A/S4B) are generated only if the data is present in `data/psychometric/`. Otherwise `figures.py` skips them and still produces all main figures.

#### 4. Controls

Run:

```
python src/controls.py
```
