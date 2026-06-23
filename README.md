Steps to reproduce results.

Install dependencies:

```
pip install -r requirements.txt
```

#### 1. Get the Data from OpenNeuro

Download the dataset into `data/` via datalad:

```
datalad install -d . https://github.com/OpenNeuroDatasets/ds006644.git data/ds006644
datalad get data/ds006644/derivatives/fmriprep
```

#### 2. Compute

Compute control energy and information content (all parcellations):

```
python src/compute.py
```

#### 3. Analyze

Run the analysis and generate figures:

```
python src/figures.py
Rscript src/mixed_model.R
```

Psychometric data cannot be directly shared due to data use agreements, but the psychometrics analysis code is included here for completeness. The psychometric figures (S3A/S3B)
are generated only if the data is present in `data/psychometric/`. Otherwise `figures.py` skips them and still produces all main figures.

#### 4. Controls

Run robustness checks:

```
python src/controls.py
```
