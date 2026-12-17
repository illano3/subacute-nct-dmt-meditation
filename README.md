# Exploring subacute effects of a DMT and harmine meditation retreat on the brain's control energy landscape

Code to reproduce the results of the preprint:

> Isabella Llano Aristizabal, Kat Hefter, Suman S. Kulkarni, Klemens Egger, Milan Scheidegger, Diana I. Tamir, Dani S. Bassett. Exploring subacute effects of a DMT and harmine meditation retreat on the brain's control energy landscape. bioRxiv (2026). https://doi.org/10.64898/2026.11.07.764538

Version 1.0.1. Last edited Dec 17 2026.

## Requirements

- Python 3.11
- R 4.6 with the packages `lme4` (2.0.1), `lmerTest` (3.2.1) and `here`

Install the Python dependencies:

```
pip install -r requirements.txt
```

Install the R packages (in R):

```r
install.packages(c("lme4", "lmerTest", "here"))
```

Run every command below from the root of this repository.

## 1. Get the data

### fMRI data (OpenNeuro ds006644)

The fMRIPrep derivatives and `participants.tsv` come from OpenNeuro dataset [ds006644](https://openneuro.org/datasets/ds006644) (snapshot 1.0.1). With [DataLad](https://www.datalad.org/) (requires git-annex):

```
datalad clone https://github.com/OpenNeuroDatasets/ds006644.git data/ds006644
cd data/ds006644
git checkout 1.0.1
datalad get derivatives/fmriprep
cd ../..
```

Alternatively, download the dataset from the OpenNeuro website and place it in `data/ds006644/`.

### Structural connectivity (ENIGMA Toolbox)

We use the HCP group-average structural connectivity matrices from the [ENIGMA Toolbox](https://github.com/MICA-MNI/ENIGMA), found in `enigmatoolbox/datasets/matrices/hcp_connectivity/`. You will need these files:

- `strucMatrix_ctx_schaefer_{100,200,400}.csv`
- `strucLabels_ctx_schaefer_{100,200,400}.csv`

ENIGMA distributes them as `.csv`, but the code expects `.npy` files with slightly different names in `data/structural/`. Convert them with:

```python
import numpy as np
src = "path/to/enigmatoolbox/datasets/matrices/hcp_connectivity"
for p in (100, 200, 400):
    np.save(f"data/structural/strucMatrix_ctx_Schaefer{p}.npy", np.loadtxt(f"{src}/strucMatrix_ctx_schaefer_{p}.csv", delimiter=","))
    np.save(f"data/structural/strucLabels_ctx_Schaefer{p}.npy", np.loadtxt(f"{src}/strucLabels_ctx_schaefer_{p}.csv", dtype=str, delimiter=","))
```

### Psychometric data

The psychometric data cannot be shared due to data use agreements. Requests should go to the original authors of the ds006644 dataset. The psychometrics code is included for completeness. If the files are not in `data/psychometric/`, the psychometric figures (S4A/S4B) are skipped and everything else runs normally.

## 2. Compute control energy and information content

```
python src/compute.py
```

This processes all subjects for the Schaefer 100, 200 and 400 parcellations and both stabilizations (see Methods notes), and writes results to `outputs/parcellation_{100,200,400}/`. Progress is saved in `done_log/`, so an interrupted run resumes where it stopped.

## 3. Analysis and figures

```
python src/analysis.py
python src/figures.py
Rscript src/mixed_model.R
```

- `analysis.py` contains the statistical analyses, which `figures.py` and `controls.py` import and run. Running it directly writes the mixed-model input files `outputs/lme4_input_{norm1,norm2}_top10.csv`.
- `figures.py` runs the analyses and writes all figures to `outputs/figures/`.
- `mixed_model.R` fits the linear mixed model (rare-state slopes, Fig. 4) and writes `outputs/mixed_model_full_{norm}.csv`. It runs the long-timescale stabilization (`norm1`) by default. To run the short timescale, change `norm <- "norm1"` to `norm <- "norm2"` at the top of the script.

## 4. Controls

```
python src/controls.py
```

Prints Table S5 (sex-stratified reproduction of the main results).

## Methods notes

- N = 39 (sub-12 is excluded due to excessive movement).
- Control energy: continuous time, time horizon T = 1, identity control input (B = I), HCP group-average structural connectivity, 36-parameter confound regression.
- Two stabilizations of the structural matrix A:
  - `norm1` (long timescale): A / |λmax|
  - `norm2` (short timescale): A / (|λmax| + 1) − I

## Citation

If you use this code, please cite the preprint.

## License

MIT. See `LICENSE`.

## Contact

For questions or problems, please open an issue on this repository.
