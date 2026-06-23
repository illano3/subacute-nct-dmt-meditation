# Libraries
import os
import numpy as np
import pandas as pd
import nibabel as nib
from nilearn import input_data
from nilearn.datasets import fetch_atlas_schaefer_2018
from nilearn.signal import clean
from tqdm import tqdm
from nctpy.energies import minimum_energy_fast
import json
from pathlib import Path
from sklearn.neighbors import KernelDensity
from nctpy.utils import matrix_normalization

# Produce clean timeseires
def ts_clean(subject, session):
    """
    Load BOLD files and clean timeseries
    Perform 36 parameter confound regression as described by Satterthwaite et al. 
    """

    bold_path = os.path.join(FMRIPREP_DIR, f"{subject}", f"ses-{session}", "func", f"{subject}_ses-{session}_task-rest_space-MNI152NLin2009cAsym_desc-preproc_bold.nii.gz")
    conf_path = os.path.join(FMRIPREP_DIR, f"{subject}", f"ses-{session}", "func", f"{subject}_ses-{session}_task-rest_desc-confounds_timeseries.tsv.gz")

    if not os.path.exists(bold_path):
        raise FileNotFoundError(f"Missing fMRIPrep BOLD: {bold_path}")

    if not os.path.exists(conf_path):
        raise FileNotFoundError(f"Missing fMRIPRep confounds: {conf_path}")

    # Load confounds
    confounds = pd.read_csv(conf_path, sep="\t")

    # Load BOLD file
    img = nib.load(bold_path)
    tr = img.header.get_zooms()[3]

    # Extract parcel-level time series
    masker = input_data.NiftiLabelsMasker(labels_img=atlas_img,
                                            standardize=False,
                                            detrend=False,
                                            t_r=tr)
    ts = masker.fit_transform(bold_path)

    # REGRESS CONFOUNDS
    confound_cols = []
    
    confound_cols += [c for c in confounds.columns if 'trans' in c or 'rot' in c] # motion
    confound_cols += [c for c in confounds.columns if 'csf' in c.lower() or 'white_matter' in c.lower()] # CSF and WM
    confound_cols += [c for c in confounds.columns if 'global_signal' in c.lower()] # global signal

    confound_cols.remove('csf_wm') #removing this one it is not in the 36-parameter model

    # Build matrix
    conf_mat = confounds[confound_cols].fillna(0).values

    # Clean signal (confound regression + bandpass)
    print("Cleaning time series ...")
    ts_clean = clean(signals=ts,
                    confounds=conf_mat,
                    t_r=tr,
                    low_pass=0.1,
                    high_pass=0.01,
                    detrend=True,  # Do here because not in masker
                    standardize="zscore_sample", 
                    ensure_finite=True)


    print("Done loading and cleaning for subject", subject, "session", session)

    # save cleaned time series in zipped file (save space but also allow for further analysis later if needed) 
    np.savez_compressed(os.path.join(OUT_TS, f"ts_clean_{parcellation}_{subject}_ses-{session}.npz"), ts=ts_clean.astype(np.float32), tr=tr)

    return ts_clean, tr, conf_mat, bold_path, conf_path

# Control Energy
def control_energy(ts_clean, horizon, c, norm, sc_matrix, subject, session):
    """
    Compute control energy for each time step in the cleaned time series
    
    x = Ax + Bu

    Parameters
    ts_clean (x) = cleaned BOLD time series (T x N)
    tr (dt) = repetition time (seconds)
    sc_matrix (A) = structural connectivity matrix (100 x 100) - Schaefer-100 HCP cortical-cortical
    sc_labels = labels for sc_matrix (100, )
    """

    T, N = ts_clean.shape # T = time points, N = parcels
    B = np.eye(N) # Control input matrix: identity = control at all nodes

    if norm == 'norm1': # longer timescale
        A = sc_matrix / np.max(np.abs(np.linalg.eigvals(sc_matrix)))
    elif norm == 'norm2': # shorter timescale
        A = matrix_normalization(sc_matrix, c=c, system='continuous')

    E_nodes = []
    E_scalar = []

    print(f"Computing control energies for subject {subject} session {session}")
    for t in tqdm(range(T-1)):

        xt = ts_clean[t, :] # Vector state at time t
        x_next = ts_clean[t+1, :] # Vector state at the next time point

        energy = minimum_energy_fast(A, T=horizon, B=B, x0=xt.reshape(-1,1), xf=x_next.reshape(-1,1))
        E_nodes.append(energy.reshape(-1)) # (N, 1) -> Each element is the contribution of each node to the energy transition
        E_scalar.append(float(np.sum(energy))) # (N, ) Scalar representing the scalar minimal energy for this transition
        
    E_nodes = np.vstack(E_nodes)   # shape (T-1, N)
    E_scalars = np.array(E_scalar) # shape (T-1,)

    np.save(os.path.join(OUT_CE, f"energies_nodes_{subject}_ses-{session}_parcellation{parcellation}.npy"), E_nodes)
    np.save(os.path.join(OUT_CE, f"energies_scalar_{subject}_ses-{session}_parcellation{parcellation}.npy"), E_scalars)
    
    return E_nodes, E_scalars

# Information Content
def information_content(ts_clean, subject, session):
    """
    Compute information content using method from https://github.com/weningerleon/InformationContent_HCP
    """
    # Predict_ic function
    ic = np.zeros(ts_clean.shape)

    T, N = ts_clean.shape # T = time points, N = parcels
    
    print(f"Computing information content for subject {subject} session {session}")
    for p in tqdm(range(N)):

        try:
            x_parcel = ts_clean[:, p] 

            # Using Silverman Bandwidth: h = ((4 * sigma**5)/(3*N))**(1/5)
            sigma = np.std(x_parcel)

            if sigma < 1e-8:
                ic[:,p] = np.nan
                print(f"Empty parcel: sub {subject} ses {session} ROI {p}")
                continue

            h = ((4*(sigma**5) / (3*T)))**(1/5)

            model = KernelDensity(bandwidth=h, kernel='gaussian')
            model.fit(x_parcel.reshape(-1,1))

            log_p = model.score_samples(x_parcel.reshape(-1,1))
            ic[:, p] = -log_p

        except Exception as e:
            print(e)

    np.save(os.path.join(OUT_IC, f"ic_sub-{subject}_ses-{session}_parcellation{parcellation}.npy"), ic)
    
    return ic

# Main
BASE_DIR = Path(__file__).resolve().parents[1] if '__file__' in globals() else Path.cwd()
FMRIPREP_DIR = os.path.join(BASE_DIR, "data", "ds006644", "derivatives", "fmriprep")

parcellations = [100, 200, 400]
participants = pd.read_csv(os.path.join(BASE_DIR, "data", "ds006644", "participants.tsv"), sep="\t")

for parcellation in parcellations:

    print(f"Parcellation: {parcellation}")

    OUT_IC = os.path.join(BASE_DIR, "outputs", f"parcellation_{parcellation}", "ic_outputs")
    OUT_TS = os.path.join(BASE_DIR, "outputs", f"parcellation_{parcellation}", "ts_clean_outputs")

    os.makedirs(OUT_IC, exist_ok=True)
    os.makedirs(OUT_TS, exist_ok=True)
    
    checkpoint_path = os.path.join(BASE_DIR, "done_log", f"done_log_{parcellation}.json")
    os.makedirs(os.path.dirname(checkpoint_path), exist_ok=True)

    if os.path.exists(checkpoint_path):
        with open(checkpoint_path, "r") as f:   
            done = json.load(f)
    else:
        done = {}

    #Structural data
    matrix_ctx = np.load(os.path.join(BASE_DIR, "data", "structural", f"strucMatrix_ctx_Schaefer{parcellation}.npy"))
    labels_ctx = np.load(os.path.join(BASE_DIR, "data", "structural", f"strucLabels_ctx_Schaefer{parcellation}.npy"))

    # Schaefer atlas (parcels)
    atlas = fetch_atlas_schaefer_2018(n_rois=parcellation, yeo_networks=7, resolution_mm=1)
    atlas_img = atlas['maps']
    atlas_labels = atlas.get('labels', [f'ROI{i}' for i in range(parcellation)])

    for subject in participants['participant_id']:
        if subject == 'sub-12':
            continue

        if subject not in done:
            done[subject] = []
        
        for ses in ["01", "02"]:
            if ses in done[subject]:
                print(f"Skipping {subject} ses-{ses} (already in done_log)")
                continue
            
            try:
                print(f"Processing {subject} ses-{ses}...")
                
                time_series, tr, conf_mat, bold_path, conf_path = ts_clean(subject, ses)
                information_content(time_series, subject, ses)
                
                for norm in ["norm1", "norm2"]:
                    OUT_CE = os.path.join(BASE_DIR, "outputs", f"parcellation_{parcellation}", norm, "ce_outputs")
                    os.makedirs(OUT_CE, exist_ok=True)
                    control_energy(time_series, 1, 1, norm, matrix_ctx, subject, ses)
                
                done[subject].append(ses)            
                # Save progress after every successful run
                with open(checkpoint_path, "w") as f:
                    json.dump(done, f, indent=2)
                
            except Exception as e:
                print(f"⚠️ Failed {subject} ses-{ses}: {e}")
