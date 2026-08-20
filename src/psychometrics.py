#%% Libraries
import numpy as np
import pandas as pd
import scipy.stats as stats
from statsmodels.stats.multitest import multipletests
import analysis
import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1] if '__file__' in globals() else Path.cwd()
PSYCH_DIR = os.path.join(BASE_DIR, 'data', 'psychometric')

# CSVs required by load_scales(). Not redistributable (request from the original authors).
REQUIRED_FILES = [
    'Deblinding_lookup.csv',
    'preprocessed_data_meq.csv', 'preprocessed_data_EBI.csv', 'preprocessed_data_pis.csv',
    'preprocessed_data_socss.csv', 'preprocessed_data_socso.csv', 'preprocessed_data_nada_s.csv',
    'preprocessed_data_TMS.csv', 'preprocessed_data_FMI.csv', 'preprocessed_data_nada_t.csv',
]


def data_available():
    """True only if every psychometric CSV needed for the correlations is present.
    Lets the main analysis/figures run without the (non-redistributable) psychometric data."""
    return all(os.path.exists(os.path.join(PSYCH_DIR, f)) for f in REQUIRED_FILES)

# Nine psychometric scales (column -> short label used on the heatmap y-axis).
# Not redistributable: request the preprocessed_data_*.csv files from the original authors.
SCALES = {
    'EBI_mean':  'EBI',
    'PIS_mean':  'PIS',
    'MEQ_perc':  'MEQ',
    'NADA_S':    'NADA-S',
    'TMS_total': 'TMS-13',
    'SOCS_S':    'SOCS-S',
    'SOCS_O':    'SOCS-O',
    'FMI_delta': 'FMI Δ',
    'NADA_T':    'NADA-T',
}

# Yeo-7 internal name -> heatmap abbreviation
NET_LABEL = {'Vis': 'VN', 'SomMot': 'SMN', 'DorsAttn': 'DAN',
             'SalVentAttn': 'SN/VAN', 'Limbic': 'LN', 'Cont': 'CEN', 'Default': 'DMN'}


#%% Scale loading
def load_scale_by_visit(id_map, filename, visit, score_col):
    """Load one scale column for a single visit, keyed by BIDS participant_id (sub-12 excluded)."""
    raw = pd.read_csv(os.path.join(PSYCH_DIR, filename))
    sub = raw[raw['Visit_Name'] == visit][['Subject_ID', score_col]].copy()
    sub['participant_id'] = sub['Subject_ID'].map(id_map)
    sub = sub.dropna(subset=['participant_id'])
    sub = sub[sub['participant_id'] != 'sub-12']
    return sub.set_index('participant_id')[score_col]


def load_scales():
    """Load the nine psychometric scales, map DHM ids to BIDS ids, exclude sub-12.
    Returns one row per participant with the nine scale columns."""
    lookup = pd.read_csv(os.path.join(PSYCH_DIR, 'Deblinding_lookup.csv'))
    id_map = dict(zip(lookup['usubjid2'], lookup['BIDS_ID']))   # DHM-XX -> sub-XX

    # Acute scales (Day 2, retreat session) 
    meq   = load_scale_by_visit(id_map, 'preprocessed_data_meq.csv', 'Day 2 - T+360', 'Total_Perc')
    ebi   = load_scale_by_visit(id_map, 'preprocessed_data_EBI.csv', 'Day 2 - T+240', 'mean_EBI')
    pis   = load_scale_by_visit(id_map, 'preprocessed_data_pis.csv', 'Day 2 - T+240', 'mean_PIS6')
    socss = load_scale_by_visit(id_map, 'preprocessed_data_socss.csv', 'Day 2 - T+240', 'Total')
    socso = load_scale_by_visit(id_map, 'preprocessed_data_socso.csv', 'Day 2 - T+240', 'Total')

    # NADA-S: sum of 3 state items (Day 2)
    nada_s_raw = pd.read_csv(os.path.join(PSYCH_DIR, 'preprocessed_data_nada_s.csv'))
    nada_s_raw = nada_s_raw[nada_s_raw['Visit_Name'] == 'Day 2 - T+360'].copy()
    nada_s_raw['NADA_S'] = nada_s_raw[['nada_sta01', 'nada_sta02', 'nada_sta03']].sum(axis=1)
    nada_s_raw['participant_id'] = nada_s_raw['Subject_ID'].map(id_map)
    nada_s_raw = nada_s_raw.dropna(subset=['participant_id'])
    nada_s = nada_s_raw[nada_s_raw['participant_id'] != 'sub-12'].set_index('participant_id')['NADA_S']

    # TMS-13: sum of 13 state-mindfulness items (Day 2)
    tms_raw = pd.read_csv(os.path.join(PSYCH_DIR, 'preprocessed_data_TMS.csv'))
    tms_items = [f'tms_{i:02d}' for i in range(1, 14)]
    tms_raw = tms_raw[tms_raw['Visit_Name'] == 'Day 2 - T+240'].copy()
    tms_raw['TMS_total'] = tms_raw[tms_items].sum(axis=1)
    tms_raw['participant_id'] = tms_raw['Subject_ID'].map(id_map)
    tms_raw = tms_raw.dropna(subset=['participant_id'])
    tms = tms_raw[tms_raw['participant_id'] != 'sub-12'].set_index('participant_id')['TMS_total']

    # FMI Δ: trait mindfulness change (Post − Baseline of mean item score)
    fmi_raw = pd.read_csv(os.path.join(PSYCH_DIR, 'preprocessed_data_FMI.csv'))
    fmi_items = [f'fmi_{i:02d}' for i in range(1, 14)]
    fmi_raw['FMI_mean'] = fmi_raw[fmi_items].mean(axis=1)
    fmi_raw['participant_id'] = fmi_raw['Subject_ID'].map(id_map)
    fmi_raw = fmi_raw.dropna(subset=['participant_id'])
    fmi_raw = fmi_raw[fmi_raw['participant_id'] != 'sub-12']
    fmi_pivot = fmi_raw.pivot_table(index='participant_id', columns='Visit_Name', values='FMI_mean')
    fmi = (fmi_pivot['Post Measurement'] - fmi_pivot['Baseline']).rename('FMI_delta')

    # NADA-T: trait nondual awareness, Post only, sum of 13 items
    nada_t_raw = pd.read_csv(os.path.join(PSYCH_DIR, 'preprocessed_data_nada_t.csv'))
    nada_t_items = [f'nada_{i:02d}' for i in range(1, 14)]
    nada_t_raw = nada_t_raw[nada_t_raw['Visit_Name'] == 'Post Measurement'].copy()
    nada_t_raw['NADA_T'] = nada_t_raw[nada_t_items].sum(axis=1)
    nada_t_raw['participant_id'] = nada_t_raw['Subject_ID'].map(id_map)
    nada_t_raw = nada_t_raw.dropna(subset=['participant_id'])
    nada_t = nada_t_raw[nada_t_raw['participant_id'] != 'sub-12'].set_index('participant_id')['NADA_T']

    scales = pd.DataFrame({
        'EBI_mean': ebi, 'PIS_mean': pis, 'MEQ_perc': meq, 'NADA_S': nada_s,
        'TMS_total': tms, 'SOCS_S': socss, 'SOCS_O': socso, 'FMI_delta': fmi, 'NADA_T': nada_t,
    })
    return scales.reset_index()


#%% Network-level correlations (Figure S4A)
def network_psych_correlations(parcellation, norm):
    """Spearman ρ between per-network ΔCE and each scale, per condition.
    FDR-BH within condition (9 scales × 7 networks = 63 tests per condition)."""
    master_df = analysis.load_data(parcellation, norm)[0]
    net_wide, _, _ = analysis.network_comparison(master_df)
    scales = load_scales()

    merged = net_wide.merge(scales, left_on='subject', right_on='participant_id', how='left')

    rows = []
    for scale_col, scale_label in SCALES.items():
        for network in net_wide['network'].unique():
            for condition in ['placebo', 'verum']:
                cell = merged[(merged['network'] == network) & (merged['condition'] == condition)]
                cell = cell.dropna(subset=[scale_col, 'delta_ce'])
                if len(cell) < 5:
                    continue
                r, p = stats.spearmanr(cell[scale_col], cell['delta_ce'])
                rows.append({'scale': scale_label, 'network': network,
                             'network_label': NET_LABEL[network], 'condition': condition,
                             'N': len(cell), 'r': r, 'p': p})
    corr = pd.DataFrame(rows)

    corr['p_fdr_within_cond'] = np.nan
    for condition in ['placebo', 'verum']:
        mask = corr['condition'] == condition
        corr.loc[mask, 'p_fdr_within_cond'] = multipletests(corr.loc[mask, 'p'], method='fdr_bh')[1]
    return corr


#%% Whole-brain correlations (Figure S4B)
def wholebrain_psych_correlations(parcellation, norm):
    """Spearman ρ between whole-brain ΔCE and each scale, per condition.
    FDR-BH across all 9 scales × 2 conditions = 18 tests."""
    master_df = analysis.load_data(parcellation, norm)[0]
    ce_wide, _, _ = analysis.mean_ce_delta(parcellation, norm, master_df)
    scales = load_scales()

    merged = ce_wide.merge(scales, left_on='subject', right_on='participant_id', how='left')

    rows = []
    for scale_col, scale_label in SCALES.items():
        for condition in ['placebo', 'verum']:
            cell = merged[merged['condition'] == condition].dropna(subset=[scale_col, 'delta_ce'])
            if len(cell) < 5:
                continue
            r, p = stats.spearmanr(cell[scale_col], cell['delta_ce'])
            rows.append({'scale': scale_label, 'condition': condition, 'N': len(cell), 'r': r, 'p': p})
    whole = pd.DataFrame(rows)
    whole['p_fdr'] = multipletests(whole['p'], method='fdr_bh')[1]
    return whole
