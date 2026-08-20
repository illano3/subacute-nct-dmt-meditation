#%% Libraries
import numpy as np
import pandas as pd
import scipy.stats as stats
import analysis
import os
from pathlib import Path
from collections import Counter

BASE_DIR = Path(__file__).resolve().parents[1] if '__file__' in globals() else Path.cwd()
PARTICIPANTS = os.path.join(BASE_DIR, 'data', 'ds006644', 'participants.tsv')

NORM_LABEL = {'norm1': 'Longer timescale', 'norm2': 'Shorter timescale'}
HEADLINE_NETWORKS = {'Cont': 'CEN', 'Default': 'DMN', 'Vis': 'VN'}  # the three discussed in the paper


#%% Table S5 - Sex-stratified reproduction of the three main result levels
def sex_map():
    """participant_id -> sex ('m'/'f'), sub-12 excluded."""
    participants = pd.read_csv(PARTICIPANTS, sep='\t')
    participants = participants[participants['participant_id'] != 'sub-12']

    return dict(zip(participants['participant_id'], participants['sex']))


def cell_stats(subjects):
    """For one condition's per-subject values, return Cohen's d_z and within-group
    Wilcoxon-vs-0 p for all/female/male, plus the male-vs-female Mann-Whitney p.
    `subjects` has columns 'sex' and 'value' (one row per subject)."""
    result = {}
    for label, group in [('all', subjects),
                         ('f', subjects[subjects['sex'] == 'f']),
                         ('m', subjects[subjects['sex'] == 'm'])]:
        values = group['value'].dropna()
        d_z = values.mean() / values.std()
        _, p = stats.wilcoxon(values)
        result[label] = (d_z, p)

    males   = subjects[subjects['sex'] == 'm']['value'].dropna()
    females = subjects[subjects['sex'] == 'f']['value'].dropna()
    _, result['m_vs_f_p'] = stats.mannwhitneyu(males, females, alternative='two-sided')
    return result


def make_rows(level, norm, network_label, per_subject_value):
    """Emit one table row per condition. `per_subject_value` has columns
    subject, condition, sex, value."""
    rows = []
    for condition in ['placebo', 'verum']:
        subjects = per_subject_value[per_subject_value['condition'] == condition]
        stat = cell_stats(subjects)
        rows.append({
            'level':         level,
            'stabilization': NORM_LABEL[norm],
            'network':       network_label,
            'condition':     condition.title(),
            'all (d_z, p)':  f"{stat['all'][0]:+.2f} ({stat['all'][1]:.3f})",
            'F (d_z, p)':    f"{stat['f'][0]:+.2f} ({stat['f'][1]:.3f})",
            'M (d_z, p)':    f"{stat['m'][0]:+.2f} ({stat['m'][1]:.3f})",
            'M vs F p':      f"{stat['m_vs_f_p']:.3f}",
        })
    return rows


def rare_state_delta_slope(top):
    """One OLS slope (CE out ~ CE in) per subject × session on top-decile node
    observations, then ΔSlope = ses2 − ses1 per subject."""
    nodes = top.explode(['ce_nodes_in', 'ce_nodes_out'])
    nodes['ce_nodes_in']  = pd.to_numeric(nodes['ce_nodes_in'])
    nodes['ce_nodes_out'] = pd.to_numeric(nodes['ce_nodes_out'])

    slope_rows = []
    for (subject, condition, session), group in nodes.groupby(['participant_id', 'condition', 'session']):
        slope, intercept, r, p, se = stats.linregress(group['ce_nodes_in'], group['ce_nodes_out'])
        slope_rows.append({'subject': subject, 'condition': condition, 'session': session, 'slope': slope})
    slopes = pd.DataFrame(slope_rows)

    wide = slopes.pivot_table(index=['subject', 'condition'], columns='session', values='slope').reset_index()
    wide['value'] = wide['ses2'] - wide['ses1']
    return wide[['subject', 'condition', 'value']]


def sex_stratified_table(parcellation=200):
    """Build and print Table S5: the three main result levels (global ΔCE, network ΔCE
    for CEN/DMN/VN, rare-state ΔSlope) reproduced within each sex, both stabilizations."""
    sexes = sex_map()
    rows = []

    for norm in ['norm1', 'norm2']:
        master_df = analysis.load_data(parcellation, norm)[0]

        # Analysis 1 — global mean ΔCE (Fig. 2)
        ce_wide, _, _ = analysis.mean_ce_delta(parcellation, norm, master_df)
        global_value = ce_wide[['subject', 'condition', 'delta_ce']].rename(columns={'delta_ce': 'value'})
        global_value['sex'] = global_value['subject'].map(sexes)
        rows += make_rows('Global ΔCE', norm, '—', global_value)

        # Analysis 2 — per-network ΔCE for the three headline networks (Fig. 3)
        net_wide, _, _ = analysis.network_comparison(master_df)
        for network, label in HEADLINE_NETWORKS.items():
            network_value = net_wide[net_wide['network'] == network][['subject', 'condition', 'delta_ce']]
            network_value = network_value.rename(columns={'delta_ce': 'value'})
            network_value['sex'] = network_value['subject'].map(sexes)
            rows += make_rows('Network ΔCE', norm, label, network_value)

        # Analysis 3 — rare-state CE-out/CE-in ΔSlope on top-decile states (Fig. 4 / Table 1)
        _, _, top = analysis.rare_states(master_df)
        slope_value = rare_state_delta_slope(top)
        slope_value['sex'] = slope_value['subject'].map(sexes)
        rows += make_rows('Rare-state ΔSlope', norm, '—', slope_value)

    table = pd.DataFrame(rows)
    f = 0
    m = 0
    for s in sexes.values():
        if s == 'f':
            f+=1
        elif s == 'm':
            m+=1
    
    print(f"F: {f} | M: {m}")
    print(table.to_string(index=False))
    return table, sexes


if __name__ == '__main__':
    table, sexes = sex_stratified_table()

# %%
