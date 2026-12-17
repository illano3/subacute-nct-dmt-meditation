# Libraries 
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os 
from statsmodels.stats.multitest import multipletests
from nilearn.datasets import fetch_atlas_schaefer_2018
import scipy.stats as stats
import pingouin as pg
import statsmodels.formula.api as smf
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parents[1] if '__file__' in globals() else Path.cwd()

# Data Loading
def load_data(parcellation, norm):
    done_file = os.path.join(BASE_DIR, "done_log", f"done_log_{parcellation}.json")
    ce_dir = os.path.join(BASE_DIR, "outputs", f"parcellation_{parcellation}", norm, "ce_outputs")
    ic_dir = os.path.join(BASE_DIR, "outputs", f"parcellation_{parcellation}", "ic_outputs")

    participants = pd.read_csv(os.path.join(BASE_DIR, 'data', 'ds006644', 'participants.tsv'), sep='\t')

    node_labels    = np.load(os.path.join(BASE_DIR, 'data', 'structural', f'strucLabels_ctx_Schaefer{parcellation}.npy'))
    network_list   = [lbl.split('_')[2] for lbl in node_labels]
    node_name_list = [lbl.split('_')[-2] + ' ' + lbl.split('_')[-1] for lbl in node_labels]

    df_list = []
    for sub in participants['participant_id']:
        if sub == 'sub-12':
            continue

        sub_data = participants.loc[participants['participant_id'] == sub].iloc[0] # Get dat for this subject
        for ses in ['01', '02']:
            nodes_ce   = np.load(os.path.join(ce_dir, f'energies_nodes_{sub}_ses-{ses}_parcellation{parcellation}.npy'))
            scalar_ce   = np.load(os.path.join(ce_dir, f'energies_scalar_{sub}_ses-{ses}_parcellation{parcellation}.npy'))
            ic = np.load(os.path.join(ic_dir, f'ic_{sub}_ses-{ses}_parcellation{parcellation}.npy'))
            ic_state = np.nansum(ic, axis=1)

            mean_ce = float(np.mean(scalar_ce)) / parcellation # Mean of scalar minimum energy per transitions divided by parcellation.

            sub_row = sub_data.to_dict()
            sub_row.update({
                'subject': sub,
                'session': f'ses{ses[-1]}', # so it says ses1 or ses2 instead of 01 or 02
                'condition': sub_data['condition'],
                'ce_scalar': scalar_ce,
                'ce_nodes': nodes_ce,
                'mean_ce' : mean_ce,
                'ic_state': ic_state,
                'network_list': network_list,
                'node_name_list': node_name_list
            })
            
            df_list.append(sub_row)
            df = pd.DataFrame(df_list)

    return  df, network_list, node_name_list

def KS_tests_ce_dist(parcellation, norm, df):
    df_explode = df.explode('ce_scalar')

    grouped = df_explode.groupby(['participant_id', 'condition'])

    ks_rows = []
    for (sub, cond), group in grouped:
        s1 = group[group['session'] == 'ses1']['ce_scalar']
        s2 = group[group['session'] == 'ses2']['ce_scalar']

        ks_stat, ks_p = stats.ks_2samp(s1, s2)
        ks_rows.append({'subject': sub, 'condition': cond, 'ks_stat': ks_stat, 'ks_p': ks_p})

    ks_df = pd.DataFrame(ks_rows)
    ks_df['ks_p_fdr'] = multipletests(ks_df['ks_p'], method='fdr_bh')[1]
    ks_df['sig_raw'] = ks_df['ks_p']     < 0.05
    ks_df['sig_fdr'] = ks_df['ks_p_fdr'] < 0.05

    n_total   = len(ks_df)
    n_sig_raw = ks_df['sig_raw'].sum()
    n_sig_fdr = ks_df['sig_fdr'].sum()

    print("KS test: Session 1 vs Session 2 CE distribution per subject")
    print(f"  Total subjects tested : {n_total}")
    print(f"  Transitions per test  : n1=n2={len(df.iloc[0]['ce_scalar'])}")
    print(f"  D range (all subjects): {ks_df['ks_stat'].min():.3f}–{ks_df['ks_stat'].max():.3f} "
          f"(median {ks_df['ks_stat'].median():.3f})")
    print(f"  Significant (p<0.05, uncorrected) : {n_sig_raw} / {n_total} ({100*n_sig_raw/n_total:.1f}%)")
    print(f"  Significant (FDR-corrected q<0.05): {n_sig_fdr} / {n_total} ({100*n_sig_fdr/n_total:.1f}%)")

    for cond in ['placebo', 'verum']:
        sub = ks_df[ks_df['condition'] == cond]
        n_s = sub['sig_raw'].sum()
        n_f = sub['sig_fdr'].sum()
        print(f"  {cond.title()} (N={len(sub)}): {n_s} sig uncorrected, {n_f} sig FDR-corrected")

    print("Subjects with significant difference (uncorrected):")
    sig_subs = ks_df[ks_df['sig_raw']].sort_values('ks_p')
    print(sig_subs[['subject', 'condition', 'ks_stat', 'ks_p', 'ks_p_fdr']].to_string(index=False))

# Mean CE
def mean_ce_delta(parcellation, norm, df):
    ce_wide = df.pivot_table(index=['subject', 'condition'], columns='session', values='mean_ce').reset_index()
    ce_wide.columns = ['subject', 'condition', 'ses1', 'ses2']
    ce_wide['delta_ce'] = ce_wide['ses2'] - ce_wide['ses1']

    # within-group: delta vs 0 (one-sample Wilcoxon) + Cohen's d
    wilcoxon_rows = []
    for cond in ['placebo', 'verum']:
        d = ce_wide[ce_wide['condition'] == cond]['delta_ce']
        w, p_w = stats.wilcoxon(d)
        wilcoxon_rows.append({'condition': cond, 'n': len(d), 'w_stat': w, 'w_p': p_w, 'cohen_d': d.mean() / d.std()})
    within = pd.DataFrame(wilcoxon_rows)
    within['w_p_fdr'] = multipletests(within['w_p'], method='fdr_bh')[1]   # BH over the 2 within-group tests

    # between-group: placebo vs verum delta (two-sided MWU)
    placebo = ce_wide[ce_wide['condition'] == 'placebo']['delta_ce']
    verum   = ce_wide[ce_wide['condition'] == 'verum']['delta_ce']
    u, p_btw = stats.mannwhitneyu(placebo, verum, alternative='two-sided')
    n1, n2 = len(placebo), len(verum)
    pooled_sd = np.sqrt(((n1 - 1) * placebo.std(ddof=1) ** 2 + (n2 - 1) * verum.std(ddof=1) ** 2) / (n1 + n2 - 2))
    # cohen_d uses a placebo - verum convention to match reported values (parc 200: norm1 +0.03, norm2 -0.19)
    between = {'U': u, 'p': p_btw, 'diff': verum.mean() - placebo.mean(),
               'cohen_d': (placebo.mean() - verum.mean()) / pooled_sd, 'n1': n1, 'n2': n2}

    return ce_wide, within, between

# Network analysis
def network_comparison(df):
    df = df.copy()
    df['node_mean'] = [a.mean(axis=0) for a in df['ce_nodes']]

    long = df.explode(['node_mean', 'network_list', 'node_name_list'])
    long = long.rename(columns={'network_list': 'network', 'node_name_list': 'node_name'})
    long['node_mean'] = long['node_mean'].astype(float)  

    net_df = (long.groupby(['subject', 'condition', 'session', 'network'])['node_mean']
                   .mean().reset_index())
    net_wide = net_df.pivot(index=['subject', 'condition', 'network'],
                            columns='session', values='node_mean').reset_index()
    net_wide['delta_ce'] = net_wide['ses2'] - net_wide['ses1']

    wilcoxon_rows = []
    for network in long['network'].unique():
        for cond in ['placebo', 'verum']:
            sub = net_wide[(net_wide['network'] == network) & (net_wide['condition'] == cond)]
            w, p = stats.wilcoxon(sub['ses1'].astype(float), sub['ses2'].astype(float))
            delta = sub['delta_ce'].dropna()
            wilcoxon_rows.append({'network': network, 'condition': cond, 'w_stat': w, 'w_p': p,
                                   'n': len(sub), 'mean_delta': delta.mean(), 'd_z': delta.mean() / delta.std()})

    wilcoxon = pd.DataFrame(wilcoxon_rows)
    wilcoxon['FDR'] = multipletests(wilcoxon['w_p'], method='fdr_bh')[1]


    mannwhitney_rows = []
    for net in long['network'].unique():
        pd_d = net_wide[(net_wide['network'] == net) & (net_wide['condition'] == 'placebo')]['delta_ce'].dropna()
        vd_d = net_wide[(net_wide['network'] == net) & (net_wide['condition'] == 'verum')]['delta_ce'].dropna()
        u, p = stats.mannwhitneyu(pd_d, vd_d, alternative='two-sided')
        n1, n2 = len(pd_d), len(vd_d)
        pooled_sd = np.sqrt(((n1 - 1) * pd_d.std(ddof=1) ** 2 + (n2 - 1) * vd_d.std(ddof=1) ** 2) / (n1 + n2 - 2))
        mannwhitney_rows.append({'network': net, 'U': u, 'p_raw': p, 'diff': vd_d.mean() - pd_d.mean(),
                                  'n1': n1, 'n2': n2, 'cohen_d': (pd_d.mean() - vd_d.mean()) / pooled_sd})

    mannwhitney = pd.DataFrame(mannwhitney_rows)
    mannwhitney['FDR'] = multipletests(mannwhitney['p_raw'], method='fdr_bh')[1]


    return net_wide, wilcoxon, mannwhitney

# Rare states analysis
def rare_states(df):
    bottom, med, top = [], [], []
    for sub in df['participant_id'].unique():
        # We skip first and last because we can't know what their ce in or ce out (respectively) are
        s1_ic = df[(df['participant_id'] == sub) & (df['session'] == 'ses1')]['ic_state'].iloc[0][1:-1]
        p90 = np.nanpercentile(s1_ic, 90)
        p45 = np.nanpercentile(s1_ic, 45)
        p55 = np.nanpercentile(s1_ic, 55)
        p10 = np.nanpercentile(s1_ic, 10)

        for ses in ['ses1', 'ses2']:
            row_sub = df[(df['participant_id'] == sub) & (df['session'] == ses)]

            ic_state = row_sub['ic_state'].iloc[0]
            ic_state_chop = ic_state[1:-1]

            groups = [(bottom, ic_state_chop <= p10, 'bottom_10%'),
                      (med, (ic_state_chop >= p45) & (ic_state_chop <= p55), 'middle_10%'),
                      (top, ic_state_chop >= p90, 'top_10%')]

            for rows, mask, label in groups:
                idxes = np.where(mask)[0]
                ce_scalar = row_sub['ce_scalar'].iloc[0]

                for i, idx in enumerate(idxes):
                    rows.append({
                        'participant_id':  sub,
                        'session':         ses,
                        'condition':       row_sub['condition'].iloc[0],
                        'ic_state':        ic_state_chop[idx],
                        'ic_state_idx':    int(idx),
                        'ce_in':           float(ce_scalar[idx]),
                        'ce_out':          float(ce_scalar[idx + 1]),
                        'ce_delta':        float(ce_scalar[idx + 1] - ce_scalar[idx]),
                        'ce_nodes_in':     row_sub['ce_nodes'].iloc[0][idx],
                        'ce_nodes_out':    row_sub['ce_nodes'].iloc[0][idx + 1],
                        'network_list':    row_sub['network_list'].iloc[0],
                        'node_name_list':  row_sub['node_name_list'].iloc[0],
                        'rarity':          label,
                    })

    return pd.DataFrame(bottom), pd.DataFrame(med), pd.DataFrame(top)

def mixed_effects_model(norm, df):
    """Mixed LME: ce_nodes_out ~ ce_nodes_in × condition × session (rare states only)."""
    exploded = df.explode(['ce_nodes_in', 'ce_nodes_out', 'network_list', 'node_name_list'])
    exploded['ce_nodes_in']  = pd.to_numeric(exploded['ce_nodes_in'])
    exploded['ce_nodes_out'] = pd.to_numeric(exploded['ce_nodes_out'])

    model = smf.mixedlm('ce_nodes_out ~ ce_nodes_in * C(condition) * C(session)', data=exploded, groups=exploded['participant_id'],).fit(reml=True)

    # Create a .csv file for the R analysis
    exploded[['participant_id', 'condition', 'session', 'ce_nodes_in', 'ce_nodes_out']].to_csv(os.path.join(BASE_DIR, 'outputs', f'lme4_input_{norm}_top10.csv'), index=False)

    p = model.params
    
    slopes = {'placebo_ses1': p['ce_nodes_in'],
        'placebo_ses2': p['ce_nodes_in'] + p.get('ce_nodes_in:C(session)[T.ses2]', 0),
        'verum_ses1':   p['ce_nodes_in'] + p.get('ce_nodes_in:C(condition)[T.verum]', 0),
        'verum_ses2': (p['ce_nodes_in'] + p.get('ce_nodes_in:C(session)[T.ses2]', 0) + p.get('ce_nodes_in:C(condition)[T.verum]', 0) + p.get('ce_nodes_in:C(condition)[T.verum]:C(session)[T.ses2]', 0))}
    
    pvals = {k: model.pvalues.get(k, np.nan) for k in ['ce_nodes_in:C(session)[T.ses2]', 'ce_nodes_in:C(condition)[T.verum]', 'ce_nodes_in:C(condition)[T.verum]:C(session)[T.ses2]']}

    return model, slopes, pvals, exploded

# Export the mixed-model input CSVs used by mixed_model.R
if __name__ == '__main__':
    for norm in ['norm1', 'norm2']:
        df = load_data(200, norm)[0]
        _, _, top = rare_states(df)
        mixed_effects_model(norm, top)
