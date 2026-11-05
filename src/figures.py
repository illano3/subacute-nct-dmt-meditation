#%% Libraries
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import scipy.stats as stats
import analysis
import psychometrics
import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1] if '__file__' in globals() else Path.cwd()
OUT_DIR = os.path.join(BASE_DIR, "outputs", "figures")
os.makedirs(OUT_DIR, exist_ok=True)


master = {'norm1' : analysis.load_data(200, 'norm1')[0],
             'norm2' : analysis.load_data(200, 'norm2')[0]}


COND_COLORS   = {'placebo': "#D65C7E", 'verum': "#6489FF"}
COND_LIGHT  = {c: sns.light_palette(h, n_colors=4)[2] for c, h in COND_COLORS.items()}
RARITY_COLORS = {'bottom_10%': "#9ebcda", 'middle_10%': "#8c96c6", 'top_10%': "#88419d"}
RARITY_LABELS  = {'top_10%': 'Top (top 10%)', 'middle_10%': 'Medium (45–55%)', 'bottom_10%': 'Bottom (bot 10%)'}
NORM_LABELS = {'norm1': r'Long timescale', 'norm2': r'Short timescale'}
NORM_SHORT = {'norm1': 'Long timescale','norm2': 'Short timescale'}

sns.set_style('whitegrid')
plt.rcParams.update({
    'font.family':          'sans-serif',
    'font.size':            12,
    'axes.titlesize':       14,
    'axes.labelsize':       14,
    'xtick.labelsize':      12,
    'ytick.labelsize':      12,
    'legend.fontsize':      12,
    'axes.spines.top':      False,
    'axes.spines.right':    False
})

def panel_label(ax, letter, fontsize=14, x=0.0, y=1.04):
    """Bold panel letter above the axes title, left-aligned. clip_on=False so it's never cropped."""
    ax.text(x, y, letter, transform=ax.transAxes,
            fontsize=fontsize, fontweight='bold', va='bottom', ha='left',
            clip_on=False)


#%% Figure 2 - Mean CE Trajectories + Δ boxplots
"""2×2: top row = pre -> post trajectories (A, B), bottom row = delta CE boxplots (C, D). One column per norm."""
plt.figure(figsize=(7, 7))
plt.suptitle('Changes in Mean Control Energy', fontsize=14, y=1.01)

for i, norm in enumerate(master):
    ce_wide, within, between = analysis.mean_ce_delta(200, norm, master[norm])
    within = within.set_index('condition')

    # Top row: per-subject trajectories + group mean ± SEM
    plt.subplot(2, 2, i + 1)
    for _, subject in ce_wide.iterrows():
        #spaghetti
        plt.plot([0, 1], [subject['ses1'], subject['ses2']], '-',
                 color=COND_COLORS[subject['condition']], alpha=0.18, lw=0.9)
    
    for condition, group in ce_wide.groupby('condition'):
        # group mean
        plt.errorbar([0, 1], [group['ses1'].mean(), group['ses2'].mean()],
                     yerr=[group['ses1'].sem(), group['ses2'].sem()],
                     color=COND_COLORS[condition], lw=2.5, marker='o', ms=7,
                     capsize=4, label=condition.title(), zorder=3)
    plt.xticks([0, 1], ['Pre (ses1)', 'Post (ses2)'])
    plt.ylabel('Mean CE per node' if i == 0 else '')
    plt.title(f'{NORM_LABELS[norm]}\n\nTrajectories', fontsize=13)
    plt.grid(False)
    plt.legend(loc='upper right', fontsize=10)
    panel_label(plt.gca(), 'AB'[i], x=-0.2, y=1.2)

    # Bottom row: Δ CE boxplots + within-group annotations
    plt.subplot(2, 2, i + 3)
    """
    sns.violinplot(data=ce_wide, x='condition', y='delta_ce', hue='condition',
                order=['placebo', 'verum'], palette=COND_COLORS,
                width=0.4, legend=False, inner="quart")
    """
    sns.boxplot(data=ce_wide, x='condition', y='delta_ce', hue='condition',
                order=['placebo', 'verum'], palette=COND_COLORS,
                width=0.45, fliersize=0, legend=False)
    sns.stripplot(data=ce_wide, x='condition', y='delta_ce', hue='condition',
                  order=['placebo', 'verum'], palette=COND_COLORS,
                  alpha=0.55, size=5, legend=False)
    
    plt.axhline(0, ls='--', color='gray', alpha=0.5)
    plt.title(f'Δ Mean CE \n(ses2 − ses1)', fontsize=12)
    plt.ylabel('Δ Mean CE per node' if i == 0 else '')
    plt.xlabel('')
    plt.grid(False)
    panel_label(plt.gca(), 'CD'[i], x=-0.2, y=1.1)

    # star above boxes with FDR-BH-corrected within-group Wilcoxon p < 0.05. stats printed to console
    print(f"\n{NORM_LABELS[norm]}")
    print(f"MWU between-group U={between['U']:.1f}, p={between['p']:.3f}, d={between['cohen_d']:.2f}")
    
    print(f"{'condition':<10}{'n':>4}{'W':>9}{'w_p':>8}{'w_p_fdr':>10}{'cohen_d':>10}  sig")
    for x_pos, condition in enumerate(['placebo', 'verum']):
        n, w_stat, w_p, w_fdr, cohen_d = within.loc[condition, ['n', 'w_stat', 'w_p', 'w_p_fdr', 'cohen_d']]
        print(f"{condition:<10}{int(n):>4}{w_stat:>9.1f}{w_p:>8.3f}{w_fdr:>10.3f}{cohen_d:>10.2f}  {'*' if w_fdr < 0.05 else '-'}")
        if w_fdr < 0.05:
            box_max = ce_wide[ce_wide['condition'] == condition]['delta_ce'].max() #+ 0.02 #for violin plot
            plt.text(x_pos, box_max, '*', ha='center', va='bottom',
                     fontsize=16, color='black', fontweight='bold')

    # top headroom so the significance star clears the panel title
    y0, y1 = plt.ylim()
    plt.ylim(y0, y1 + 0.12 * (y1 - y0))

plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, 'fig2_global_ce.png'), dpi=200, bbox_inches='tight')


#%% Figure 3 - Network CE
"""Δ mean CE per Yeo-7 network, stacked by norm. Networks ordered short -> long intrinsic timescale.
Markers above boxes: * = FDR p<0.05 (crimson), ~ = raw p<0.05 (black) from within-group Wilcoxon."""
NET_ABBREV = {'Cont': 'CEN', 'Default': 'DMN', 'DorsAttn': 'DAN', 'Limbic': 'LN',
              'SalVentAttn': 'SN/VAN', 'SomMot': 'SMN', 'Vis': 'VN'}
TAU_ORDER  = ['Vis', 'SomMot', 'DorsAttn', 'SalVentAttn', 'Limbic', 'Cont', 'Default']

plt.figure(figsize=(6, 7))
plt.suptitle('Network-Level Δ Mean Control Energy (ses2 − ses1)', fontsize=14, y=1.0)

for i, norm in enumerate(master):
    net_wide, wilcoxon, mannwhitney = analysis.network_comparison(master[norm])

    plt.subplot(2, 1, i + 1)
    sns.boxplot(data=net_wide, x='network', y='delta_ce', hue='condition',
                order=TAU_ORDER, hue_order=['placebo', 'verum'],
                palette=COND_COLORS, width=0.55, fliersize=0)
    sns.stripplot(data=net_wide, x='network', y='delta_ce', hue='condition',
                  order=TAU_ORDER, hue_order=['placebo', 'verum'],
                  palette=COND_COLORS, alpha=0.3, size=3, dodge=True, legend=False)
    plt.axhline(0, ls='--', color='gray', alpha=0.6)

    # significance marker above each box; Cohen's d_z + stats printed to console
    print(f"\n=== Figure 3 Network CE — {NORM_LABELS[norm]} ===")
    print(f"{'network':<8}{'condition':<10}{'d_z':>8}{'W':>9}{'w_p':>10}{'FDR':>10}  sig")
    for x_pos, network in enumerate(TAU_ORDER):
        for condition, offset in [('placebo', -0.15), ('verum', 0.15)]:
            cell = net_wide[(net_wide['network'] == network) & (net_wide['condition'] == condition)]
            deltas = cell['delta_ce'].dropna()
            d_z = deltas.mean() / deltas.std()

            row = wilcoxon[(wilcoxon['network'] == network) & (wilcoxon['condition'] == condition)].iloc[0]
            if row['FDR'] < 0.05:
                marker, color = '*', 'black'
            elif row['w_p'] < 0.05:
                marker, color = '~', 'black'
            else:
                marker, color = '', 'grey'

            print(f"{NET_ABBREV[network]:<8}{condition:<10}{d_z:>+8.2f}{row['w_stat']:>9.1f}"
                  f"{row['w_p']:>10.4f}{row['FDR']:>10.4f}  {marker or '-'}")
            

            if marker:
                plt.text(x_pos + offset, deltas.max(), marker,
                         ha='center', va='bottom', fontsize=14, color=color, fontweight='bold')

    # between-group (placebo vs verum) network Δ comparison; stats printed to console
    print(f"\n--- Figure 3 Network CE (between-group MWU) — {NORM_LABELS[norm]} ---")
    print(f"{'network':<8}{'U':>9}{'p_raw':>10}{'FDR':>10}  sig")
    for network in TAU_ORDER:
        row = mannwhitney[mannwhitney['network'] == network].iloc[0]
        sig = '*' if row['FDR'] < 0.05 else ('~' if row['p_raw'] < 0.05 else '-')
        print(f"{NET_ABBREV[network]:<8}{row['U']:>9.1f}{row['p_raw']:>10.4f}{row['FDR']:>10.4f}  {sig}")

    plt.ylim(-0.3, 0.36)
    plt.title(NORM_LABELS[norm], fontsize=13)
    plt.ylabel('Δ Mean CE (ses2 − ses1)')
    plt.xlabel('')
    plt.xticks(range(len(TAU_ORDER)), [NET_ABBREV[network] for network in TAU_ORDER])
    handles, labels = plt.gca().get_legend_handles_labels()
    plt.legend(handles[:2], [label.title() for label in labels[:2]], title='Condition', loc='upper right', fontsize=10, ncols=2)
    plt.grid(False)
    panel_label(plt.gca(), 'AB'[i])

plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, 'fig3_network_ce.png'), dpi=200, bbox_inches='tight')


#%% Figure 4 - IC-state slopes
"""2×4: Total CE (CE out + CE in) vs Relative Difference (CE out - CE in) / (CE out + CE in) in per node (averaged across subjects), 
by IC rarity tier. Rows = norm, columns = placebo pre/post, verum pre/post. Dashed line = identity."""

RARITY_ORDER = ['top_10%', 'middle_10%', 'bottom_10%']
SES_LABEL    = {'ses1': 'Pre', 'ses2': 'Post'}
R2_Y         = {'top_10%': 0.30, 'middle_10%': 0.20, 'bottom_10%': 0.10}
PANEL_COMBOS = [('placebo', 'ses1'), ('placebo', 'ses2'), ('verum', 'ses1'), ('verum', 'ses2')]

fig, axes = plt.subplots(2, 4, figsize=(11.5, 6), sharex='row', sharey=True)

plt.suptitle('IC-State Energy Landscape (total energy vs. entry/exit balance by rarity tier)', fontsize=14, y=1.035)

for i, norm in enumerate(master):
    bottom, med, top = analysis.rare_states(master[norm])
    states = pd.concat([top, med, bottom], ignore_index=True)
    states = states.explode(['ce_nodes_in', 'ce_nodes_out', 'network_list', 'node_name_list'])
    states['ce_nodes_in']  = pd.to_numeric(states['ce_nodes_in'])
    states['ce_nodes_out'] = pd.to_numeric(states['ce_nodes_out'])

    # one point per node: mean CE in / CE out across subjects
    node_means = (states.groupby(['condition', 'session', 'rarity', 'network_list', 'node_name_list'])
                        [['ce_nodes_in', 'ce_nodes_out']].mean().reset_index())
    node_means['total'] = node_means['ce_nodes_in'] + node_means['ce_nodes_out']
    node_means['rel_diff'] = (node_means['ce_nodes_out'] - node_means['ce_nodes_in']) / (node_means['ce_nodes_out'] + node_means['ce_nodes_in'])


    for j, (condition, session) in enumerate(PANEL_COMBOS):
        ax = axes[i, j]
        plt.sca(ax)
        panel = node_means[(node_means['condition'] == condition) & (node_means['session'] == session)]

        for rarity in RARITY_ORDER:
            tier = panel[panel['rarity'] == rarity]
            color = RARITY_COLORS[rarity]
            plt.scatter(tier['total'], tier['rel_diff'], color=color, alpha=0.4, s=4, label=RARITY_LABELS[rarity])
            plt.scatter(tier['total'].mean(), tier['rel_diff'].mean(), color=color, s=70, marker='D', edgecolors='white', linewidths=1.3,)

        plt.axhline(0, color='lightgray', lw=1, ls='--')

        # corner annotations in axes coords, so they track the panel regardless of xlim/ylim
        ax.text(0.97, 0.96, 'sink', transform=ax.transAxes, ha='right', va='top', fontsize=11, color='gray')
        ax.text(0.97, 0.04, 'hill', transform=ax.transAxes, ha='right', va='bottom', fontsize=11, color='gray')

        plt.title(f'{SES_LABEL[session]}', fontsize=12)
        plt.xlabel('Total CE', fontsize=12)
        plt.xlim(0, 3 if i==0 else 5)
        plt.ylabel("Relative Difference" if j == 0 else '', fontsize=11)
        plt.ylim(-0.3, 0.3)
        plt.grid(False)
        panel_label(plt.gca(), 'ABCDEFGH'[i * 4 + j], y=1.10)
        if i == 0 and j == 0:
            legend_handles, legend_labels = plt.gca().get_legend_handles_labels()

            for lh in legend_handles:
                lh.set_alpha(1.0)

# Norm named once per row and condition once per column-pair
plt.tight_layout(rect=[0.018, 0, 1, 0.885])

for i, norm in enumerate(master):
    box = axes[i, 0].get_position()
    fig.text(0.010, (box.y0 + box.y1) / 2, NORM_SHORT[norm],
             rotation=90, va='center', ha='left', fontsize=13, fontweight='bold')

for k, condition in enumerate(['Placebo', 'Verum']):
    left, right = axes[0, 2 * k].get_position(), axes[0, 2 * k + 1].get_position()
    fig.text((left.x0 + right.x1) / 2, right.y1 + 0.057, condition,
             ha='center', va='bottom', fontsize=13, fontweight='bold')

fig.legend(legend_handles[::-1], legend_labels[::-1], title='IC rarity', loc='upper center',
           bbox_to_anchor=(0.5, 0.965), ncol=len(legend_labels), frameon=True,
           markerscale=5, fontsize=11, title_fontsize=12,
           handletextpad=1.0, handlelength=1.0, borderpad=0.8, columnspacing=2.2)
plt.savefig(os.path.join(OUT_DIR, 'fig4_ic_slopes.png'), dpi=200, bbox_inches='tight')

# ----- SUPPLEMENTARY ------
#%% Figure S1 - Violin plots
"""2×2 per-subject CE violins: rows=condition, cols=norm. Shows no systematic pre→post trend."""
plt.figure(figsize=(16, 8))
plt.suptitle('Per-Subject Control Energy Distributions — Pre vs. Post Retreat', fontsize=16, y=1.01)

for i, norm in enumerate(NORM_LABELS.keys()):
    # per-subject KS test on the same pre/post CE distributions the violins show
    print(f"\n=== Figure S1 per-subject KS — {NORM_SHORT[norm]} ===")
    analysis.KS_tests_ce_dist(200, norm, master[norm])

    plot = master[norm].explode('ce_scalar').copy()
    plot['ce_scalar']  = plot['ce_scalar'].astype(float)
    plot['ce_avg']     = plot['ce_scalar'] / 200
    plot['subj_short'] = plot['participant_id'].str.replace('sub-', '', regex=False)

    for j, cond in enumerate(['placebo', 'verum']):
        data = plot[plot['condition'] == cond]
        subj_order = sorted(data['subj_short'].unique())

        plt.subplot(2,2, j * 2 + i + 1)
        sns.violinplot(data=data,
                       x='subj_short',
                       y='ce_avg',
                       hue='session',
                       hue_order=['ses1', 'ses2'],
                       order=subj_order,
                       split=False,
                       inner='quartile',
                       palette={'ses1': COND_LIGHT[cond],
                                'ses2': COND_COLORS[cond]})
        plt.title(f'{NORM_LABELS[norm]} \n {cond.title()}', fontsize=16)
        plt.xlabel('Participant', fontsize=14)
        plt.ylabel('Mean CE per node per transition' if i == 0 else '', fontsize=14)
        plt.ylim((0, 4) if norm == 'norm1' else (0, 6))
        plt.grid(False)
        h, _ = plt.gca().get_legend_handles_labels()
        plt.legend(h[:2], ['Pre (ses1)', 'Post (ses2)'], title='Session', loc='upper right')
        panel_label(plt.gca(), 'ABCD'[j * 2 + i], y=1.10)

plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, 'figS1_violin_ce.png'), dpi=200, bbox_inches='tight')


#%% Figure S2A / S2B - Parcellation robustness: global Δ mean CE for parc 100 & 400
# Same layout as Fig 2 but parcellation as columns. a = norm1 (long), b = norm2 (short).
for norm in master:
    plt.figure(figsize=(8, 6.5))
    plt.suptitle(f'Parcellation Robustness — Global CE Change\n{NORM_LABELS[norm]}', fontsize=14, y=1.01)

    for col, parcellation in enumerate([100, 400]):
        master_df = analysis.load_data(parcellation, norm)[0]
        ce_wide, within, between = analysis.mean_ce_delta(parcellation, norm, master_df)
        within = within.set_index('condition')

        # trajectories
        plt.subplot(2, 2, col + 1)
        for _, subject in ce_wide.iterrows():
            plt.plot([0, 1], [subject['ses1'], subject['ses2']], '-',
                     color=COND_COLORS[subject['condition']], alpha=0.18, lw=0.9)
        for condition, group in ce_wide.groupby('condition'):
            plt.errorbar([0, 1], [group['ses1'].mean(), group['ses2'].mean()],
                         yerr=[group['ses1'].sem(), group['ses2'].sem()],
                         color=COND_COLORS[condition], lw=2.5, marker='o', ms=7,
                         capsize=4, label=condition.title())
        plt.xticks([0, 1], ['Pre (ses1)', 'Post (ses2)'])
        plt.title(f'Parc {parcellation} — Trajectories', fontsize=13)
        plt.ylabel('Mean CE per node' if col == 0 else '')
        plt.legend(loc='upper right')
        plt.grid(False)
        panel_label(plt.gca(), 'AB'[col])

        # Δ boxplots + within-group annotations
        plt.subplot(2, 2, col + 3)
        sns.boxplot(data=ce_wide, x='condition', y='delta_ce', hue='condition',
                    order=['placebo', 'verum'], palette=COND_COLORS, width=0.45, fliersize=0, legend=False)
        sns.stripplot(data=ce_wide, x='condition', y='delta_ce', hue='condition',
                      order=['placebo', 'verum'], palette=COND_COLORS, alpha=0.55, size=5, legend=False)
        plt.axhline(0, ls='--', color='gray', alpha=0.5)
        plt.title(f'Δ Mean CE (ses2 − ses1)\nMWU between p={between["p"]:.3f}, d={between["cohen_d"]:.2f}', fontsize=12)
        plt.ylabel('Δ Mean CE per node' if col == 0 else '')
        plt.xlabel('')
        plt.grid(False)

        trans = plt.gca().get_xaxis_transform()
        for x_pos, condition in enumerate(['placebo', 'verum']):
            plt.text(x_pos + 0.45, 0.88,
                     f"p={within.loc[condition, 'w_p_fdr']:.3f}\n"
                     f"d={within.loc[condition, 'cohen_d']:.2f}",
                     transform=trans, ha='center', va='top', fontsize=11,
                     bbox=dict(boxstyle='round,pad=0.2', facecolor='white', alpha=0.75))
            # star above boxes with FDR-BH-corrected within-group Wilcoxon p < 0.05
            if within.loc[condition, 'w_p_fdr'] < 0.05:
                box_max = ce_wide[ce_wide['condition'] == condition]['delta_ce'].max()
                plt.text(x_pos, box_max, '*', ha='center', va='bottom',
                         fontsize=16, color='black', fontweight='bold')

        # top headroom
        y0, y1 = plt.ylim()
        plt.ylim(y0, y1 + 0.12 * (y1 - y0))
        panel_label(plt.gca(), 'CD'[col])

    letter, timescale = ('a', 'long') if norm == 'norm1' else ('b', 'short')
    plt.tight_layout(h_pad=2.5)
    plt.savefig(os.path.join(OUT_DIR, f'figS2{letter}_parcellation_robustness_{timescale}.png'), dpi=200, bbox_inches='tight')


#%% Figure S3A / S3B - Network CE per session (ses1 vs ses2), parcellations 100/200/400
# a = norm1 (long), b = norm2 (short). Stars: * red = FDR, ~ black = raw (within-condition Wilcoxon).
for norm in master:
    plt.figure(figsize=(9, 9))
    plt.suptitle(f'Network-Level Control Energy — Pre vs. Post Retreat\n({NORM_LABELS[norm]}, all parcellations)',
                 fontsize=14, y=1.01)

    for row, parcellation in enumerate([100, 200, 400]):
        master_df = analysis.load_data(parcellation, norm)[0]
        net_wide, wilcoxon, _ = analysis.network_comparison(master_df)
        long = net_wide.melt(id_vars=['subject', 'condition', 'network'],
                             value_vars=['ses1', 'ses2'], var_name='session', value_name='ce')

        for col, condition in enumerate(['placebo', 'verum']):
            plt.subplot(3, 2, row * 2 + col + 1)
            data = long[long['condition'] == condition]
            ses_palette = {'ses1': COND_LIGHT[condition], 'ses2': COND_COLORS[condition]}
            sns.boxplot(data=data, x='network', y='ce', hue='session',
                        order=TAU_ORDER, hue_order=['ses1', 'ses2'],
                        palette=ses_palette, width=0.5, fliersize=0)
            sns.stripplot(data=data, x='network', y='ce', hue='session',
                          order=TAU_ORDER, hue_order=['ses1', 'ses2'],
                          palette=ses_palette, alpha=0.3, size=3, dodge=True, legend=False)

            # markers just above each network's higher whisker cap (keeps them clear of the legend)
            yspan = data['ce'].max() - data['ce'].min()
            for x_pos, network in enumerate(TAU_ORDER):
                row_stat = wilcoxon[(wilcoxon['network'] == network) & (wilcoxon['condition'] == condition)].iloc[0]
                if row_stat['FDR'] < 0.05:
                    marker, color = '*', 'crimson'
                elif row_stat['w_p'] < 0.05:
                    marker, color = '~', 'black'
                else:
                    continue
                cap = -np.inf
                for ses in ['ses1', 'ses2']:
                    sv = data[(data['network'] == network) & (data['session'] == ses)]['ce'].dropna()
                    if len(sv):
                        q1, q3 = np.percentile(sv, [25, 75])
                        cap = max(cap, sv[sv <= q3 + 1.5 * (q3 - q1)].max())
                plt.text(x_pos, cap + 0.02 * yspan, marker, ha='center', va='bottom',
                         fontsize=13, color=color, fontweight='bold')

            plt.title(f'     Parc {parcellation} — {condition.title()}', fontsize=12, loc='left')
            plt.ylabel('Mean CE per node' if col == 0 else '')
            plt.xlabel('')
            plt.xticks(range(len(TAU_ORDER)), [NET_ABBREV[network] for network in TAU_ORDER])
            plt.grid(False)

            # top headroom so the legend sits above the boxes instead of over them
            y0, y1 = plt.ylim()
            plt.ylim(y0, y1 + 0.32 * (y1 - y0))

            handles, labels = plt.gca().get_legend_handles_labels()
            plt.legend(handles[:2], ['Pre (ses1)', 'Post (ses2)'], title='Session', fontsize=8,
                       title_fontsize=11, loc='upper right', ncol=2, frameon=True, framealpha=0.9)
            panel_label(plt.gca(), 'ABCDEF'[row * 2 + col])

    letter, timescale = ('a', 'long') if norm == 'norm1' else ('b', 'short')
    plt.tight_layout(h_pad=2.5)
    plt.savefig(os.path.join(OUT_DIR, f'figS3{letter}_network_ses_{timescale}.png'), dpi=200, bbox_inches='tight')


#%% Figures S4A/S4B require the psychometric data. Skip if it's absent. Request the CSVs from the original authors.
PSYCH_OK = psychometrics.data_available()
if not PSYCH_OK:
    print(f"Psychometric data not found in {psychometrics.PSYCH_DIR} — "
          "skipping psychometric figures S4A/S4B. Main figures are unaffected.")

# Figure S4A - Network × psychometric scale correlations
"""2×2 grid (rows = condition, cols = norm). Each panel: 9 scales × 7 networks Spearman ρ heatmap.
Markers: ~ raw p<0.05, * FDR-BH within condition (none survive)."""
SCALE_ORDER       = ['EBI', 'PIS', 'MEQ', 'NADA-S', 'TMS-13', 'SOCS-S', 'SOCS-O', 'FMI Δ', 'NADA-T']
NETWORK_ORDER_TAU = ['VN', 'SMN', 'DAN', 'SN/VAN', 'LN', 'CEN', 'DMN']


def annotate_corr(r, p_raw, p_fdr):
    if pd.isna(r):
        return ''
    if not pd.isna(p_fdr) and p_fdr < 0.05:
        return f'{r:.2f}*'
    if not pd.isna(p_raw) and p_raw < 0.05:
        return f'{r:.2f}~'
    return f'{r:.2f}'


if PSYCH_OK:
    plt.figure(figsize=(14, 9))
    plt.suptitle('Network × psychometric scale Spearman correlations\n~ raw p<0.05   |   * FDR within condition',
                 fontsize=12, y=1.0)

    for col, norm in enumerate(master):
        corr = psychometrics.network_psych_correlations(200, norm)

        for row, condition in enumerate(['placebo', 'verum']):
            matrix = np.full((len(SCALE_ORDER), len(NETWORK_ORDER_TAU)), np.nan)
            labels = [['' for _ in NETWORK_ORDER_TAU] for _ in SCALE_ORDER]
            for si, scale in enumerate(SCALE_ORDER):
                for ni, network in enumerate(NETWORK_ORDER_TAU):
                    cell = corr[(corr['scale'] == scale) & (corr['network_label'] == network) &
                                (corr['condition'] == condition)]
                    if len(cell) == 1:
                        matrix[si, ni] = cell['r'].iloc[0]
                        labels[si][ni] = annotate_corr(cell['r'].iloc[0], cell['p'].iloc[0], cell['p_fdr_within_cond'].iloc[0])

            plt.subplot(2, 2, row * 2 + col + 1)
            sns.heatmap(matrix, annot=labels, fmt='', cmap='RdBu_r', center=0, vmin=-0.8, vmax=0.8,
                        xticklabels=NETWORK_ORDER_TAU, yticklabels=SCALE_ORDER,
                        linewidths=0.6, linecolor='white', cbar_kws={'label': 'Spearman ρ', 'shrink': 0.7})
            plt.title(f'{condition.title()} — {NORM_SHORT[norm]}', fontsize=13)
            plt.xlabel('Network (short → long τ)' if row == 1 else '')
            plt.ylabel('Psychometric scale' if col == 0 else '')
            panel_label(plt.gca(), 'ABCD'[row * 2 + col])

    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, 'figS4A_network_psych_heatmap.png'), dpi=200, bbox_inches='tight')


    # Figure S4B - Whole-brain ΔCE × psychometric scale correlations
    """1×2 grid (cols = norm). Each panel: 9 scales × 2 conditions Spearman ρ heatmap."""
    plt.figure(figsize=(8, 6.5))
    plt.suptitle('Whole-brain ΔCE × psychometric scale correlations\n~ raw p<0.05   |   * FDR-BH p<0.05',
                 fontsize=12, y=1.0)

    for col, norm in enumerate(master):
        whole = psychometrics.wholebrain_psych_correlations(200, norm)

        matrix = np.full((len(SCALE_ORDER), 2), np.nan)
        labels = [['' for _ in range(2)] for _ in SCALE_ORDER]
        for si, scale in enumerate(SCALE_ORDER):
            for ci, condition in enumerate(['placebo', 'verum']):
                cell = whole[(whole['scale'] == scale) & (whole['condition'] == condition)]
                if len(cell) == 1:
                    matrix[si, ci] = cell['r'].iloc[0]
                    labels[si][ci] = annotate_corr(cell['r'].iloc[0], cell['p'].iloc[0], cell['p_fdr'].iloc[0])

        plt.subplot(1, 2, col + 1)
        sns.heatmap(matrix, annot=labels, fmt='', cmap='RdBu_r', center=0, vmin=-0.8, vmax=0.8,
                    xticklabels=['Placebo', 'Verum'], yticklabels=SCALE_ORDER,
                    linewidths=0.6, linecolor='white', cbar_kws={'label': 'Spearman ρ', 'shrink': 0.7})
        plt.title(NORM_SHORT[norm], fontsize=13)
        plt.xlabel('Condition')
        plt.ylabel('Psychometric scale' if col == 0 else '')
        panel_label(plt.gca(), 'AB'[col])

    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, 'figS4B_wholebrain_psych_heatmap.png'), dpi=200, bbox_inches='tight')


# Table S5 - Sex stratified reproduction of the three main result levels


# %%
