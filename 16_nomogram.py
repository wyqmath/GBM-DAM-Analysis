"""
TODO-15: Nomogram construction
Risk score + clinical variables (Age, Gender, IDH) combined prediction model
"""
import matplotlib
matplotlib.use('Agg')

import os
import zipfile
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.ticker import FixedLocator, FixedFormatter
from lifelines import CoxPHFitter, KaplanMeierFitter
from dcurves import dca

warnings.filterwarnings("ignore")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, 'data')
RESULT_DIR = os.path.join(BASE_DIR, 'results', 'Nomogram')
STEP3_DIR = os.path.join(BASE_DIR, 'results', 'step3_Prognostic_Model')
STEP4_DIR = os.path.join(BASE_DIR, 'results', 'step4_External_Validation')
os.makedirs(RESULT_DIR, exist_ok=True)

DPI = 600
N_BOOTSTRAP = 1000
RANDOM_STATE = 42
TIME_POINTS_YEARS = [0.5, 1, 1.5]
COVARIATES = ['RiskScore', 'Age', 'Gender', 'IDH']

np.random.seed(RANDOM_STATE)


def load_tcga_data():
    rs = pd.read_csv(os.path.join(STEP3_DIR, 'TCGA_RiskScore_Result.csv'))
    rs = rs.rename(columns={'Unnamed: 0': 'sample_id'})
    rs['sample_id_15'] = rs['sample_id'].str[:15]
    rs = rs.drop_duplicates(subset='sample_id_15', keep='first')

    clin_path = os.path.join(DATA_DIR, 'GBM_clinicalMatrix')
    clin = pd.read_csv(clin_path, sep='\t')
    clin = clin.rename(columns={'sampleID': 'sample_id_15'})
    merged = rs.merge(clin, on='sample_id_15', how='left')

    df = pd.DataFrame()
    df['OS'] = merged['OS'].values
    df['OS_time'] = merged['OS.time'].values
    df['RiskScore'] = merged['Risk_Score'].values
    df['Age'] = pd.to_numeric(merged['CDE_DxAge'], errors='coerce')
    df['Gender'] = (merged['gender'] == 'MALE').astype(float)
    df['IDH'] = np.nan
    df.loc[merged['G_CIMP_STATUS'].values == 'G-CIMP', 'IDH'] = 1.0
    df.loc[merged['G_CIMP_STATUS'].values == 'NON G-CIMP', 'IDH'] = 0.0

    df = df.dropna(subset=['OS', 'OS_time', 'RiskScore'])
    df = df[df['OS_time'] > 0].reset_index(drop=True)
    print(f"  TCGA: N={len(df)}, complete cases={df[COVARIATES].dropna().shape[0]}")
    return df


def load_cgga_data():
    rs = pd.read_csv(os.path.join(STEP4_DIR, 'CGGA_RiskScore_Result.csv'), index_col=0)

    clin_zip = os.path.join(DATA_DIR, 'CGGA.mRNAseq_693_clinical.20200506.txt.zip')
    with zipfile.ZipFile(clin_zip, 'r') as z:
        target = [f for f in z.namelist() if f.endswith('.txt') and not f.startswith('__')][0]
        with z.open(target) as f:
            clin = pd.read_csv(f, sep='\t')
    clin = clin.set_index('CGGA_ID')

    common = rs.index.intersection(clin.index)
    df = pd.DataFrame(index=range(len(common)))
    df['OS'] = rs.loc[common, 'OS'].values
    df['OS_time'] = rs.loc[common, 'OS.time'].values
    df['RiskScore'] = rs.loc[common, 'RiskScore'].values
    df['Age'] = pd.to_numeric(clin.loc[common, 'Age'], errors='coerce').values
    df['Gender'] = (clin.loc[common, 'Gender'].str.strip() == 'Male').astype(float).values

    idh_raw = clin.loc[common, 'IDH_mutation_status'].astype(str)
    df['IDH'] = np.nan
    df.loc[idh_raw.str.contains('Wildtype', case=False, na=False).values, 'IDH'] = 0.0
    df.loc[idh_raw.str.contains('Mutant', case=False, na=False).values, 'IDH'] = 1.0

    df = df.dropna(subset=['OS', 'OS_time', 'RiskScore'])
    df = df[df['OS_time'] > 0].reset_index(drop=True)
    print(f"  CGGA: N={len(df)}, complete cases={df[COVARIATES].dropna().shape[0]}")
    return df


def fit_nomogram_cox(df):
    """Fit multivariate Cox model for nomogram."""
    cols = ['OS', 'OS_time'] + COVARIATES
    complete = df[cols].dropna()
    complete = complete[complete['OS_time'] > 0].reset_index(drop=True)
    print(f"    Fitting Cox model with N={len(complete)}")

    cph = CoxPHFitter()
    cph.fit(complete, duration_col='OS_time', event_col='OS')
    print(cph.summary[['coef', 'exp(coef)', 'p']])
    return cph, complete


VAR_DISPLAY = {
    'RiskScore': 'Risk Score',
    'Age': 'Age (years)',
    'Gender': 'Gender',
    'IDH': 'IDH Status',
}


def compute_nomogram_points(cph, df):
    """Compute point scales for each variable in the nomogram."""
    coefs = cph.params_
    var_names = list(coefs.index)

    var_scales = {}
    for var in var_names:
        beta = coefs[var]
        if var == 'Gender':
            tick_values = np.array([0.0, 1.0])
            tick_labels = ['Female', 'Male']
        elif var == 'IDH':
            tick_values = np.array([0.0, 1.0])
            tick_labels = ['Wildtype', 'Mutant']
        elif var == 'Age':
            vmin = int(np.floor(df[var].min() / 10) * 10)
            vmax = int(np.ceil(df[var].max() / 10) * 10)
            tick_values = np.arange(vmin, vmax + 1, 10, dtype=float)
            tick_labels = [str(int(v)) for v in tick_values]
        else:
            vmin, vmax = df[var].min(), df[var].max()
            tick_values = np.linspace(vmin, vmax, 6)
            tick_labels = [f'{v:.2f}' for v in tick_values]

        raw = beta * tick_values
        var_scales[var] = {
            'tick_values': tick_values,
            'tick_labels': tick_labels,
            'raw_scores': raw,
        }

    max_range = max(
        abs(s['raw_scores'].max() - s['raw_scores'].min())
        for s in var_scales.values()
    )
    point_scale = 100.0 / max_range

    for var in var_names:
        s = var_scales[var]
        shifted = s['raw_scores'] - s['raw_scores'].min()
        s['points'] = shifted * point_scale
        s['max_points'] = s['points'].max()

    total_max = sum(s['max_points'] for s in var_scales.values())
    return var_scales, point_scale, total_max


def compute_survival_at_total_points(cph, df, var_scales, point_scale,
                                      total_max, time_points_days):
    """Map total points to predicted survival probabilities."""
    coefs = cph.params_
    var_names = list(coefs.index)

    lp_min = sum(coefs[v] * var_scales[v]['tick_values'].min() for v in var_names)
    lp_mean = sum(coefs[v] * df[v].mean() for v in var_names)

    baseline_sf = cph.baseline_survival_

    total_points_arr = np.linspace(0, total_max, 300)
    surv_dict = {}
    for t_days in time_points_days:
        idx = baseline_sf.index.searchsorted(t_days)
        idx = min(idx, len(baseline_sf) - 1)
        s0 = baseline_sf.iloc[idx].values[0]

        probs = []
        for tp in total_points_arr:
            lp_uncentered = tp / point_scale + lp_min
            lp_centered = lp_uncentered - lp_mean
            prob = s0 ** np.exp(lp_centered)
            probs.append(max(0, min(1, prob)))
        surv_dict[t_days] = np.array(probs)

    return total_points_arr, surv_dict


def _fmt_time(yr):
    if yr == int(yr):
        return f'{int(yr)}-yr'
    return f'{int(yr * 12)}-mo'


def draw_nomogram(cph, df, time_points_years=TIME_POINTS_YEARS):
    """Draw publication-ready Cox nomogram."""
    var_names = list(cph.params_.index)
    time_days = [yr * 365 for yr in time_points_years]

    var_scales, point_scale, total_max = compute_nomogram_points(cph, df)
    tp_arr, surv_dict = compute_survival_at_total_points(
        cph, df, var_scales, point_scale, total_max, time_days
    )

    n_rows = len(var_names) + 3  # Points + variables + Total Points + Survival
    fig, axes = plt.subplots(n_rows, 1, figsize=(14, n_rows * 1.4 + 2),
                              gridspec_kw={'hspace': 0.6})

    def setup_axis(ax, label):
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.spines['left'].set_visible(False)
        ax.set_yticks([])
        ax.set_ylabel(label, fontsize=11, rotation=0, ha='right', va='center',
                       labelpad=15)

    # Row 0: Points ruler (0 to 100)
    ax = axes[0]
    setup_axis(ax, 'Points')
    ticks = np.arange(0, 101, 10)
    ax.set_xlim(0, 100)
    ax.set_xticks(ticks)
    ax.set_xticklabels([str(int(t)) for t in ticks], fontsize=8)
    ax.tick_params(axis='x', direction='out', length=5)

    # Rows 1..N: Variables (each within 0-100 point range)
    for i, var in enumerate(var_names):
        ax = axes[i + 1]
        setup_axis(ax, VAR_DISPLAY.get(var, var))
        s = var_scales[var]

        ax.set_xlim(0, 100)
        ax.set_xticks(s['points'])
        ax.set_xticklabels(s['tick_labels'], fontsize=8)
        ax.tick_params(axis='x', direction='out', length=5)

        ax.plot([s['points'].min(), s['points'].max()], [0, 0],
                'k-', linewidth=1.5, clip_on=False)

    # Total Points row (0 to total_max)
    ax = axes[len(var_names) + 1]
    setup_axis(ax, 'Total Points')
    ax.set_xlim(0, total_max)
    tp_ticks = np.arange(0, total_max + 1, max(10, round(total_max / 10 / 10) * 10))
    ax.set_xticks(tp_ticks[tp_ticks <= total_max])
    ax.set_xticklabels([str(int(t)) for t in tp_ticks[tp_ticks <= total_max]], fontsize=8)
    ax.tick_params(axis='x', direction='out', length=5)

    # Survival probability rows (mapped to total_max scale)
    ax = axes[len(var_names) + 2]
    ax.set_xlim(0, total_max)
    setup_axis(ax, '\n'.join([f'{_fmt_time(yr)} Surv' for yr in time_points_years]))

    surv_ticks_values = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
    for yr_idx, (yr, t_days) in enumerate(zip(time_points_years, time_days)):
        probs = surv_dict[t_days]
        color = ['#00A087', '#3C5488', '#F39B7F'][yr_idx % 3]
        for sv in surv_ticks_values:
            matches = np.where(np.diff(np.sign(probs - sv)))[0]
            if len(matches) > 0:
                tp_at_sv = tp_arr[matches[0]]
                y_offset = -0.3 * yr_idx
                ax.plot(tp_at_sv, y_offset, '|', color=color, markersize=8, markeredgewidth=1.5)
                ax.text(tp_at_sv, y_offset - 0.15, f'{sv:.1f}', ha='center', va='top',
                        fontsize=6, color=color)

    for yr_idx, yr in enumerate(time_points_years):
        color = ['#00A087', '#3C5488', '#F39B7F'][yr_idx % 3]
        ax.text(total_max * 1.02, -0.3 * yr_idx, _fmt_time(yr),
                fontsize=8, color=color, va='center')

    ax.set_xticks([])
    ax.spines['bottom'].set_visible(False)

    fig.subplots_adjust(left=0.15, right=0.92)
    fig.suptitle('Nomogram for Overall Survival Prediction', fontsize=13,
                 fontweight='bold', y=0.98)
    return fig


def plot_calibration(cph, df, time_points_years, label, ax):
    """Plot calibration curve for the nomogram (multivariate Cox) model."""
    colors = {0.5: '#888888', 1: '#00A087', 1.5: '#3C5488'}
    complete = df[['OS', 'OS_time'] + COVARIATES].dropna()

    for yr in time_points_years:
        days = yr * 365
        if days >= complete['OS_time'].max():
            continue

        predicted = cph.predict_survival_function(
            complete[COVARIATES], times=[days]
        ).values.ravel()

        n_bins = 5
        bin_edges = np.percentile(predicted, np.linspace(0, 100, n_bins + 1))
        bin_edges[-1] += 0.01
        bin_labels = np.clip(np.digitize(predicted, bin_edges) - 1, 0, n_bins - 1)

        pred_means, obs_means = [], []
        for b in range(n_bins):
            mask = bin_labels == b
            if mask.sum() < 5:
                continue
            pred_means.append(predicted[mask].mean())
            kmf = KaplanMeierFitter()
            kmf.fit(complete.loc[mask, 'OS_time'], event_observed=complete.loc[mask, 'OS'])
            obs_means.append(kmf.survival_function_at_times(days).values[0])

        if len(pred_means) > 1:
            ax.plot(pred_means, obs_means, 'o-', color=colors.get(yr, 'gray'),
                    label=_fmt_time(yr), markersize=6, linewidth=1.5)

    ax.plot([0, 1], [0, 1], 'k--', alpha=0.5, linewidth=1)
    ax.set_xlabel('Predicted Survival Probability', fontsize=10)
    ax.set_ylabel('Observed Survival Probability', fontsize=10)
    ax.set_title(f'Calibration Curve ({label})', fontsize=11, fontweight='bold')
    ax.legend(loc='lower right', frameon=False)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.spines['right'].set_visible(False)
    ax.spines['top'].set_visible(False)
    ax.set_aspect('equal')


def plot_dca_comparison(df, cph, label, ax):
    """Plot DCA comparing nomogram vs risk score alone using 1-year death probability."""
    complete = df[['OS', 'OS_time'] + COVARIATES].dropna().copy()
    time_cutoff = 365

    complete['outcome'] = 0
    complete.loc[(complete['OS'] == 1) & (complete['OS_time'] <= time_cutoff), 'outcome'] = 1
    complete = complete[~((complete['OS'] == 0) & (complete['OS_time'] < time_cutoff))].copy()

    if len(complete) < 20:
        ax.text(0.5, 0.5, 'Insufficient data', ha='center', va='center',
                transform=ax.transAxes)
        return

    surv_nomo = cph.predict_survival_function(
        complete[COVARIATES], times=[time_cutoff]
    )
    complete['Nomogram'] = 1 - surv_nomo.values.ravel()

    cph_rs = CoxPHFitter()
    rs_data = complete[['OS', 'OS_time', 'RiskScore']].copy()
    cph_rs.fit(rs_data, duration_col='OS_time', event_col='OS')
    surv_rs = cph_rs.predict_survival_function(
        complete[['RiskScore']], times=[time_cutoff]
    )
    complete['RiskScoreModel'] = 1 - surv_rs.values.ravel()

    try:
        dca_result = dca(
            data=complete, outcome='outcome',
            modelnames=['RiskScoreModel', 'Nomogram'],
            thresholds=np.arange(0, 0.81, 0.01)
        )
        style = {
            'Nomogram': ('#E64B35', '-', 'Nomogram'),
            'RiskScoreModel': ('#3C5488', '-', 'Risk Score Alone'),
            'all': ('gray', '--', 'Treat All'),
            'none': ('black', ':', 'Treat None'),
        }
        for model_name, (color, ls, disp) in style.items():
            d = dca_result[dca_result['model'] == model_name]
            if len(d) > 0:
                ax.plot(d['threshold'], d['net_benefit'], color=color,
                        linestyle=ls, linewidth=2, label=disp)
    except Exception as e:
        print(f"    dcurves failed for {label}: {e}")

    ax.set_xlabel('Threshold Probability', fontsize=10)
    ax.set_ylabel('Net Benefit', fontsize=10)
    ax.set_title(f'Decision Curve Analysis ({label})', fontsize=11, fontweight='bold')
    ax.legend(loc='upper right', frameon=False, fontsize=9)
    ax.set_xlim(0, 0.8)
    ax.spines['right'].set_visible(False)
    ax.spines['top'].set_visible(False)


if __name__ == '__main__':
    print("=" * 65)
    print("Nomogram Construction (TODO-15)")
    print("Risk Score + Age + Gender + IDH Status")
    print("=" * 65)

    # Load data
    print("\nLoading data...")
    tcga = load_tcga_data()
    cgga = load_cgga_data()

    # Fit Cox model on TCGA (training set)
    print("\n[1/4] Fitting multivariate Cox model (TCGA)...")
    cph_tcga, tcga_complete = fit_nomogram_cox(tcga)

    # Fit Cox model on CGGA for external calibration
    print("\n[2/4] Fitting multivariate Cox model (CGGA)...")
    cph_cgga, cgga_complete = fit_nomogram_cox(cgga)

    # Draw nomogram (TCGA model)
    print("\n[3/4] Drawing nomogram...")
    fig_nomo = draw_nomogram(cph_tcga, tcga_complete)
    nomo_path = os.path.join(RESULT_DIR, 'FigS9_Nomogram.png')
    fig_nomo.savefig(nomo_path, dpi=DPI, bbox_inches='tight')
    plt.close(fig_nomo)
    print(f"  -> Saved: {nomo_path}")

    # Calibration + DCA (2x2 panel)
    print("\n[4/4] Calibration curves and DCA...")
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))

    plot_calibration(cph_tcga, tcga_complete, TIME_POINTS_YEARS, 'TCGA', axes[0, 0])
    plot_calibration(cph_cgga, cgga_complete, TIME_POINTS_YEARS, 'CGGA', axes[0, 1])
    plot_dca_comparison(tcga, cph_tcga, 'TCGA', axes[1, 0])
    plot_dca_comparison(cgga, cph_cgga, 'CGGA', axes[1, 1])

    plt.tight_layout()
    val_path = os.path.join(RESULT_DIR, 'FigS10_Nomogram_Validation.png')
    fig.savefig(val_path, dpi=DPI, bbox_inches='tight')
    plt.close(fig)
    print(f"  -> Saved: {val_path}")

    # Save Cox model summary
    summary_path = os.path.join(RESULT_DIR, 'Nomogram_Cox_Summary.csv')
    cph_tcga.summary.to_csv(summary_path)
    print(f"  -> Saved: {summary_path}")

    print(f"\nAll outputs saved to: {RESULT_DIR}")
