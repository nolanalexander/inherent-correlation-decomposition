"""
Update the RC comparison table with XSR correlation factor and regenerate the convergence figure.
This is a fast partial update that avoids rerunning the full historical simulation.
"""

import pandas as pd
import numpy as np
import os
import logging
import time
import matplotlib.pyplot as plt
from tqdm import tqdm

import helpers as hlp
import risk_calc as rc

hlp.setup_logging('update_comparison_and_convergence')

data_dir = os.path.join('..', 'data')
raw_data_dir = os.path.join(data_dir, 'raw')
proc_data_dir = os.path.join(data_dir, 'processed')
latex_tables_dir = os.path.join('..', 'latex', 'tables')
latex_figures_dir = os.path.join('..', 'latex', 'figures')

hlp.mkdir(proc_data_dir)
hlp.mkdir(latex_tables_dir)
hlp.mkdir(latex_figures_dir)

start_time = time.time()

alpha = 0.99
lookback = 126
leverage = 10
roll_code = 'N:05_0_R'

tickers = [
    f'CL1 {roll_code} Comdty', f'NG1 {roll_code} Comdty', f'C 1 {roll_code} Comdty',
    f'ES1 {roll_code} Index',  f'CF1 {roll_code} Index',  f'XU1 {roll_code} Index',
    f'TY1 {roll_code} Comdty', f'RX1 {roll_code} Comdty', f'JB1 {roll_code} Comdty',
    'CADUSD Curncy', 'EURUSD Curncy', 'JPYUSD Curncy',
]

weights_by_ticker = {
    'CL1 Comdty': -0.05, 'NG1 Comdty': 0.05, 'C 1 Comdty': -0.1,
    'ES1 Index': 0.05, 'CF1 Index': -0.2, 'XU1 Index': 0.1,
    'TY1 Comdty': 0.9, 'RX1 Comdty': -0.9, 'JB1 Comdty': 0.8,
    'CADUSD Curncy': 0.1, 'EURUSD Curncy': 0.15, 'JPYUSD Curncy': 0.1,
}

asset_class_by_ticker = {
    'CL1 Comdty': 'Commodity', 'NG1 Comdty': 'Commodity', 'C 1 Comdty': 'Commodity',
    'ES1 Index': 'Equity', 'CF1 Index': 'Equity', 'XU1 Index': 'Equity',
    'TY1 Comdty': 'Fixed Income', 'RX1 Comdty': 'Fixed Income', 'JB1 Comdty': 'Fixed Income',
    'CADUSD Curncy': 'FX', 'EURUSD Curncy': 'FX', 'JPYUSD Curncy': 'FX',
}

# ============================================================================
# PART 1: Update last_rc_comparison.csv with XSR correlation factor
# ============================================================================
logging.info("Loading price data for XSR computation...")
price_df = pd.read_csv(os.path.join(raw_data_dir, 'icd_prices.csv'), index_col=0, parse_dates=True)
price_df.columns = price_df.columns.str.replace(roll_code + ' ', '')
price_df.columns.name = 'ticker'
tickers_stripped = [t.replace(roll_code + ' ', '') for t in tickers]
price_df = price_df[tickers_stripped]
rets_df = price_df.pct_change(1).iloc[1:]
rets_df = rets_df[rets_df.index <= '2025-08-01']
logging.info(f"Returns shape: {rets_df.shape}")

# Build LS weighted returns for the lookback window
weights_srs = pd.Series({t.replace(roll_code + ' ', ''): w for t, w in weights_by_ticker.items()}) * leverage
ls_weighted_rets_df = rets_df.multiply(weights_srs, axis=1).dropna(how='all')

# Multi-index columns (asset_class, ticker)
ls_mi_cols = pd.MultiIndex.from_tuples(
    [(asset_class_by_ticker[t], t) for t in ls_weighted_rets_df.columns],
    names=['asset_class', 'ticker']
)
ls_weighted_rets_df.columns = ls_mi_cols
ls_lookback_df = ls_weighted_rets_df.iloc[-lookback:].copy()

logging.info("Computing ICD components and XSR correlation factor...")
icd_inher_srs, icd_corr_srs = rc.get_rc_parts(ls_lookback_df, alpha=alpha, lag_adj=True)

# X-sigma-rho correlation factor: rho(r_a, r_p) = cov(w_a*r_a, r_p) / (sigma_{w_a*r_a} * sigma_p)
ls_port_cov_mat = rc.weighted_cov(ls_lookback_df, alpha=alpha, lag_adj=True)
ls_port_vol = rc.weighted_sd(ls_lookback_df.sum(axis=1), alpha=alpha)
ls_asset_vols = pd.Series(np.sqrt(np.diag(ls_port_cov_mat)), index=ls_port_cov_mat.index)
xsr_rho_srs = ls_port_cov_mat.sum(axis=1) / (ls_asset_vols * ls_port_vol)
logging.info(f"XSR correlation factors:\n{xsr_rho_srs}")

# iVol
ivol_srs = rc.get_ivol(ls_lookback_df, alpha=alpha, lag_adj=True)

# MDD from full return history
mdd_dict = {}
for ticker in rets_df.columns:
    cumret = (1 + rets_df[ticker]).cumprod()
    drawdown = (cumret - cumret.cummax()) / cumret.cummax()
    mdd_dict[ticker] = drawdown.min() * 100

icd_parts_df = pd.DataFrame({
    'Inherent RC': icd_inher_srs * 100,
    'Correlation RC': icd_corr_srs * 100,
})
icd_parts_df['RC'] = icd_parts_df['Inherent RC'] + icd_parts_df['Correlation RC']
icd_parts_df = icd_parts_df.droplevel('asset_class')

rc_comparison = icd_parts_df.reset_index().rename(columns={
    'Inherent RC': 'Inh. RC', 'Correlation RC': 'Corr. RC'
})
rc_comparison['XSR Corr'] = rc_comparison['ticker'].map(
    xsr_rho_srs.droplevel('asset_class') if isinstance(xsr_rho_srs.index, pd.MultiIndex) else xsr_rho_srs
)
rc_comparison['iVol'] = rc_comparison['ticker'].map(
    (ivol_srs * 100).droplevel('asset_class') if isinstance(ivol_srs.index, pd.MultiIndex) else ivol_srs * 100
)
rc_comparison['MDD'] = rc_comparison['ticker'].map(mdd_dict)
rc_comparison = rc_comparison[['ticker', 'RC', 'Inh. RC', 'Corr. RC', 'XSR Corr', 'iVol', 'MDD']]

logging.info(f"RC comparison table:\n{rc_comparison}")

for dest in [proc_data_dir, latex_tables_dir]:
    rc_comparison.to_csv(os.path.join(dest, 'last_rc_comparison.csv'), index=False)
    logging.info(f"Saved last_rc_comparison.csv to {dest}")

# ============================================================================
# PART 2: Regenerate convergence figure with bootstrap confidence bands
# ============================================================================
logging.info("Regenerating convergence figure with bootstrap confidence bands...")

n_samples = 500
n_dim = 5
n_bootstrap = 100

mean = np.zeros(n_dim)
cov_mat_true = np.full((n_dim, n_dim), 0.75)
np.fill_diagonal(cov_mat_true, 1)

sigma_p_true = np.sqrt(cov_mat_true.sum().sum())
target = sigma_p_true / n_dim
inherent_target = 1 / sigma_p_true
corr_target = target - inherent_target

window_sizes = np.arange(5, n_samples)

rc_boot_arr   = np.full((n_bootstrap, len(window_sizes), n_dim), np.nan)
inh_boot_arr  = np.full((n_bootstrap, len(window_sizes), n_dim), np.nan)
corr_boot_arr = np.full((n_bootstrap, len(window_sizes), n_dim), np.nan)

for b in tqdm(range(n_bootstrap), desc="Bootstrap replications"):
    np.random.seed(b)
    boot_df = pd.DataFrame(
        np.random.multivariate_normal(mean, cov_mat_true, size=n_samples),
        columns=[f'Asset_{i}' for i in range(1, n_dim + 1)]
    )
    for idx, w in enumerate(window_sizes):
        try:
            sub_df = boot_df.iloc[:w]
            cur_rc = rc.get_rc(sub_df, alpha=1)
            cur_inh, cur_corr = rc.get_rc_parts(sub_df, alpha=1, lag_adj=False)
            rc_boot_arr[b, idx]   = np.array(list(cur_rc))
            inh_boot_arr[b, idx]  = np.array(list(cur_inh))
            corr_boot_arr[b, idx] = np.array(list(cur_corr))
        except Exception:
            pass

rc_total   = rc_boot_arr.sum(axis=2)
inh_total  = inh_boot_arr.sum(axis=2)
corr_total = corr_boot_arr.sum(axis=2)

def _pct(arr: np.ndarray, q: float) -> np.ndarray:
    return np.nanpercentile(arr, q, axis=0)

def _plot_panel(ax: plt.Axes, med: np.ndarray, lo: np.ndarray, hi: np.ndarray,
                pop_target: float, ylabel: str, title: str) -> None:
    ax.fill_between(window_sizes, lo, hi, alpha=0.25, color='steelblue',
                    label='5th–95th pct (bootstrap)')
    ax.plot(window_sizes, med, color='steelblue', linewidth=1.5, label='Median (bootstrap)')
    ax.axhline(y=pop_target * n_dim, color='black', linestyle='--', linewidth=1.2,
               label='Population value')
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.set_ylabel(ylabel, fontsize=11)
    ax.set_xlabel('Sample Count', fontsize=11)
    ax.set_xlim(window_sizes[0], window_sizes[-1])
    ax.legend(loc='upper right', fontsize=9)
    ax.grid(alpha=0.3)

fig, axes = plt.subplots(2, 2, figsize=(14, 12))

_plot_panel(axes[0, 0], _pct(rc_total, 50), _pct(rc_total, 5), _pct(rc_total, 95),
            target, 'Total RC', 'RC Convergence for 5 Synthetic Assets')
_plot_panel(axes[0, 1], _pct(inh_total, 50), _pct(inh_total, 5), _pct(inh_total, 95),
            inherent_target, 'Total Inherent RC', 'Inherent RC Convergence for 5 Synthetic Assets')
axes[1, 0].axis('off')
_plot_panel(axes[1, 1], _pct(corr_total, 50), _pct(corr_total, 5), _pct(corr_total, 95),
            corr_target, 'Total Correlation RC', 'Correlation RC Convergence for 5 Synthetic Assets')

plt.tight_layout()
for dest in [proc_data_dir, latex_figures_dir]:
    path = os.path.join(dest, 'rc_convergence.png')
    plt.savefig(path, dpi=300, bbox_inches='tight')
    logging.info(f"Saved rc_convergence.png to {dest}")
plt.close()

hlp.print_completed_time(start_time, "Comparison table and convergence figure update")
