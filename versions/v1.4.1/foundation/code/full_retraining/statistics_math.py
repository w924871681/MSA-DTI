"""Unchanged original statistical protocols. Routing uses its original 10000-draw multinomial CI."""
import numpy as np
import pandas as pd

def center_bootstrap_ci(df_center, col_new, col_ref, n_boot=4000, seed=20261123):
    """Stratified by platform (E, azure), paired center-level bootstrap 95% CI for relative risk reduction (%)."""
    rng = np.random.default_rng(seed)
    e_df = df_center.loc["E"]
    a_df = df_center.loc["azure"]
    ne, na = len(e_df), len(a_df)
    e_new, e_ref = e_df[col_new].to_numpy(), e_df[col_ref].to_numpy()
    a_new, a_ref = a_df[col_new].to_numpy(), a_df[col_ref].to_numpy()
    ie = rng.integers(0, ne, size=(n_boot, ne))
    ia = rng.integers(0, na, size=(n_boot, na))
    m_new = 0.5 * (e_new[ie].mean(axis=1) + a_new[ia].mean(axis=1))
    m_ref = 0.5 * (e_ref[ie].mean(axis=1) + a_ref[ia].mean(axis=1))
    gains = 100.0 * (1.0 - m_new / m_ref)
    lo, hi = np.percentile(gains, [2.5, 97.5])
    return float(lo), float(hi)

def paired_summary(ev, col_new, col_ref):
    """Dev platform-equalized center-mean risk reduction, dejump (removing best center), and 95% CIs."""
    if col_new == col_ref:
        c = ev.groupby(["stage", "VM"])[[col_new]].mean()
        m_val = float(c.groupby(level=0)[col_new].mean().mean())
        return dict(
            mean_new=m_val, mean_ref=m_val, gain_pct=0.0, ci_lo=0.0, ci_hi=0.0,
            peak_stage="none", peak_VM="none",
            dejump_pct=0.0, dejump_ci_lo=0.0, dejump_ci_hi=0.0,
            E_gain_pct=0.0, azure_gain_pct=0.0, center_wins=0, center_losses=0,
        )
    c = ev.groupby(["stage", "VM"])[[col_new, col_ref]].mean()
    m_new = float(c.groupby(level=0)[col_new].mean().mean())
    m_ref = float(c.groupby(level=0)[col_ref].mean().mean())
    gain = 100.0 * (1.0 - m_new / m_ref)
    ci_lo, ci_hi = center_bootstrap_ci(c, col_new, col_ref)
    # Remove single center with largest benefit (ref - new)
    diff = c[col_ref] - c[col_new]
    peak = diff.idxmax()
    c_drop = c.drop(index=[peak])
    dm_new = float(c_drop.groupby(level=0)[col_new].mean().mean())
    dm_ref = float(c_drop.groupby(level=0)[col_ref].mean().mean())
    dgain = 100.0 * (1.0 - dm_new / dm_ref)
    dci_lo, dci_hi = center_bootstrap_ci(c_drop, col_new, col_ref)
    # Per-platform
    e_gain = 100.0 * (1.0 - float(c.loc["E", col_new].mean()) / float(c.loc["E", col_ref].mean()))
    a_gain = 100.0 * (1.0 - float(c.loc["azure", col_new].mean()) / float(c.loc["azure", col_ref].mean()))
    wins = int((diff > 1e-12).sum())
    losses = int((diff < -1e-12).sum())
    return dict(
        mean_new=m_new, mean_ref=m_ref, gain_pct=gain, ci_lo=ci_lo, ci_hi=ci_hi,
        peak_stage=peak[0], peak_VM=peak[1],
        dejump_pct=dgain, dejump_ci_lo=dci_lo, dejump_ci_hi=dci_hi,
        E_gain_pct=e_gain, azure_gain_pct=a_gain,
        center_wins=wins, center_losses=losses,
    )

def boot_ci_single_cohort(df_proj, col_new, col_ref, n_boot=4000, seed=20261123):
    rng = np.random.default_rng(seed)
    n = len(df_proj)
    a = df_proj[col_new].to_numpy()
    b = df_proj[col_ref].to_numpy()
    ix = rng.integers(0, n, size=(n_boot, n))
    gains = 100.0 * (1.0 - a[ix].mean(axis=1) / b[ix].mean(axis=1))
    lo, hi = np.percentile(gains, [2.5, 97.5])
    return float(lo), float(hi)

def bootstrap(c):
    rng=np.random.default_rng(62011);v=np.zeros((10000,len(c.columns)))
    groups=list(c.groupby(level="stage",sort=True))
    for _,rr in groups:
        a=rr.to_numpy();n=len(a)
        draws=rng.multinomial(n,np.full(n,1/n),size=10000)
        v+=(draws@a)/(n*len(groups))
    return pd.DataFrame(v,columns=c.columns)
