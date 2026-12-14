"""Round-2 checks on stored results (no model is trained).

(a) Does the strength of spatially correlated partition noise predict the winner's curse?
    Per unit: near(<0.8) − far(>1.2) mean residual correlation (results/attenuation) vs winner's curse of each optimizer,
    raw Spearman and partial Spearman controlling log SNR (rank-residual method); hierarchical bootstrap CI.
(b) Sensitivity of the attenuation analysis to the reliability estimator.
(c) Direction of the main effects per dataset (x/4).
Outputs: results/round2/*.csv
"""
import os
import numpy as np, pandas as pd
from scipy import stats

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
RES = os.path.join(REPO, 'results'); OUT = os.path.join(RES, 'round2'); os.makedirs(OUT, exist_ok=True)
T_ = os.path.join(RES, 'tidy')
O = pd.read_csv(f'{T_}/optimizers.csv'); F = pd.read_csv(f'{T_}/fla.csv'); NZ = pd.read_csv(f'{T_}/noise.csv')
TL = pd.read_csv(os.path.join(RES, 'baseline_tpe', 'tpe_long.csv'))
for d in (O, F, NZ):
    d['cond'] = d.dataset + '|' + d.ir_target.astype(str)
SP = pd.read_csv(os.path.join(RES, 'attenuation', 'noise_spatial_correlation_per_unit.csv'))
NB, SEED = 4000, 2026


def partial_spearman(x, y, z):
    rx, ry, rz = (stats.rankdata(v) for v in (x, y, z))
    ex = rx - np.polyval(np.polyfit(rz, rx, 1), rz); ey = ry - np.polyval(np.polyfit(rz, ry, 1), rz)
    return stats.pearsonr(ex, ey)


def hboot_stat(df, fn, seed=SEED):
    rng = np.random.default_rng(seed); g = {ds: {c: gg for c, gg in d.groupby('cond')} for ds, d in df.groupby('dataset')}
    dss = list(g); out = []
    for _ in range(NB):
        parts = []
        for ds in rng.choice(dss, len(dss)):
            for c in rng.choice(list(g[ds]), len(g[ds])):
                gg = g[ds][c]; parts.append(gg.iloc[rng.integers(0, len(gg), len(gg))])
        out.append(fn(pd.concat(parts)))
    return np.nanpercentile(out, [2.5, 97.5])


# ---------------------------------------------------------------- (a) correlated noise → winner's curse
rows = []
base = SP.merge(NZ[['unit', 'snr']], on='unit')
base['log_snr'] = np.log(base.snr.clip(lower=1e-2))
wc = O[['unit', 'optimizer', 'winners_curse']].copy()
wc = pd.concat([wc, TL[TL.metode == 'TPE'][['unit']].assign(optimizer='TPE', winners_curse=TL[TL.metode == 'TPE'].winners_curse.values)]) \
    if 'winners_curse' in TL.columns else wc
for opt in ['RS', 'BFO', 'HHO', 'SMA', 'SMAc', 'TPE']:
    d = base.merge(wc[wc.optimizer == opt][['unit', 'winners_curse']], on='unit').dropna()
    if d.empty:
        continue
    for scheme in ['all', 'cv5x1']:
        dd = d if scheme == 'all' else d[d.scheme == 'cv5x1']
        r_raw, p_raw = stats.spearmanr(dd.near_minus_far, dd.winners_curse)
        r_par, p_par = partial_spearman(dd.near_minus_far.values, dd.winners_curse.values, dd.log_snr.values)
        lo, hi = hboot_stat(dd, lambda x: partial_spearman(x.near_minus_far.values, x.winners_curse.values, x.log_snr.values)[0])
        rows.append(dict(optimizer=opt, units=scheme, n=len(dd), spearman=r_raw, p=p_raw, partial_spearman_logSNR=r_par,
                         p_partial=p_par, partial_ci_lo=lo, partial_ci_hi=hi))
A = pd.DataFrame(rows); A.to_csv(f'{OUT}/a_noise_correlation_vs_winners_curse.csv', index=False)

# ---------------------------------------------------------------- (b) attenuation sensitivity
R1 = pd.read_csv(os.path.join(RES, 'reanalysis', '1a_snr_per_unit.csv'))
var = []
for u in F.unit:
    z = np.load(os.path.join(RES, 'units', f'{u}.npz'))
    var.append(dict(unit=u, V=z['fla_sample_wf1'].astype(float).var(ddof=1), Vw=z['fla_walk_wf1'].astype(float).var(ddof=1)))
D = F.merge(pd.DataFrame(var), on='unit').merge(R1[['unit', 's2_resid', 'icc_c1']], on='unit')


def run_variant(name, rel_fn, drop_conds=()):
    C = D.groupby(['cond', 'scheme'])[['V', 'Vw', 's2_resid', 'icc_c1']].median().reset_index()
    C['rel'], C['relw'] = rel_fn(C)
    Cr = C.pivot(index='cond', columns='scheme', values=['rel', 'relw']); Cr.columns = ['_'.join(c) for c in Cr.columns]
    PA = D.pivot_table(index=['dataset', 'cond', 'run'], columns='scheme', values=['rf_oob_r2', 'fdc', 'rho1']).reset_index()
    PA.columns = ['_'.join(c).strip('_') for c in PA.columns]
    PA = PA.merge(Cr.reset_index(), on='cond'); PA = PA[~PA.cond.isin(drop_conds)]
    q, qw = PA.rel_cv5x3 / PA.rel_cv5x1, PA.relw_cv5x3 / PA.relw_cv5x1
    out = []
    for m, pred in [('rf_oob_r2', PA.rf_oob_r2_cv5x1 * q), ('fdc', PA.fdc_cv5x1 * np.sqrt(q)), ('rho1', PA.rho1_cv5x1 * qw)]:
        obs = PA[f'{m}_cv5x3'] - PA[f'{m}_cv5x1']; pre = pred - PA[f'{m}_cv5x1']
        cm = pd.DataFrame(dict(o=obs, p=pre, c=PA.cond)).groupby('c').mean()
        out.append(dict(variant=name, metric=m, n_pairs=len(PA), obs_median=obs.median(), pred_median=pre.median(),
                        ratio=obs.median() / pre.median(), gap_median=(obs - pre).median(), cond_below=int((cm.o < cm.p).sum()), n_cond=len(cm)))
    return out


clip = lambda lo: (lambda C: ((1 - C.s2_resid / C.V).clip(lo, 1), (1 - C.s2_resid / C.Vw).clip(lo, 1)))
Cbase = D.groupby(['cond', 'scheme'])[['V', 'Vw', 's2_resid']].median().reset_index()
clipped = sorted(set(Cbase.cond[(1 - Cbase.s2_resid / Cbase.V < 0.05) | (1 - Cbase.s2_resid / Cbase.Vw < 0.05)]))
rows = []
rows += run_variant('main (condition median, clip 0.05)', clip(0.05))
rows += run_variant('clip 0.01', clip(0.01))
rows += run_variant('clip 0.10', clip(0.10))
rows += run_variant('drop clipped conditions', clip(0.05), drop_conds=clipped)
rows += run_variant('reliability = ICC(C,1) of noise design', lambda C: (C.icc_c1.clip(0.05, 1), C.icc_c1.clip(0.05, 1)))
SB = pd.DataFrame(rows); SB.to_csv(f'{OUT}/b_attenuation_sensitivity.csv', index=False)
pd.Series(clipped).to_csv(f'{OUT}/b_clipped_conditions.csv', index=False)

# ---------------------------------------------------------------- (c) direction per dataset (x/4)
x = O[O.scheme == 'cv5x1']
P = x.pivot_table(index=['unit', 'dataset', 'cond'], columns='optimizer', values='reeval_cv_wf1').reset_index()
PT = TL.pivot_table(index=['unit', 'dataset', 'cond'], columns='metode', values='reeval_cv_wf1').reset_index()
eff = {'flip SMA': P.SMA - P.SMA_flip, 'flip HHO': P.HHO - P.HHO_flip, 'SMA − RS': P.SMA - P.RS, 'SMA (mirrored) − RS': P.SMA_flip - P.RS,
       'HHO − RS': P.HHO - P.RS, 'SMAc − RS': P.SMAc - P.RS}
rows = []
for k, v in eff.items():
    m = pd.DataFrame(dict(d=v, ds=P.dataset)).groupby('ds').d.median()
    rows.append(dict(effect=k, **{f'median_{a}': b for a, b in m.items()}, datasets_pos=int((m > 0).sum()), datasets_neg=int((m < 0).sum())))
for k, v in {'TPE − RS': PT.TPE - PT.RS, 'TPE (mirrored) − RS': PT.TPE_flip - PT.RS}.items():
    m = pd.DataFrame(dict(d=v, ds=PT.dataset)).groupby('ds').d.median()
    rows.append(dict(effect=k, **{f'median_{a}': b for a, b in m.items()}, datasets_pos=int((m > 0).sum()), datasets_neg=int((m < 0).sum())))
for col in ['rho1', 'rf_oob_r2', 'fdc']:
    pv = F.pivot_table(index=['dataset', 'cond', 'run'], columns='scheme', values=col).reset_index()
    m = pd.DataFrame(dict(d=pv.cv5x3 - pv.cv5x1, ds=pv.dataset)).groupby('ds').d.median()
    rows.append(dict(effect=f'landscape {col}: cv5x3 − cv5x1', **{f'median_{a}': b for a, b in m.items()}, datasets_pos=int((m > 0).sum()), datasets_neg=int((m < 0).sum())))
C3 = pd.DataFrame(rows); C3.to_csv(f'{OUT}/c_direction_per_dataset.csv', index=False)

pd.set_option('display.width', 250)
print(A.round(3).to_string(index=False)); print(); print(SB.round(4).to_string(index=False)); print('clipped:', clipped); print(); print(C3.round(4).to_string(index=False))
