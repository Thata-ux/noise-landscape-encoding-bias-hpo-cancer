"""RQ1 within Cervical (the only dataset spanning both series): log–log OLS with condition-clustered SEs."""
import os, numpy as np, pandas as pd
import statsmodels.formula.api as smf
REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
N = pd.read_csv(os.path.join(REPO, 'results', 'tidy', 'noise.csv'))
os.makedirs(os.path.join(REPO, 'results', 'round2'), exist_ok=True)
rows = []
for name, M in [('Cervical only', N[N.dataset == 'Cervical'].copy()), ('All datasets (FE)', N.copy())]:
    M['log_noise'] = np.log(M.sigma_noise); M['log_signal'] = np.log(M.sigma_signal.clip(lower=1e-6))
    M['log_snr'] = np.log(M.snr.clip(lower=1e-4)); M['log_pos'] = np.log(M.dev_pos); M['log_neg'] = np.log(M.dev_neg)
    M['cv5x3'] = (M.scheme == 'cv5x3').astype(int); M['clu'] = M.dataset + '_' + M.ir_target.astype(str)
    for y in ['log_noise', 'log_signal', 'log_snr']:
        f = f'{y} ~ log_pos + log_neg + cv5x3' + (' + C(dataset)' if 'All' in name else '')
        m = smf.ols(f, M).fit(cov_type='cluster', cov_kwds={'groups': M['clu']})
        ci = m.conf_int()
        for t in ['log_pos', 'log_neg', 'cv5x3']:
            rows.append(dict(model=name, response=y, term=t, beta=m.params[t], ci_lo=ci.loc[t, 0], ci_hi=ci.loc[t, 1], p=m.pvalues[t],
                             n_units=len(M), n_clusters=M.clu.nunique()))
R = pd.DataFrame(rows); R.to_csv(os.path.join(REPO, 'results', 'round2', 'd_rq1_within_cervical.csv'), index=False)
print(R.round(3).to_string(index=False))
print('units with SNR = 0:', int((N.snr <= 0).sum()), N[N.snr <= 0].unit.tolist())
