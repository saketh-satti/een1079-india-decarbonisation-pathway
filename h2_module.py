"""
Wind-to-hydrogen sizing for an Indian (Gujarat, Kutch) wind farm supplying an industrial hydrogen user.
Method adapted from the EEN1079 Session 9 practice notebook, itself based on
Gunawan et al. (2020), Energies 13(7) 1798: dispatch order curtailed wind -> exportable wind -> grid,
three operating scenarios, LCOH = discounted cost / discounted H2, size sweep.
Changes for India: monsoon-concentrated wind and curtailment, Indian electricity prices,
short trailer/pipeline distance (co-located with the industrial user).
Synthetic data (seed 42). Costs in EUR as in the paper; INR conversion at an assumed 100 INR/EUR.
python3 h2_module.py <outdir>
"""
import sys, os, json
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import norm

OUT = sys.argv[1] if len(sys.argv) > 1 else 'out'
INR_PER_EUR = 100.0
par = {'mu_we': 47, 'mu_ec': 1.7, 'stack_life': 8, 'min_load': 0.05, 'r': 0.08, 'life': 20,
       'k_we': 2498 / 2, 'k_sr': 874 / 2,                                       # 'future' paper values
       'c_grid': 7.5 / INR_PER_EUR, 'c_ew': 3.0 / INR_PER_EUR, 'c_cw': 1.5 / INR_PER_EUR,   # EUR/kWh
       'water_price': 0.5, 'water_per_kg': 15, 'trailer_cost': 232000, 'trailer_kg': 500,
       'km_cost': 2.03, 'speed': 40, 'load_h': 2}
NAMES = {1: 'Curtailed wind only', 2: 'Available wind', 3: 'Full capacity (grid top-up)'}

def power_curve(v):
    p = np.where((v >= 3) & (v < 12), ((v - 3) / 9) ** 3, 0.0)
    return np.where((v >= 12) & (v <= 25), 1.0, p)

def make_farm(cap, cf, curt, seed=42):
    rng = np.random.default_rng(seed); n = 8760
    z = np.zeros(n); e = rng.standard_normal(n)
    for t in range(1, n): z[t] = .985 * z[t - 1] + np.sqrt(1 - .985 ** 2) * e[t]
    v0 = (-np.log(1 - norm.cdf(z))) ** 0.5
    doy = np.arange(n) // 24
    season = 0.75 + 0.55 * np.exp(-((doy - 200) / 50) ** 2)          # SW monsoon peak
    lo, hi = 2, 25
    for _ in range(50):
        mid = (lo + hi) / 2
        if power_curve(mid * v0 * season).mean() < cf: lo = mid
        else: hi = mid
    apu = power_curve(mid * v0 * season); avail = cap * apu
    event = np.zeros(n, bool); depth = np.zeros(n)
    for t in range(1, n):
        if event[t - 1] and rng.random() > 0.08: event[t] = True; depth[t] = depth[t - 1]
        elif rng.random() < 0.05 * (0.1 + apu[t]) * (1.5 if 150 < doy[t] < 270 else 0.5):
            event[t] = True; depth[t] = rng.beta(1.2, 4)
    raw = event * depth * avail
    k = curt * avail.sum() / raw.sum()
    p_cw = np.minimum(raw * k, avail); p_ew = avail - p_cw
    return avail, p_cw, p_ew

def run_el(size, p_cw, p_ew, scen, par):
    cw = np.minimum(size, p_cw)
    if scen == 1:
        ew = np.zeros_like(p_cw); grid = np.maximum(0, par['min_load'] * size - cw)
    else:
        ew = np.minimum(size - cw, p_ew)
        grid = np.maximum(0, par['min_load'] * size - cw - ew) if scen == 2 else size - cw - ew
    power = cw + ew + grid; h2 = power * 1000 / par['mu_we']
    comp = power * par['mu_ec'] / par['mu_we']
    cw_l = p_cw - cw; ew_l = np.zeros_like(p_cw) if scen == 1 else p_ew - ew
    c_cw = np.minimum(comp, cw_l); c_ew = np.minimum(comp - c_cw, ew_l); c_g = comp - c_cw - c_ew
    return dict(E_cw=(cw + c_cw).sum(), E_ew=(ew + c_ew).sum(), E_grid=(grid + c_g).sum(),
                h2=h2.sum(), cf=power.sum() / (8760 * size))

def lcoh_prod(size, res, par):
    P = size * 1000; yrs = np.arange(1, par['life'] + 1); pv = ((1 + par['r']) ** -yrs).sum()
    c_we = par['k_we'] * P ** 0.925; c_ec = 4948 * P ** 0.66; c_sv = 470 * par['trailer_kg']
    c_me = c_we + c_ec
    capex = c_we + c_ec + c_sv + 0.45 * c_me + 1.5652 * P ** (-0.154) * c_me
    fom = 167.42 * P ** (-0.305) / 1000 * c_we + 0.02 * c_ec + 0.02 * c_sv
    sr = sum(par['k_sr'] * P ** 0.925 / (1 + par['r']) ** y for y in yrs
             if y % par['stack_life'] == 0 and y < par['life'])
    elec = (res['E_cw'] * par['c_cw'] + res['E_ew'] * par['c_ew'] + res['E_grid'] * par['c_grid']) * 1000
    vom = elec + res['h2'] * par['water_per_kg'] / 1000 * par['water_price']
    return (capex + (fom + vom) * pv + sr) / (res['h2'] * pv)

def lcoh_trans(h2y, dist, par):
    yrs = np.arange(1, par['life'] + 1); pv = ((1 + par['r']) ** -yrs).sum()
    trips = h2y / par['trailer_kg']; fill = par['trailer_kg'] / (h2y / 8760)
    n_tr = max(1, int(np.ceil((2 * dist / par['speed'] + par['load_h']) / fill)))
    capex = n_tr * par['trailer_cost']; om = par['km_cost'] * dist * trips * 2
    retest = n_tr * 0.3 * par['trailer_cost'] / (1 + par['r']) ** 10
    return (capex + om * pv + retest) / (h2y * pv)

if __name__ == '__main__':
    cap, dist = 100.0, 15.0
    avail, p_cw, p_ew = make_farm(cap, 0.33, 0.06)
    info = dict(cf=avail.mean() / cap, curt=p_cw.sum() / avail.sum(), curt_GWh=p_cw.sum() / 1000)
    sizes = np.arange(0.5, 60.01, 0.5); rows = []; curves = {}
    for scen in (1, 2, 3):
        prod = np.array([lcoh_prod(s, run_el(s, p_cw, p_ew, scen, par), par) for s in sizes])
        i = np.where(prod <= prod.min() * 1.01)[0][0]
        res = run_el(sizes[i], p_cw, p_ew, scen, par)
        tr = lcoh_trans(res['h2'], dist, par)
        curves[scen] = prod
        rows.append(dict(scenario=NAMES[scen], size_MW=sizes[i], electrolyser_CF=res['cf'],
                         H2_t_per_yr=res['h2'] / 1000, LCOH_prod_EUR=prod[i], LCOH_trans_EUR=tr,
                         LCOH_total_EUR=prod[i] + tr, LCOH_total_INR=(prod[i] + tr) * INR_PER_EUR,
                         grid_share=res['E_grid'] / (res['E_cw'] + res['E_ew'] + res['E_grid'])))
    T = pd.DataFrame(rows); T.round(3).to_csv(os.path.join(OUT, 'h2_results.csv'), index=False)
    # sensitivity on electrolyser energy use and electricity prices for scenario 2
    sens = []
    s2 = T.loc[1, 'size_MW']
    for lab, key, f in (('Energy use ±20 %', 'mu_we', .2), ('Capex ±30 %', 'k_we', .3),
                        ('Wind price ±30 %', 'c_ew', .3), ('Discount rate ±25 %', 'r', .25)):
        v = []
        for g in (1 - f, 1 + f):
            p2 = dict(par); p2[key] = par[key] * g
            r_ = run_el(s2, p_cw, p_ew, 2, p2); v.append(lcoh_prod(s2, r_, p2) + lcoh_trans(r_['h2'], dist, p2))
        sens.append(dict(param=lab, lo=v[0], hi=v[1]))
    pd.DataFrame(sens).round(3).to_csv(os.path.join(OUT, 'h2_sensitivity.csv'), index=False)
    C = ['#257de0', '#f47230', '#00b894']
    plt.rcParams.update({'font.family': 'Liberation Sans', 'font.size': 9, 'axes.spines.top': False,
                         'axes.spines.right': False, 'axes.grid': True, 'grid.color': '#e6e6e6',
                         'legend.frameon': False, 'figure.dpi': 200, 'savefig.bbox': 'tight'})
    fig, ax = plt.subplots(figsize=(6.2, 3.0))
    for scen in (1, 2, 3):
        ax.plot(sizes, curves[scen], color=C[scen - 1], lw=2, label=NAMES[scen])
        r = T.iloc[scen - 1]; ax.plot(r.size_MW, r.LCOH_prod_EUR, 'o', ms=6, color=C[scen - 1],
                                      markeredgecolor='white', markeredgewidth=1.5)
    ax.set_ylim(0, 16); ax.set_xlabel('Electrolyser size, MW (100 MW wind farm)')
    ax.set_ylabel('LCOH production, EUR/kg'); ax.legend(fontsize=8)
    ax.set_title('Electrolyser sizing for an Indian wind farm (synthetic data)', loc='left', fontsize=10)
    fig.savefig(os.path.join(OUT, 'fig10_h2.png')); plt.close(fig)
    json.dump(dict(info=info, table=T.round(3).to_dict(orient='records'), sens=sens), open(os.path.join(OUT, 'h2.json'), 'w'),
              indent=1, default=float)
    print(info); print(T.round(2).to_string()); print(pd.DataFrame(sens).round(2))
