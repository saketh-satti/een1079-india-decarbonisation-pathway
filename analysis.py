"""
Runs both scenarios, sensitivity, Monte Carlo, wind-to-hydrogen module; writes figures (PNG, 200 dpi),
CSV tables and a JSON of headline numbers.   python3 analysis.py <outdir>
"""
import sys, os, json, copy
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import india_pathway as K

OUT = sys.argv[1] if len(sys.argv) > 1 else 'out'
os.makedirs(OUT, exist_ok=True)
Y = K.YEARS

# ---------- style (reference palette, fixed entity -> slot mapping) ----------
C = ['#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac', '#008a17', '#6a4ce2', '#ec4647']
TEXT, TEXT2, GRID = '#191919', '#666666', '#e6e6e6'
plt.rcParams.update({'font.family': 'Liberation Sans', 'font.size': 9, 'axes.edgecolor': '#bdbdbd',
                     'axes.labelcolor': TEXT, 'xtick.color': TEXT2, 'ytick.color': TEXT2,
                     'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.8,
                     'axes.spines.top': False, 'axes.spines.right': False, 'legend.frameon': False,
                     'lines.linewidth': 2, 'figure.dpi': 200, 'savefig.bbox': 'tight'})
TECH_COL = {'Hydro': C[0], 'Solar PV': C[1], 'Wind': C[2], 'Storage': C[3], 'Firm H2/NH3/gas': C[4],
            'Biomass': C[5], 'Nuclear': C[6], 'Coal': C[7]}
SEC_COL = {'Power (public)': C[0], 'Industry': C[1], 'Captive power': C[2], 'Transport': C[3],
           'Residential': C[4], 'Commercial': C[5], 'Agriculture': C[6], 'Fuel supply': C[7]}

def save(fig, name):
    fig.savefig(os.path.join(OUT, name)); plt.close(fig)

nz = K.run(K.BASE, keep_years=(2025, 2045))
ref = K.run(K.ref_params())
H = {}

# ---------------- headline numbers ----------------
def yr(i): return int(np.where(Y == i)[0][0])
H['inv_2025'] = {k: round(v, 1) for k, v in nz['inv'].items()}
H['total_2025'] = round(float(nz['total'][0]), 1)
H['cum_nz'] = round(K.cumulative(nz['total']), 2)
H['cum_ref'] = round(K.cumulative(ref['total']), 2)
lin = np.clip(nz['total'][0] * (1 - (Y - 2025) / (2065 - 2025)), 0, None)
H['cum_linear'] = round(K.cumulative(lin), 2)
pop = K.BASE['pop_2025']; share = pop / 8200.0
budgets = {'1.5°C (50 %), IGCC 2024': 130, '1.7°C (50 %), AR6 less 2020-24': 850 - 205,
           '2°C (67 %), AR6 less 2020-24': 1150 - 205}
H['pop_share'] = round(share * 100, 3)
H['fair_share'] = {k: round(v * share, 2) for k, v in budgets.items()}
rows = []
for scen, s in (('NZ65', nz), ('REF', ref)):
    for y in (2025, 2030, 2035, 2040, 2045, 2050, 2055, 2060, 2065):
        i = yr(y); r = s['res'][i]
        rows.append(dict(scenario=scen, year=y, requirement_TWh=s['req_total'][i], peak_GW=r['peak'],
                         solar_TWh=r['solar'], wind_TWh=r['wind'], hydro_TWh=r['hydro'], nuclear_TWh=r['nuclear'],
                         bio_TWh=r['bio'], firm_TWh=r['firm'], coal_TWh=r['coal'], import_TWh=r['imp'],
                         export_TWh=r['exp'], curtail_pct=100 * r['curt_share'], VRE_pct=100 * r['vre_share'],
                         clean_pct=100 * r['clean_share'], unserved_pct=100 * r['unserved'] / r['load'],
                         storage_dis_TWh=r['st_dis'], electrolyser_TWh=r['flex'],
                         power_CO2=s['emis_power'][i], total_CO2=s['total'][i],
                         sys_cost_INR_kWh=s['unit_cost'][i], EROI=K.system_eroi(r)))
T = pd.DataFrame(rows)
T.round(2).to_csv(os.path.join(OUT, 'results_by_year.csv'), index=False)
caps = pd.DataFrame({k: v for k, v in nz['caps'].items()}, index=Y)
caps.round(2).to_csv(os.path.join(OUT, 'capacity_NZ65.csv'))
pd.DataFrame({'year': Y, 'NZ65_total': nz['total'], 'REF_total': ref['total'], 'linear': lin,
              'NZ65_power': nz['emis_power'], 'NZ65_BECCS': nz['beccs'],
              **{'NZ65_' + k: v for k, v in nz['emis_nonpower'].items()}}).round(2).to_csv(
    os.path.join(OUT, 'emissions_annual.csv'), index=False)

# ---------------- Fig 1: base-year inventory ----------------
inv = pd.Series(nz['inv']).sort_values()
fig, ax = plt.subplots(figsize=(6.2, 2.8))
ax.barh(inv.index, inv.values, height=0.55, color=C[0])
for i, v in enumerate(inv.values):
    ax.text(v + 0.01 * inv.max(), i, f'{v:.0f}', va='center', color=TEXT, fontsize=8)
ax.set_xlabel('MtCO$_2$ per year (2025 estimate)'); ax.grid(axis='y', visible=False)
ax.set_title(f'Energy-related CO$_2$ by sector, India 2025 (total ≈ {sum(inv):.0f} Mt)', loc='left', fontsize=10)
save(fig, 'fig1_inventory.png')

# ---------------- Fig 2: electricity demand build-up ----------------
dm = nz['dm']; loss_f = 1 / (1 - dm['loss'])
parts = {'Conventional uses (after efficiency)': dm['conv'] * loss_f,
         'Transport (EVs)': dm['el']['Transport'] * loss_f,
         'Industry heat & processes': dm['el']['Industry'] * loss_f,
         'Captive → grid': dm['el']['Captive power'] * loss_f,
         'Buildings & agriculture': (dm['el']['Residential'] + dm['el']['Commercial'] + dm['el']['Agriculture']) * loss_f,
         'Electrolysers (green H$_2$)': dm['req_flex']}
cols = [C[0], C[1], C[2], C[3], C[4], C[5]]
fig, ax = plt.subplots(figsize=(6.4, 3.3))
ax.stackplot(Y, list(parts.values()), labels=list(parts.keys()), colors=cols, edgecolor='white', linewidth=1)
ax.set_ylabel('TWh per year (at generator)'); ax.set_xlim(2025, 2065)
ax.legend(loc='upper left', fontsize=7.5)
ax.set_title('Electricity requirement, proposed pathway (NZ65)', loc='left', fontsize=10)
ax.annotate(f'{nz["req_total"][-1]:.0f} TWh', (2065, nz['req_total'][-1]), xytext=(-40, 4),
            textcoords='offset points', fontsize=8, color=TEXT)
ax.annotate(f'{nz["req_total"][0]:.0f} TWh', (2025, nz['req_total'][0]), xytext=(4, 4),
            textcoords='offset points', fontsize=8, color=TEXT)
save(fig, 'fig2_demand.png')

# ---------------- Fig 3: installed capacity ----------------
cp = nz['caps']
capstack = {'Hydro': cp['hydro'], 'Solar PV': cp['solar'], 'Wind': cp['wind'],
            'Storage': cp['bess_p'] + cp['psp_p'], 'Firm H2/NH3/gas': cp['firm'],
            'Biomass': cp['bio'], 'Nuclear': cp['nuclear'], 'Coal': cp['coal']}
fig, ax = plt.subplots(figsize=(6.4, 3.3))
ax.stackplot(Y, list(capstack.values()), labels=list(capstack.keys()),
             colors=[TECH_COL[k] for k in capstack], edgecolor='white', linewidth=1)
ax.plot(Y, [r['peak'] for r in nz['res']], color=TEXT, lw=1.5, ls='-', label='Peak load (incl. electrolysers)')
ax.set_ylabel('GW'); ax.set_xlim(2025, 2065)
h_, l_ = ax.get_legend_handles_labels(); ax.legend(h_[::-1], l_[::-1], loc='upper left', fontsize=7.5)
ax.set_title('Installed capacity by technology, NZ65', loc='left', fontsize=10)
save(fig, 'fig3_capacity.png')

# ---------------- Fig 4: generation mix ----------------
yrs = [2025, 2030, 2035, 2040, 2045, 2050, 2055, 2060, 2065]
gen = {'Hydro': 'hydro', 'Solar PV': 'solar', 'Wind': 'wind', 'Firm H2/NH3/gas': 'firm',
       'Biomass': 'bio', 'Nuclear': 'nuclear', 'Coal': 'coal'}
fig, ax = plt.subplots(figsize=(6.4, 3.3))
bottom = np.zeros(len(yrs))
for lab, key in gen.items():
    v = np.array([nz['res'][yr(y)][key] - (nz['res'][yr(y)]['curt'] + nz['res'][yr(y)]['exp']) *
                  (nz['res'][yr(y)][key] / max(nz['res'][yr(y)]['vre_gross'], 1e-9) if key in ('solar', 'wind') else 0)
                  for y in yrs])
    ax.bar([str(y) for y in yrs], v, bottom=bottom, color=TECH_COL[lab], width=0.55, label=lab,
           edgecolor='white', linewidth=1)
    bottom += v
for j, y in enumerate(yrs):
    ax.text(j, bottom[j] + 0.015 * bottom.max(), f'{100 * nz["res"][yr(y)]["clean_share"]:.0f}%', ha='center', fontsize=7.5, color=TEXT)
ax.set_ylabel('TWh per year (net of curtailment/export)'); ax.grid(axis='x', visible=False)
h_, l_ = ax.get_legend_handles_labels(); ax.legend(h_[::-1], l_[::-1], loc='upper left', fontsize=7.5)
ax.set_title('Generation mix, NZ65 (label = carbon-free share of load)', loc='left', fontsize=10)
save(fig, 'fig4_generation.png')

# ---------------- Fig 5: hourly dispatch 2045, dry vs monsoon week ----------------
hh = nz['hourly'][2045]
fig, axs = plt.subplots(1, 2, figsize=(7.0, 3.0), sharey=True)
for ax, (start, title) in zip(axs, ((24 * 135, 'Pre-monsoon peak week (May)'), (24 * 196, 'Monsoon week (July)'))):
    sl = slice(start, start + 24 * 7); x = np.arange(24 * 7)
    stdis = hh['storage'].clip(lower=0)[sl]
    layers = [('Nuclear', hh['nuclear'][sl]), ('Coal', hh['coal'][sl]), ('Hydro', hh['hydro'][sl]),
              ('Wind', hh['wind'][sl]), ('Solar PV', hh['solar'][sl]), ('Storage', stdis),
              ('Biomass', hh['bio'][sl]), ('Firm H2/NH3/gas', hh['firm'][sl] + hh['imp'][sl])]
    ax.stackplot(x, [l[1] for l in layers], colors=[TECH_COL[l[0]] for l in layers],
                 labels=[l[0] for l in layers], linewidth=0)
    ax.plot(x, hh['load'][sl], color=TEXT, lw=1.3, label='Load')
    ax.set_title(title, fontsize=9, loc='left'); ax.set_xlabel('hour of week')
    ax.set_xticks(range(0, 169, 24))
axs[0].set_ylabel('GW')
h_, l_ = axs[0].get_legend_handles_labels()
fig.legend(h_[::-1], l_[::-1], loc='lower center', ncol=5, fontsize=7, bbox_to_anchor=(0.5, -0.12))
fig.suptitle('Simulated hourly dispatch in 2045 (synthetic profiles; VRE shown gross of curtailment)',
             x=0.02, ha='left', fontsize=10)
save(fig, 'fig5_dispatch_2045.png')

# ---------------- Fig 6: emissions pathway ----------------
fig, ax = plt.subplots(figsize=(6.4, 3.4))
sec = {'Power (public)': nz['emis_power'], **nz['emis_nonpower']}
ax.stackplot(Y, list(sec.values()), labels=list(sec.keys()), colors=[SEC_COL[k] for k in sec],
             edgecolor='white', linewidth=0.8)
ax.fill_between(Y, nz['beccs'], 0, color='#8c8c8c', label='BECCS (negative)')
ax.plot(Y, ref['total'], color=TEXT, lw=2, label='REF total (current policies)')
ax.plot(Y, lin, color=TEXT2, lw=1.5, ls='--', label='Linear decline benchmark')
ax.axhline(0, color='#999999', lw=0.8)
ax.set_ylabel('MtCO$_2$ per year'); ax.set_xlim(2025, 2065)
ax.legend(loc='upper center', fontsize=7, ncol=4, bbox_to_anchor=(0.5, -0.12))
ax.set_title('Energy-related CO$_2$: NZ65 by sector vs reference', loc='left', fontsize=10)
save(fig, 'fig6_emissions.png')

# ---------------- Fig 7: cumulative vs budgets ----------------
labels = ['NZ65 pathway', 'Linear decline', 'REF (to 2065)'] + [f'Fair share\n{k.split(",")[0]}' for k in budgets]
vals = [H['cum_nz'], H['cum_linear'], H['cum_ref']] + list(H['fair_share'].values())
colr = [C[0], C[0], C[0], C[3], C[3], C[3]]
fig, ax = plt.subplots(figsize=(6.4, 3.0))
ax.bar(labels, vals, color=colr, width=0.55)
for j, v in enumerate(vals): ax.text(j, v + 0.012 * max(vals), f'{v:.1f}', ha='center', fontsize=8, color=TEXT)
ax.set_ylabel('GtCO$_2$, 2025–2065'); ax.grid(axis='x', visible=False); ax.tick_params(axis='x', labelsize=7.5)
ax.set_title('Cumulative emissions vs per-capita share of global budgets', loc='left', fontsize=10)
save(fig, 'fig7_cumulative.png')

# ---------------- LCOE table ----------------
P = K.BASE
lc = []
for tech, cf, fuel in (('solar', .19, 0), ('wind', .30, 0), ('nuclear', .80, .6), ('coal', .60, 3.0),
                       ('bio', .60, 4.5), ('firm', .10, 8.0), ('hydro', .33, 0)):
    lc.append(dict(technology=tech, CF=cf, capex_2025_Cr_per_MW=K.capex_path(P, tech, 2025),
                   LCOE_2025=K.lcoe(P, tech, 2025, cf, fuel), LCOE_2040=K.lcoe(P, tech, 2040, cf, fuel)))
# storage levelised cost per kWh discharged (4h BESS, 1 cycle/day, 88% RTE)
for y in (2025, 2040):
    c = K.capex_path(P, 'bess', y) * 4 * 1e7 / 1e3      # INR per kW (4h)
    ann = c * (K.crf(P['r'], 15) + P['fom']['bess'])
    lc_val = ann / (4 * 365 * 0.88)
    if y == 2025: b25 = lc_val
    else: b40 = lc_val
lc.append(dict(technology='BESS adder (4 h, per kWh shifted)', CF=None, capex_2025_Cr_per_MW=K.capex_path(P, 'bess', 2025) * 4,
               LCOE_2025=b25, LCOE_2040=b40))
LC = pd.DataFrame(lc); LC.round(2).to_csv(os.path.join(OUT, 'lcoe.csv'), index=False)

# ---------------- Fig 8: system cost ----------------
fig, ax = plt.subplots(figsize=(6.4, 3.0))
ax.plot(Y, nz['unit_cost'], color=C[0], label='NZ65'); ax.plot(Y, ref['unit_cost'], color=C[1], label='REF')
ax.text(2060, nz['unit_cost'][yr(2060)] - 0.25, 'NZ65', ha='center', fontsize=8, color=TEXT)
ax.text(2060, ref['unit_cost'][yr(2060)] + 0.12, 'REF', ha='center', fontsize=8, color=TEXT)
ax.set_ylabel('INR per kWh (2025 real)'); ax.set_xlim(2025, 2065); ax.set_ylim(0, None)
ax.legend(loc='lower left', fontsize=8)
ax.set_title('Average annualised power-system cost per kWh supplied', loc='left', fontsize=10)
save(fig, 'fig8_cost.png')
H['cost'] = {'NZ65_2025': round(nz['unit_cost'][0], 2), 'NZ65_2040': round(nz['unit_cost'][yr(2040)], 2),
             'NZ65_2065': round(nz['unit_cost'][-1], 2), 'REF_2040': round(ref['unit_cost'][yr(2040)], 2),
             'REF_2065': round(ref['unit_cost'][-1], 2)}
disc = (1 + P['r']) ** -(Y - 2025)
H['npv_cost_lakh_cr'] = {'NZ65': round((nz['cost'] * disc).sum() / 1e5, 1),
                         'REF': round((ref['cost'] * disc).sum() / 1e5, 1)}
H['npv_per_kwh'] = {'NZ65': round((nz['cost'] * disc).sum() * 1e7 / ((nz['req_total'] * disc).sum() * 1e9), 2),
                    'REF': round((ref['cost'] * disc).sum() * 1e7 / ((ref['req_total'] * disc).sum() * 1e9), 2)}
# abatement cost (power + avoided carbon), cumulative CO2 avoided
H['co2_avoided_Gt'] = round(H['cum_ref'] - H['cum_nz'], 2)

# ---------------- Sensitivity (one at a time) ----------------
def metric(p):
    o = K.run(p)
    d = (1 + p['r']) ** -(Y - 2025)
    return K.cumulative(o['total']), (o['cost'] * d).sum() * 1e7 / ((o['req_total'] * d).sum() * 1e9)
base_cum, base_cost = K.cumulative(nz['total']), H['npv_per_kwh']['NZ65']
cases = []
def case(label, lo_fn, hi_fn):
    pl, ph = copy.deepcopy(K.BASE), copy.deepcopy(K.BASE); lo_fn(pl); hi_fn(ph)
    cl, kl = metric(pl); ch, kh = metric(ph)
    cases.append(dict(param=label, cum_lo=cl, cum_hi=ch, cost_lo=kl, cost_hi=kh))
def scale(path, f):
    def fn(p):
        d = p
        for k in path[:-1]: d = d[k]
        d[path[-1]] = d[path[-1]] * f
    return fn
case('Solar capex ±30 %', scale(['capex', 'solar'], .7), scale(['capex', 'solar'], 1.3))
case('Wind capex ±30 %', scale(['capex', 'wind'], .7), scale(['capex', 'wind'], 1.3))
case('BESS capex ±30 %', scale(['bess_e_capex'], .7), scale(['bess_e_capex'], 1.3))
case('Nuclear capex ±30 %', scale(['capex', 'nuclear'], .7), scale(['capex', 'nuclear'], 1.3))
case('Discount rate 6 % / 11 %', lambda p: p.update(r=.06), lambda p: p.update(r=.11))
case('Coal fuel price ±30 %', lambda p: p['fuel'].update(coal=2.1), lambda p: p['fuel'].update(coal=3.9))
def gfuel(f):
    return lambda p: p.update(green_fuel={k: v * f for k, v in p['green_fuel'].items()})
case('Green H2/NH3 fuel price ±30 %', gfuel(.7), gfuel(1.3))
case('Implementation delay 0 / +5 yr', lambda p: None, lambda p: p.update(delay=5))
def egrowth(f):
    return lambda p: p.update(elec_growth={k: v * f for k, v in p['elec_growth'].items()})
case('Conventional demand growth ±20 %', egrowth(.8), egrowth(1.2))
case('Carbon price 0 / INR 2,000 per t', lambda p: None, lambda p: p.update(carbon_price=2000))
S = pd.DataFrame(cases); S.round(3).to_csv(os.path.join(OUT, 'sensitivity.csv'), index=False)

fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.4), sharey=True)
S2 = S.assign(span=(S.cost_hi - S.cost_lo).abs()).sort_values('span')
for ax, (lo, hi, base, xl) in zip(axs, (('cost_lo', 'cost_hi', base_cost, 'Levelised system cost, INR/kWh'),
                                        ('cum_lo', 'cum_hi', base_cum, 'Cumulative CO$_2$ 2025–65, Gt'))):
    for j, (_, r) in enumerate(S2.iterrows()):
        ax.barh(j, r[lo] - base, left=base, color=C[0], height=0.5, label='low case' if j == 0 else None)
        ax.barh(j, r[hi] - base, left=base, color=C[1], height=0.5, label='high case' if j == 0 else None)
    ax.axvline(base, color=TEXT, lw=1); ax.set_xlabel(xl, fontsize=8); ax.grid(axis='y', visible=False)
axs[0].set_yticks(range(len(S2))); axs[0].set_yticklabels(S2.param, fontsize=7.5)
axs[0].legend(fontsize=7, loc='lower right')
fig.suptitle('One-at-a-time sensitivity of the NZ65 pathway', x=0.02, ha='left', fontsize=10)
save(fig, 'fig9_tornado.png')

# ---------------- Monte Carlo ----------------
rng = np.random.default_rng(K.SEED)
N = 100; mc = []
for n in range(N):
    p = copy.deepcopy(K.BASE)
    for t in ('solar', 'wind', 'nuclear'):
        p['capex'][t] *= rng.triangular(.75, 1, 1.3)
    p['bess_e_capex'] *= rng.triangular(.7, 1, 1.3)
    p['r'] = rng.triangular(.06, .08, .11)
    p['fuel']['coal'] *= rng.triangular(.8, 1, 1.3)
    p['green_fuel'] = {k: v * rng.triangular(.7, 1, 1.4) for k, v in p['green_fuel'].items()}
    p['delay'] = int(rng.choice([0, 0, 0, 1, 2, 3, 5]))
    g = rng.triangular(.8, 1, 1.2); p['elec_growth'] = {k: v * g for k, v in p['elec_growth'].items()}
    inv_f = rng.normal(1, 0.075)               # +/-15 % (2 sigma) base-year inventory uncertainty
    cum, cost = metric(p)
    mc.append(dict(cum=cum * inv_f, cost=cost))
MC = pd.DataFrame(mc); MC.round(3).to_csv(os.path.join(OUT, 'montecarlo.csv'), index=False)
H['mc'] = {'n': N, 'cum_p5': round(MC.cum.quantile(.05), 2), 'cum_p50': round(MC.cum.median(), 2),
           'cum_p95': round(MC.cum.quantile(.95), 2), 'cost_p5': round(MC.cost.quantile(.05), 2),
           'cost_p50': round(MC.cost.median(), 2), 'cost_p95': round(MC.cost.quantile(.95), 2)}

# ---------------- EROI ----------------
H['eroi'] = {y: round(K.system_eroi(nz['res'][yr(y)]), 1) for y in yrs}
H['eroi_ref'] = {y: round(K.system_eroi(ref['res'][yr(y)]), 1) for y in yrs}
H['sens_base'] = {'cum': round(base_cum, 2), 'cost': round(base_cost, 2)}
H['sensitivity'] = S.round(2).to_dict(orient='records')
H['lcoe'] = LC.round(2).to_dict(orient='records')
H['table'] = T.round(1).to_dict(orient='records')
H['phase_capacity'] = {int(y): {k: round(float(v[yr(y)]), 1) for k, v in nz['caps'].items()} for y in yrs}
H['non_power_2065'] = {k: round(float(v[-1]), 2) for k, v in nz['emis_nonpower'].items()}
H['beccs_2065'] = round(float(nz['beccs'][-1]), 2)
H['total_series'] = {int(y): round(float(nz['total'][yr(y)]), 1) for y in yrs}
H['ref_series'] = {int(y): round(float(ref['total'][yr(y)]), 1) for y in yrs}
H['h2_twh'] = {int(y): round(float(nz['dm']['req_flex'][yr(y)]), 1) for y in yrs}
H['ccs_2065'] = round(float(nz['dm']['ccs']['Industry'][-1]), 2)
json.dump(H, open(os.path.join(OUT, 'headline.json'), 'w'), indent=1, default=float)
print(json.dumps({k: H[k] for k in ('inv_2025', 'total_2025', 'cum_nz', 'cum_ref', 'cum_linear', 'fair_share',
                                    'cost', 'npv_cost_lakh_cr', 'npv_per_kwh', 'mc', 'eroi', 'eroi_ref',
                                    'beccs_2065', 'ccs_2065', 'h2_twh')}, indent=1, default=float))
