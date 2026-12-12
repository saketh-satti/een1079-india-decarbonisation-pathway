"""
India energy-system decarbonisation pathway model (EEN1079 Assignment II)

Transparent spreadsheet-style model written in Python:
  1. Base-year (2025) energy CO2 inventory by sector (BTR-1 2022 values grown to 2025)
  2. Demand module: sectoral fossil final energy, electrification, hydrogen, bio
  3. Supply module: capacity trajectories by technology (input assumptions)
  4. Hourly dispatch (8760 h, single national node) for every year 2025-2065 on synthetic profiles
  5. Emissions, cumulative emissions, fair-share carbon budget comparison
  6. Techno-economics: LCOE by technology, annualised system cost, EROI
  7. Sensitivity (one-at-a-time) and Monte Carlo uncertainty
Two scenarios: REF (current policies / CEA 2035-36 plan) and NZ65 (proposed pathway, net-zero CO2 by 2065).

Units: power GW, energy TWh, emissions MtCO2, money INR (2025 real), 1 Cr = 1e7 INR.
Run:  python3 analysis.py <output_dir>
Tested with Python 3.13, numpy 2.5, pandas 3.0, scipy 1.18, matplotlib 3.11. Random seed fixed (SEED=42).
"""
import sys, os, json, copy
import numpy as np
import pandas as pd

SEED = 42
YEARS = np.arange(2025, 2066)
H = 8760
END = int(YEARS[-1]) + 1

# ---------------------------------------------------------------------------
# 1. BASE-YEAR INVENTORY  (India BTR-1, 2022, energy sector, MtCO2e)
# ---------------------------------------------------------------------------
# 1.A.1 energy industries 1,482.5 = public power + captive power (assumed 210) + refining/solid fuels (assumed 90)
# 1.A.4 other sectors 146.6 split (assumed) residential 88 / commercial 16 / agriculture 42.6
BTR_2022 = {'Industry': 435.67, 'Captive power': 210.0, 'Transport': 369.53,
            'Residential': 88.0, 'Commercial': 16.0, 'Agriculture': 42.64,
            'Fuel supply': 90.0 + 39.90 + 17.83}      # refining & solid fuels + fugitive (1.B) + 1.A.5
GROWTH_22_25 = {'Industry': 0.05, 'Captive power': 0.04, 'Transport': 0.06,
                'Residential': 0.03, 'Commercial': 0.05, 'Agriculture': 0.02, 'Fuel supply': 0.03}
# fuel emission factors tCO2/TJ (IPCC 2006 defaults) used to convert to final energy
EF_FUEL = {'Industry': 94.6*0.6+74.1*0.25+56.1*0.15,   # coal/pet-coke, oil, gas mix
           'Captive power': 94.6, 'Transport': 72.0, 'Residential': 63.1,
           'Commercial': 65.0, 'Agriculture': 74.1}
END_USE = ['Industry', 'Captive power', 'Transport', 'Residential', 'Commercial', 'Agriculture']

def base_inventory(power_2025):
    inv = {'Power (public)': power_2025}
    for s, g in GROWTH_22_25.items():
        inv[s] = BTR_2022[s] * (1 + g) ** 3
    return inv

# ---------------------------------------------------------------------------
# 2. PARAMETERS (scenario-dependent)
# ---------------------------------------------------------------------------
def logistic(y, mid, k, top):
    return top / (1 + np.exp(-k * (y - mid)))

def interp_sched(sched, years=YEARS):
    ks = sorted(sched)
    return np.interp(years, ks, [sched[k] for k in ks])

BASE = dict(
    pop_2025=1464.0,               # million
    req_2025=1694.0,               # TWh energy requirement FY2024-25
    loss_2025=0.15, loss_2040=0.10,
    elec_growth={2025: .055, 2030: .05, 2040: .035, 2050: .02, 2060: .01, 2065: .01},
    eff_saving_2040=0.12,          # share of conventional demand avoided by efficiency
    coal_ef=0.95,                  # tCO2/MWh sent out
    gas_ef=0.40,
    grid_ef_2025=0.0, grid_ef_zero=2070,     # imports = Bhutan/Nepal hydro (zero carbon)
    # sector service growth (fossil-equivalent final energy)
    sec_growth={'Industry': [(2035, .05), (2050, .03), (END, .015)],
                'Captive power': [(2040, .03), (END, .01)],
                'Transport': [(2035, .06), (2050, .035), (END, .015)],
                'Residential': [(2040, .03), (END, .015)],
                'Commercial': [(2040, .05), (END, .02)],
                'Agriculture': [(END, .02)]},
    ind_eff_per_yr=0.01, ind_eff_until=2045,
    # substitution logistics: (midpoint, steepness) and end shares
    tr={'mid': 2043, 'k': .22, 'elec': .85, 'other': .15, 'f_el': 0.33},
    ind={'mid': 2046, 'k': .20, 'elec': .50, 'h2': .12, 'bio': .20, 'ccs': .18,
         'f_el': 0.60, 'f_h2el': 1/0.70, 'capture': 0.90},
    cap={'mid': 2042, 'k': .25, 'share': 1.0, 'f_el': 0.33},
    res={'mid': 2040, 'k': .22, 'elec': .80, 'other': .20, 'f_el': 0.65},
    com={'mid': 2040, 'k': .22, 'elec': .90, 'other': .10, 'f_el': 0.60},
    agr={'mid': 2038, 'k': .25, 'elec': .90, 'other': .10, 'f_el': 0.35},
    # capacity schedules GW (all-India)
    cap_sched=dict(
        solar={2025: 106, 2030: 300, 2035: 600, 2040: 1000, 2045: 1550, 2050: 2150, 2055: 2700, 2060: 3100, 2065: 3400},
        wind={2025: 50, 2030: 100, 2035: 180, 2040: 290, 2045: 430, 2050: 580, 2055: 720, 2060: 830, 2065: 900},
        hydro={2025: 52, 2030: 60, 2035: 70, 2040: 80, 2045: 90, 2050: 95, 2065: 100},
        nuclear={2025: 8.2, 2030: 13, 2035: 22, 2040: 35, 2045: 50, 2050: 62, 2055: 75, 2060: 90, 2065: 100},
        bio={2025: 11.6, 2030: 14, 2035: 17, 2040: 20, 2045: 22, 2050: 24, 2065: 25},
        coal={2025: 218, 2030: 240, 2035: 235, 2040: 200, 2045: 150, 2050: 95, 2055: 45, 2060: 10, 2065: 0},
        firm={2025: 24.5, 2035: 45, 2040: 120, 2045: 230, 2050: 370, 2055: 490, 2060: 580, 2065: 640},
        bess_p={2025: 0, 2030: 40, 2035: 140, 2040: 290, 2045: 470, 2050: 680, 2055: 880, 2060: 1040, 2065: 1150},
        psp_p={2025: 0, 2030: 10, 2035: 30, 2040: 60, 2045: 95, 2050: 130, 2055: 160, 2060: 180, 2065: 200}),
    firm_green={2035: 0.0, 2055: 1.0},
    beccs={2048: 0.0, 2065: 0.7},        # share of biomass power fitted with CCS
    beccs_rate=0.9, beccs_adder=2.0,     # tCO2 captured per MWh_e (biogenic); INR/kWh extra cost
    wind_cf={2025: .24, 2045: .33, 2065: .34},
    solar_cf=0.19, nuc_cf=0.80, hydro_cf=0.33, bio_cf_max=0.65,
    bess_h=4, psp_h=8, bess_rt=0.88, psp_rt=0.78,
    import_cap=5.0, export_cap=5.0,
    coal_min={2025: .55, 2030: .45, 2035: .40, 2040: .30, 2065: .30},
    # economics (INR 2025 real)
    r=0.08,
    capex={'solar': 3.5, 'wind': 6.5, 'nuclear': 16.0, 'bio': 6.0, 'firm': 4.5,
           'coal': 8.34, 'psp': 6.0, 'hydro': 10.0},            # Cr/MW
    bess_e_capex=1.10,                                           # Cr/MWh (2025)
    capex_decline={'solar': (.02, .01), 'wind': (.01, .005), 'bess': (.04, .02)},
    life={'solar': 25, 'wind': 25, 'nuclear': 40, 'bio': 25, 'firm': 30,
          'coal': 30, 'psp': 40, 'bess': 15, 'hydro': 40},
    fom={'solar': .015, 'wind': .02, 'nuclear': .025, 'bio': .04, 'firm': .02,
         'coal': .03, 'psp': .01, 'bess': .02, 'hydro': .02},
    fuel={'coal': 3.0, 'nuclear': 0.6, 'bio': 4.5, 'gas': 7.0, 'import': 5.0},   # INR/kWh
    green_fuel={2035: 12.0, 2055: 8.0},                          # INR/kWh_e green NH3/H2
    exist_fixed={'solar': .38, 'wind': .70, 'hydro': .50, 'nuclear': 1.2, 'bio': .60,
                 'coal': 1.0, 'firm': .40},   # Cr/MW-yr fixed (capacity) cost of 2025 fleet
    grid_adder=0.5,       # Cr per MW of new VRE (transmission/distribution)
    carbon_price=0.0,     # INR/tCO2
    voll=20.0,            # INR/kWh penalty on unserved energy
    delay=0)
BASE['cons_2025'] = BASE['req_2025'] * (1 - BASE['loss_2025'])

def ref_params():
    """Current policies: CEA 2035-36 generation plan, then slower growth; slow electrification."""
    p = copy.deepcopy(BASE)
    p['tr'].update(mid=2055, elec=.55, other=.10)
    p['ind'].update(mid=2062, elec=.30, h2=.08, bio=.10, ccs=.0)
    p['cap'].update(mid=2055, share=.6)
    p['res'].update(mid=2048, elec=.5)
    p['com'].update(mid=2048, elec=.6)
    p['agr'].update(mid=2045, elec=.6)
    p['eff_saving_2040'] = 0.05
    p['elec_growth'] = {2025: .064, 2036: .064, 2040: .04, 2050: .025, 2060: .015, 2065: .01}
    p['cap_sched'].update(
        solar={2025: 106, 2036: 509, 2050: 1300, 2065: 2000},
        wind={2025: 50, 2036: 155, 2050: 330, 2065: 500},
        hydro={2025: 52, 2036: 77, 2065: 90},
        nuclear={2025: 8.2, 2036: 22, 2050: 40, 2065: 60},
        bio={2025: 11.6, 2036: 16, 2065: 18},
        coal={2025: 218, 2036: 315, 2050: 315, 2065: 280},
        firm={2025: 24.5, 2036: 30, 2050: 220, 2065: 600},
        bess_p={2025: 0, 2036: 60, 2050: 300, 2065: 700},
        psp_p={2025: 0, 2036: 20, 2050: 40, 2065: 70})
    p['firm_green'] = {2025: 0.0, 2065: 0.0}
    p['coal_min'] = {2025: .55, 2040: .40, 2065: .40}
    p['beccs'] = {2025: 0.0, 2065: 0.0}
    return p

# ---------------------------------------------------------------------------
# 3. SYNTHETIC HOURLY PROFILES (calibrated to all-India capacity factors)
# ---------------------------------------------------------------------------
def profiles(seed=SEED):
    rng = np.random.default_rng(seed)
    h = np.arange(H); hod = h % 24; doy = h // 24
    # demand: daily shape (agri pumping by day, evening peak), dry-season peak Mar-Apr
    daily = 1 + 0.6 * (np.array([.78, .74, .72, .72, .75, .82, .92, 1.0, 1.04, 1.06, 1.07, 1.06,
                      1.04, 1.03, 1.02, 1.01, 1.02, 1.07, 1.16, 1.18, 1.12, 1.02, .92, .84]) - 1)
    season = 1 + 0.07 * np.cos(2 * np.pi * (doy - 140) / 365)   # May-June peak
    monsoon_dip = 1 - 0.06 * np.exp(-((doy - 215) / 35) ** 2)
    noise = 1 + 0.025 * rng.standard_normal(H)
    dem = daily[hod] * season * monsoon_dip * noise
    dem = dem / dem.sum()                                   # shape summing to 1
    # solar: clear-sky bell 06:30-18:30, monsoon cloudiness, daily cloud factor
    ang = np.clip(np.sin(np.pi * (hod + 0.5 - 6.5) / 12), 0, None)
    cloud_season = 1 - 0.30 * np.exp(-((doy - 205) / 45) ** 2)
    daily_cloud = np.repeat(np.clip(1 - 0.25 * rng.beta(2, 5, 365), 0.3, 1), 24)
    sol = ang ** 1.2 * cloud_season * daily_cloud
    sol = sol / sol.mean()                                  # mean 1, scaled by CF later
    # wind: strong SW-monsoon Jun-Sep, weak Feb-Apr, afternoon-evening diurnal, AR(1)
    seas_w = 0.45 + 0.85 * np.exp(-((doy - 200) / 50) ** 2) + 0.10 * np.exp(-((doy - 340) / 30) ** 2)
    diur_w = 1 + 0.25 * np.sin(2 * np.pi * (hod - 10) / 24)
    z = np.zeros(H); e = rng.standard_normal(H)
    for t in range(1, H):
        z[t] = 0.97 * z[t - 1] + np.sqrt(1 - .97 ** 2) * e[t]
    wnd = np.clip(seas_w * diur_w * np.exp(0.35 * z), 0, None)
    wnd = wnd / wnd.mean()
    # hydro monthly inflow weights (monsoon), reservoir allows within-day shifting
    month = np.minimum((doy / 30.42).astype(int), 11)
    inflow_m = np.array([.06, .05, .05, .05, .06, .09, .13, .14, .12, .10, .08, .07])
    md = month[::24]
    hyd_daily = inflow_m[md] / np.bincount(md)[md]   # share per day
    hyd_daily = hyd_daily / hyd_daily.sum()
    return dict(dem=dem, sol=sol, wnd=wnd, hyd_daily=hyd_daily, hod=hod, doy=doy)

PROF = profiles()

def wind_hourly(cf, prof=PROF):
    # map mean-1 shape to CF with saturation at 1.0 (iterative rescale)
    s = prof['wnd'] * cf
    for _ in range(20):
        s = np.minimum(s, 1.0); s = s * cf / s.mean()
    return np.minimum(s, 1.0)

def solar_hourly(cf, prof=PROF):
    s = prof['sol'] * cf
    for _ in range(20):
        s = np.minimum(s, 1.0); s = s * cf / s.mean()
    return np.minimum(s, 1.0)

# ---------------------------------------------------------------------------
# 4. DEMAND MODULE
# ---------------------------------------------------------------------------
def growth_path(g_list, y0=2025):
    """g_list: [(until_year, rate), ...] -> index (1 in y0)"""
    idx = [1.0]
    for y in YEARS[1:]:
        rate = next(r for (u, r) in g_list if y <= u)
        idx.append(idx[-1] * (1 + rate))
    return np.array(idx)

def shift(y, p):
    return y - p.get('delay', 0)

def demand(p, inv):
    y = YEARS
    out = {}
    # conventional electricity (consumption), efficiency, losses
    g = interp_sched(p['elec_growth'])
    conv = p['cons_2025'] * np.cumprod(np.r_[1, 1 + g[1:]])
    eff = np.interp(y, [2025, 2040, 2060], [0, p['eff_saving_2040'], p['eff_saving_2040'] * 1.25])
    conv = conv * (1 - eff)
    loss = np.interp(y, [2025, 2040, 2060], [p['loss_2025'], p['loss_2040'], p['loss_2040']])
    out['loss'] = loss
    # sector fossil final energy (PJ) baseline
    fos, el, h2el, resid, ccs_cap = {}, {}, {}, {}, {}
    for s in END_USE:
        F0 = inv[s] * 1e6 / EF_FUEL[s] / 1e3          # PJ (Mt*1e6 t / (t/TJ)) -> TJ /1e3
        F = F0 * growth_path(p['sec_growth'][s])
        if s == 'Industry':
            ie = np.where(y <= p['ind_eff_until'], (1 - p['ind_eff_per_yr']) ** (y - 2025),
                          (1 - p['ind_eff_per_yr']) ** (p['ind_eff_until'] - 2025))
            F = F * ie
        key = {'Industry': 'ind', 'Captive power': 'cap', 'Transport': 'tr', 'Residential': 'res',
               'Commercial': 'com', 'Agriculture': 'agr'}[s]
        q = p[key]
        sub = logistic(shift(y, p), q['mid'], q['k'], 1.0)
        sub = (sub - sub[0]) / (1 - sub[0])            # start at 0 in 2025
        if s == 'Industry':
            fe = sub * q['elec']; fh = sub * q['h2']; fb = sub * q['bio']; fc = sub * q['ccs']
            fossil_E = F * (1 - fe - fh - fb)          # includes CCS-equipped share
            emis = (F * (1 - fe - fh - fb - fc) + F * fc * (1 - q['capture'])) * EF_FUEL[s] / 1e3
            ccs_cap[s] = F * fc * q['capture'] * EF_FUEL[s] / 1e3
            el[s] = F * fe * q['f_el'] / 3.6           # PJ -> TWh
            h2el[s] = F * fh * q['f_h2el'] / 3.6
        elif s == 'Captive power':
            fe = sub * q['share']
            emis = F * (1 - fe) * EF_FUEL[s] / 1e3
            el[s] = F * fe * q['f_el'] / 3.6
            fossil_E = F * (1 - fe)
        else:
            fe = sub * q['elec']; fo = sub * q['other']
            emis = F * (1 - fe - fo) * EF_FUEL[s] / 1e3
            el[s] = F * fe * q['f_el'] / 3.6
            fossil_E = F * (1 - fe - fo)
        fos[s] = fossil_E; resid[s] = emis
    # fuel supply chain (refining, solid fuels, fugitive) scales with end-use fossil CO2
    tot_em = sum(resid.values())                       # end-use fossil CO2 (after CCS)
    resid['Fuel supply'] = inv['Fuel supply'] * tot_em / tot_em[0]
    out['conv'] = conv
    out['el'] = el; out['h2el'] = h2el; out['emis_nonpower'] = resid
    out['ccs'] = ccs_cap; out['fossilPJ'] = fos
    cons_total = conv + sum(el.values())
    out['cons_total'] = cons_total
    out['req_flex'] = sum(h2el.values()) * 1.0                  # electrolyser load at bus (TWh)
    out['req_ev_smart'] = 0.5 * el['Transport'] / (1 - loss)      # smart-charged EV load (TWh)
    out['req_fixed'] = cons_total / (1 - loss) - out['req_ev_smart']   # at generator
    return out

# ---------------------------------------------------------------------------
# 5. HOURLY DISPATCH
# ---------------------------------------------------------------------------
def hydro_shave(net, budget, pmax):
    """allocate daily hydro energy to highest net-load hours (water-filling)."""
    lo, hi = -50.0, max(net.max(), 0) + 1
    for _ in range(40):
        L = (lo + hi) / 2
        e = np.clip(net - L, 0, pmax).sum()
        if e > budget: lo = L
        else: hi = L
    return np.clip(net - hi, 0, pmax)

def dispatch(cap, req_fixed, req_flex, wind_cf, p, prof=PROF, keep_hourly=False, req_ev=0.0):
    s_sh = solar_hourly(p['solar_cf']); s_sh = s_sh / s_sh.sum()
    dem = prof['dem'] * req_fixed * 1000 + req_ev * 1000 * s_sh                    # GW (TWh*1000/8760 * 8760 shape)
    sol = solar_hourly(p['solar_cf']) * cap['solar']
    wnd = wind_hourly(wind_cf) * cap['wind']
    # electrolyser load: 60 % follows solar shape, 40 % flat
    if req_flex > 0:
        s_shape = solar_hourly(p['solar_cf']); s_shape = s_shape / s_shape.sum()
        flex = req_flex * 1000 * (0.6 * s_shape + 0.4 / H)
    else:
        flex = np.zeros(H)
    load = dem + flex
    nuc = np.full(H, cap['nuclear'] * p['nuc_cf'])
    coal_must = np.full(H, cap['coal'] * p['_coalmin'])     # technical-minimum must-run
    net = load - nuc - sol - wnd - coal_must
    # hydro (daily budget, water-filling)
    hyd_E = cap['hydro'] * p['hydro_cf'] * H
    hyd = np.zeros(H)
    for d in range(365):
        sl = slice(d * 24, d * 24 + 24)
        b = hyd_E * prof['hyd_daily'][d]
        floor = min(b / 24, 0.15 * cap['hydro'])            # run-of-river minimum
        base = np.full(24, floor)
        hyd[sl] = base + hydro_shave(net[sl] - base, b - floor * 24, cap['hydro'] - floor)
    net = net - hyd
    # storage greedy dispatch
    bp, be = cap['bess_p'], cap['bess_p'] * p['bess_h']
    pp, pe = cap['psp_p'], cap['psp_p'] * p['psp_h']
    eb, ep = 0.5 * be, 0.5 * pe
    sb_c, sb_d = np.sqrt(p['bess_rt']), np.sqrt(p['bess_rt'])
    sp_c, sp_d = np.sqrt(p['psp_rt']), np.sqrt(p['psp_rt'])
    st = np.zeros(H); curt = np.zeros(H)
    net_l = net.tolist()
    for t in range(H):
        n = net_l[t]
        if n < 0:
            sur = -n
            c1 = min(bp, sur, (be - eb) / sb_c); eb += c1 * sb_c; sur -= c1
            c2 = min(pp, sur, (pe - ep) / sp_c); ep += c2 * sp_c; sur -= c2
            st[t] = -(c1 + c2); curt[t] = sur
        else:
            d2 = min(pp, n, ep * sp_d); ep -= d2 / sp_d; n -= d2      # PSP first (long)
            d1 = min(bp, n, eb * sb_d); eb -= d1 / sb_d; n -= d1
            st[t] = d1 + d2
    res = np.maximum(net - st, 0)
    res[net < 0] = 0
    # bio -> firm (H2/gas) -> coal -> import ; merit order by marginal emissions
    bio = np.minimum(res, cap['bio']);  res = res - bio
    biocap_E = cap['bio'] * p['bio_cf_max'] * H
    if bio.sum() > biocap_E:                                  # fuel-limited
        scale = biocap_E / bio.sum(); res = res + bio * (1 - scale); bio = bio * scale
    green = p['_green']
    # firm fleet: converted (green H2/NH3) share dispatched before coal, unconverted (fossil gas) after coal
    firm_g = np.minimum(res, cap['firm'] * green); res -= firm_g
    coal = np.minimum(res, cap['coal'] - coal_must); res -= coal
    firm_f = np.minimum(res, cap['firm'] * (1 - green)); res -= firm_f
    firm = firm_g + firm_f
    shed = np.minimum(res, flex); res -= shed                   # electrolysers back off
    imp = np.minimum(res, p['import_cap']); res -= imp
    unserved = res
    coal = coal + coal_must
    # shed electrolyser energy is recovered from surplus hours (H2 buffer storage)
    head = np.clip(flex.max() * 1.6 - flex, 0, None)              # electrolyser headroom
    absorb = np.minimum(curt, head); need = shed.sum()
    if absorb.sum() > 0:
        absorb = absorb * min(1.0, need / absorb.sum())
    curt = curt - absorb; unrec = need - absorb.sum()
    flex = flex - shed + absorb
    exp_ = np.minimum(curt, p['export_cap']); curt = curt - exp_
    r = dict(firm_g=firm_g.sum()/1e3, firm_f=firm_f.sum()/1e3, solar=sol.sum()/1e3 - 0, wind=wnd.sum()/1e3, nuclear=nuc.sum()/1e3, hydro=hyd.sum()/1e3,
             bio=bio.sum()/1e3, firm=firm.sum()/1e3, coal=coal.sum()/1e3, imp=imp.sum()/1e3,
             unserved=unserved.sum()/1e3 + unrec/1e3, shed=shed.sum()/1e3, curt=curt.sum()/1e3, exp=exp_.sum()/1e3,
             st_dis=st[st > 0].sum()/1e3, st_ch=-st[st < 0].sum()/1e3,
             load=load.sum()/1e3, peak=load.max(), flex=flex.sum()/1e3)
    # VRE delivered = VRE - curtailment (curtailment assigned to VRE)
    r['vre_gross'] = r['solar'] + r['wind']
    r['vre_share'] = (r['vre_gross'] - r['curt']) / r['load']
    r['curt_share'] = r['curt'] / max(r['vre_gross'], 1e-9)
    r['vre_share'] = (r['vre_gross'] - r['curt'] - r['exp']) / r['load']
    r['clean_share'] = 1 - (r['coal'] + r['firm_f']) / r['load']
    if keep_hourly:
        r['hourly'] = pd.DataFrame(dict(load=load, dem=dem, flex=flex, nuclear=nuc, solar=sol, wind=wnd,
                                        hydro=hyd, storage=st, bio=bio, firm=firm, coal=coal,
                                        imp=imp, curt=curt, exp=exp_, unserved=unserved))
    return r

# ---------------------------------------------------------------------------
# 6. ECONOMICS
# ---------------------------------------------------------------------------
def crf(r, n):
    return r * (1 + r) ** n / ((1 + r) ** n - 1)

def capex_path(p, tech, y):
    if tech in ('solar', 'wind'):
        d1, d2 = p['capex_decline'][tech]; c0 = p['capex'][tech]
    elif tech == 'bess':
        d1, d2 = p['capex_decline']['bess']; c0 = p['bess_e_capex']
    else:
        return p['capex'][tech]
    if y <= 2040: return c0 * (1 - d1) ** (y - 2025)
    return c0 * (1 - d1) ** 15 * (1 - d2) ** (y - 2040)

def lcoe(p, tech, y, cf, fuel=0.0):
    """INR/kWh"""
    c = capex_path(p, tech, y) * 1e7 / 1e3                    # INR/kW
    ann = c * (crf(p['r'], p['life'][tech]) + p['fom'][tech])
    return ann / (cf * 8760) + fuel

def system_cost(p, caps, res_by_year, emis_power):
    """annualised cost of power system each year (INR crore) via capacity vintages."""
    techs = ['solar', 'wind', 'nuclear', 'bio', 'firm', 'coal', 'psp_p', 'bess_p', 'hydro']
    cost = np.zeros(len(YEARS)); vint = {t: [] for t in techs}
    for i, y in enumerate(YEARS):
        tot = 0.0
        for t in techs:
            cap_now = caps[t][i]; cap_prev = caps[t][i - 1] if i else cap_now
            add = max(cap_now - cap_prev, 0) if i else 0
            key = {'bess_p': 'bess', 'psp_p': 'psp'}.get(t, t)
            if add > 0:
                if t == 'bess_p':
                    fn = lambda yy: capex_path(p, 'bess', yy) * p['bess_h']   # Cr per MW (4h)
                elif t in ('solar', 'wind'):
                    fn = (lambda kk: (lambda yy: capex_path(p, kk, yy) + p['grid_adder']))(key)
                else:
                    fn = (lambda kk: (lambda yy: capex_path(p, kk, yy)))(key)
                vint[t].append((y, add * 1000, fn))
            # annualised new vintages still in life
            L = p['life'][key]
            for (vy, add_mw, cost_fn) in vint[t]:
                ry = vy + ((y - vy) // L) * L                  # (re)build year: assets replaced at end of life
                tot += add_mw * cost_fn(ry) * (crf(p['r'], L) + p['fom'][key])
            # existing 2025 fleet fixed cost (declines with retirement)
            exist = min(caps[t][0], cap_now)
            if t in p['exist_fixed']:
                tot += exist * 1000 * p['exist_fixed'][t]
        r = res_by_year[i]
        green = r['_green']
        gfuel = np.interp(y, *zip(*sorted(p['green_fuel'].items())))
        fuel = (r['coal'] * p['fuel']['coal'] + r['nuclear'] * p['fuel']['nuclear'] +
                r['bio'] * p['fuel']['bio'] + r['firm_g'] * gfuel + r['firm_f'] * p['fuel']['gas'] +
                r['imp'] * p['fuel']['import'] + r['unserved'] * p['voll'] +
                r.get('beccs_twh', 0) * p['beccs_adder']) * 1e9 / 1e7   # TWh*INR/kWh -> Cr
        tot += fuel + emis_power[i] * 1e6 * p['carbon_price'] / 1e7
        cost[i] = tot
    return cost

# ---------------------------------------------------------------------------
# 7. RUN A SCENARIO
# ---------------------------------------------------------------------------
def run(p, verbose=False, keep_years=()):
    caps = {k: interp_sched(v) for k, v in p['cap_sched'].items()}
    if p.get('delay', 0):
        for k in ('coal',):
            caps[k] = np.interp(YEARS - p['delay'], YEARS, caps[k])
        for k in ('solar', 'wind', 'bess_p', 'psp_p', 'firm', 'nuclear'):
            caps[k] = np.interp(YEARS - p['delay'], YEARS, caps[k])
    wcf = interp_sched(p['wind_cf'])
    green = np.clip(np.interp(YEARS, *zip(*sorted(p['firm_green'].items()))), 0, 1)
    # first pass to get base inventory power emissions with 2025 dispatch
    cmin = interp_sched(p['coal_min'])
    p0 = copy.deepcopy(p); p0['_green'] = green[0]; p0['_coalmin'] = cmin[0]
    cap0 = {k: caps[k][0] for k in caps}
    d_tmp = None
    res_y, hourly = [], {}
    # base-year power emissions from dispatch of 2025 system
    req0 = p['req_2025']
    r0 = dispatch(cap0, req0, 0, wcf[0], p0)
    power_2025 = r0['coal'] * p['coal_ef'] + r0['firm'] * p['gas_ef'] + r0['imp'] * p['grid_ef_2025']
    inv = base_inventory(power_2025)
    dm = demand(p, inv)
    emis_power = np.zeros(len(YEARS))
    for i, y in enumerate(YEARS):
        pp = dict(p); pp['_green'] = green[i]; pp['_coalmin'] = cmin[i]
        c = {k: caps[k][i] for k in caps}
        r = dispatch(c, dm['req_fixed'][i], dm['req_flex'][i], wcf[i], pp, keep_hourly=(y in keep_years),
                     req_ev=dm['req_ev_smart'][i])
        r['_green'] = green[i]
        gef = p['grid_ef_2025'] * max(0, (p['grid_ef_zero'] - y) / (p['grid_ef_zero'] - 2025))
        emis_power[i] = r['coal'] * p['coal_ef'] + r['firm_f'] * p['gas_ef'] + r['imp'] * gef
        if 'hourly' in r: hourly[y] = r.pop('hourly')
        res_y.append(r)
    beccs_sh = np.interp(YEARS, *zip(*sorted(p['beccs'].items())))
    beccs = -np.array([r['bio'] for r in res_y]) * beccs_sh * p['beccs_rate']     # MtCO2 (negative)
    for i, r in enumerate(res_y): r['beccs_twh'] = r['bio'] * beccs_sh[i]
    cost = system_cost(p, caps, res_y, emis_power)
    nonpow = dm['emis_nonpower']
    total = emis_power + sum(nonpow.values()) + beccs
    req_total = dm['req_fixed'] + dm['req_flex'] + dm['req_ev_smart']
    out = dict(caps=caps, dm=dm, res=res_y, emis_power=emis_power, emis_nonpower=nonpow, beccs=beccs,
               total=total, inv=inv, cost=cost, unit_cost=cost * 1e7 / (req_total * 1e9),
               req_total=req_total, hourly=hourly, green=green)
    return out

def cumulative(series):
    return np.trapezoid(series, YEARS) / 1000.0     # GtCO2

# ---------------------------------------------------------------------------
# 8. EROI (indicative)
# ---------------------------------------------------------------------------
EROI = {'coal': 30, 'firm': 5, 'nuclear': 10, 'hydro': 40, 'solar': 12, 'wind': 18, 'bio': 5, 'imp': 20}
def system_eroi(r):
    num = sum(r[t] for t in EROI)
    den = sum(r[t] / EROI[t] for t in EROI)
    # storage: embodied energy proxy, round-trip losses counted as investment
    den += (r['st_ch'] - r['st_dis']) + 0.02 * r['st_dis'] * 10
    return num / den

if __name__ == '__main__':
    outdir = sys.argv[1] if len(sys.argv) > 1 else 'out'
    os.makedirs(outdir, exist_ok=True)
    nz = run(BASE)
    ref = run(ref_params())
    for name, s in (('NZ65', nz), ('REF', ref)):
        print(name, 'cum Gt', round(cumulative(s['total']), 2))
        for i in range(0, len(YEARS), 5):
            r = s['res'][i]
            print(YEARS[i], 'h2', round(s['dm']['req_flex'][i]), 'exp', round(r['exp'],1), 'req', round(s['req_total'][i]), 'peak', round(r['peak'], 1),
                  'coal', round(r['coal'], 1), 'imp', round(r['imp'], 1), 'uns', round(r['unserved'], 2),
                  'curt%', round(100 * r['curt_share'], 1), 'VRE%', round(100 * r['vre_share'], 1),
                  'clean%', round(100 * r['clean_share'], 1), 'Epow', round(s['emis_power'][i], 1),
                  'Etot', round(s['total'][i], 1), 'INR/kWh', round(s['unit_cost'][i], 2))
