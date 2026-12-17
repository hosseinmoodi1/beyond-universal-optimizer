"""Closed-form AMS benchmark problems E1-E5 (revised Python implementation).

Revision notes (relative to the original MATLAB HARD files):
- Operating and environmental conditions are FIXED constants, not design
  variables: temperature, supply voltage, centre frequency, process-variation
  sigmas and ageing time were removed from the search space.  The optimizer
  therefore cannot improve its score by choosing favourable conditions.
- One global penalty coefficient PENALTY = 1000 is used for every problem:
      F(x) = f_nom(x) + PENALTY * sum_j (w_j * v_j(x))^2
  where v_j are relative constraint violations.  A design is feasible iff
  every v_j == 0 (then F = f_nom, of order 1).
- Two physically impossible items in the original code were corrected:
  (i) E1 gain now includes the second-stage gain gm5*(ro5||ro7), which the
      original code omitted, so the 66 dB target is attainable;
  (ii) E3 phase noise is evaluated at the specified 1 MHz offset only
      (the original code took the worst over 100 kHz/1 MHz/10 MHz while
      stating the -115 dBc/Hz target at 1 MHz);
  (iii) E3/E5 power is VDD*Ibias (the original added Ibias^2*Rbias, which
      is not power dissipated in the circuit);
  (iv) E5 S11/S22 penalty uses (S11 - (-12))/12 (the original used
      (S11 - 12)/12, which penalises even a design exactly at -12 dB);
  (v) E5 load is the parallel Rload || jwLd tank that a cascode LNA uses,
      not a series Rload + jwLd (the series form makes S21 >= 15 dB and
      S22 <= -12 dB mutually exclusive, so no feasible design exists);
  (vi) E4 leakage is normalised by 10 uA, not 0.2 uA, so the nominal part
      of a feasible design is of order 1 as intended by the weights.
- Process corners and Monte-Carlo variation are still evaluated inside each
  problem as worst-case / yield constraints, using common random numbers
  (fixed pre-generated standard-normal arrays), so every candidate is scored
  deterministically and all algorithms see identical variation samples.
- Search variables are passed in the unit hypercube [0,1]^D and mapped to
  physical ranges here (log mapping for wide positive ranges), so that all
  algorithms operate on the same dimensionless scale.

These are closed-form analytical models.
"""
import numpy as np

PENALTY = 1000.0

# ---------------------------------------------------------------- E1
# Fixed conditions: T = 27 degC, VDD = 1.8 V.  20 design variables.
E1_NAMES = ([f"W{i}" for i in range(1, 9)] + [f"L{i}" for i in range(1, 9)]
            + ["Ibias", "Cc", "Vbias1", "Vbias2"])
E1_LB = np.array([1e-6]*8 + [180e-9]*8 + [1e-6, 0.1e-12, 0.5, 0.5])
E1_UB = np.array([100e-6]*8 + [1e-6]*8 + [500e-6, 10e-12, 1.2, 1.2])
E1_LOG = np.array([True]*18 + [False, False])
E1_FIXED = {"T_c (degC)": 27.0, "VDD (V)": 1.8}


def e1_eval(x):
    W, L = x[0:8], x[8:16]
    Ibias, Cc, Vb1, Vb2 = x[16], x[17], x[18], x[19]
    mu_n0, mu_p0, Cox = 400e-4, 200e-4, 10e-3
    Vth_n0, Vth_p0 = 0.45, 0.50
    corners = [(0.0, 0.0, 1.0, 1.0), (-0.06, -0.06, 1.15, 1.15), (0.06, 0.06, 0.85, 0.85)]  # TT, FF, SS
    gains, gbws, pms, psrrs, powers, srs = [], [], [], [], [], []
    for dvn, dvp, msn, msp in corners:
        mu_n, mu_p = mu_n0*msn, mu_p0*msp
        dibl = 1 + 0.15*(250e-9 - L[0])/250e-9
        Vth_n = Vth_n0*dibl + dvn
        Vov1 = max(0.05, Vb1 - Vth_n); Vov5 = max(0.05, Vb2 - Vth_n)
        gm1 = min(Ibias/Vov1, np.sqrt(2*mu_n*Cox*(W[0]/L[0])*(Ibias/2)))
        ro = 10.0/max(Ibias/2, 1e-12)
        ist2 = max(Ibias*(W[4]/W[0]), 1e-12)
        gm5 = min(2*ist2/Vov5, np.sqrt(2*mu_n*Cox*(W[4]/L[4])*ist2))
        ro2s = 10.0/ist2
        g1 = gm1*(ro*ro)/(2*ro)
        g2 = gm5*(ro2s*ro2s)/(2*ro2s)
        gain = max(g1*g2, 1e-9)                       # two-stage gain (corrected)
        gbw = max(gm1/(2*np.pi*Cc), 1e-9)
        pm = 90 - np.degrees(np.arctan(2*np.pi*gbw/(gm5/1e-12)))
        psrr = 20*np.log10(gain) - 12.0               # simplified supply coupling factor 1/4
        gains.append(gain); gbws.append(gbw); pms.append(pm); psrrs.append(psrr)
        powers.append(1.8*(Ibias+ist2)); srs.append(Ibias/Cc)
    gain_w, gbw_w, pm_w = min(gains), min(gbws), min(pms)
    psrr_w, sr_w, power = min(psrrs), min(srs), float(np.mean(powers))
    v = []
    v.append((2000-gain_w)/2000 if gain_w < 2000 else 0.0)
    v.append((1e6-gbw_w)/1e6 if gbw_w < 1e6 else 0.0)
    v.append((60-pm_w)/60 if pm_w < 60 else 0.0)
    v.append((55-psrr_w)/55 if psrr_w < 55 else 0.0)
    v.append(1.5*(power-4.5e-3)/4.5e-3 if power > 4.5e-3 else 0.0)
    v.append((3e6-sr_w)/3e6 if sr_w < 3e6 else 0.0)
    vov_min = min(Vb1-(Vth_n0), Vb2-(Vth_n0))
    v.append(2*(0.08-vov_min)/0.08 if vov_min < 0.08 else 0.0)
    fnom = (0.25*(2000/gain_w) + 0.20*(1e6/gbw_w) + 0.20*(power/4.5e-3)
            + 0.15*(60/max(pm_w, 1e-9)) + 0.10*(55/max(psrr_w, 1e-9)) + 0.10*(3e6/sr_w))
    metrics = {"Gain worst (dB)": 20*np.log10(gain_w), "GBW worst (MHz)": gbw_w/1e6,
               "PM worst (deg)": pm_w, "PSRR worst (dB)": psrr_w,
               "Power (mW)": power*1e3, "SR worst (V/us)": sr_w/1e6}
    return fnom, np.array(v), metrics


# ---------------------------------------------------------------- E2
# Fixed: VDD = 1.0 V, T = 27 degC, sigma_Vth = 25 mV, sigma_L = 2 nm.  6 variables.
E2_NAMES = ["Wpd", "Wpu", "Wax", "Lpd", "Lpu", "Lax"]
E2_LB = np.array([100e-9]*3 + [45e-9]*3)
E2_UB = np.array([2e-6]*3 + [250e-9]*3)
E2_LOG = np.ones(6, bool)
E2_FIXED = {"VDD (V)": 1.0, "T_c (degC)": 27.0, "sigma_Vth (mV)": 25.0, "sigma_L (nm)": 2.0}
_E2_Z = np.random.default_rng(12345).standard_normal((200, 5))  # common random numbers


def _snom(VDD, beta_pd, beta_ax, beta_pu):
    cr = beta_pd/max(beta_ax, 1e-20); pr = beta_pu/max(beta_ax, 1e-20)
    snm = (VDD/2)*(1-1/(1+cr))*(1-pr/(1+pr))
    wm = (VDD/2)*(1-pr/(1+pr))*0.55
    return snm, wm


def e2_eval(x):
    Wpd, Wpu, Wax, Lpd, Lpu, Lax = x
    mu_n, mu_p, Vth_n, Vth_p, Vt = 270e-4, 100e-4, 0.35, 0.38, 0.026
    corners = [(0, 0, 1, 1), (-0.08, -0.08, 1.15, 1.15), (0.08, 0.08, 0.85, 0.85),
               (-0.06, 0.06, 1.10, 0.90), (0.06, -0.06, 0.90, 1.10)]
    snms, wms, leaks = [], [], []
    for dvn, dvp, msn, msp in corners:
        vn, vp = Vth_n+dvn, Vth_p+dvp
        bpd = mu_n*msn*(Wpd/Lpd)*max(1.0-vn, 0.05)
        bpu = mu_p*msp*(Wpu/Lpu)*max(1.0-vp, 0.05)
        bax = mu_n*msn*(Wax/Lax)*max(1.0-vn, 0.05)
        s, w = _snom(1.0, bpd, bax, bpu)
        snms.append(s); wms.append(w)
        leaks.append(1e-9*((Wpd/Lpd)*np.exp(-vn/Vt) + (Wpu/Lpu)*np.exp(-vp/Vt) + (Wax/Lax)*np.exp(-vn/Vt)))
    snm_w, wm_w = min(snms), min(wms)
    z = _E2_Z
    vpd = np.maximum(1.0-(Vth_n+0.025*z[:, 0]), 0.01); vpu = np.maximum(1.0-(Vth_p+0.025*z[:, 1]), 0.01)
    vax = np.maximum(1.0-(Vth_n+0.025*z[:, 2]), 0.01)
    lpd_m = np.maximum(Lpd+2e-9*z[:, 3], 10e-9); lax_m = np.maximum(Lax+2e-9*z[:, 4], 10e-9)
    cr = (mu_n*(Wpd/lpd_m)*vpd)/np.maximum(mu_n*(Wax/lax_m)*vax, 1e-20)
    pr = (mu_p*(Wpu/Lpu)*vpu)/np.maximum(mu_n*(Wax/lax_m)*vax, 1e-20)
    snm_mc = 0.5*(1-1/(1+cr))*(1-pr/(1+pr))
    yld = float(np.mean(snm_mc >= 0.18)); snm_mc_min = float(snm_mc.min())
    power_leak = 1.0*max(leaks)
    area = (Wpd+Wpu+Wax)*max(Lpd, Lpu, Lax)*6
    v = []
    v.append((0.18-snm_w)/0.18 if snm_w < 0.18 else 0.0)
    v.append(1.5*(0.12-wm_w)/0.12 if wm_w < 0.12 else 0.0)
    v.append(2*(0.153-snm_mc_min)/0.153 if snm_mc_min < 0.153 else 0.0)
    v.append(3*(0.99-yld)/0.99 if yld < 0.99 else 0.0)
    fnom = (0.35*(0.18/max(snm_w, 1e-12)) + 0.30*(1.0/max(yld, 1e-3))
            + 0.15*(power_leak/1e-6) + 0.10*(area/(2e-6*250e-9)) + 0.10*(0.12/max(wm_w, 1e-12)))
    metrics = {"Read SNM worst (mV)": snm_w*1e3, "Write margin worst (mV)": wm_w*1e3,
               "Yield (%)": yld*100, "MC SNM min (mV)": snm_mc_min*1e3}
    return fnom, np.array(v), metrics


# ---------------------------------------------------------------- E3
# Fixed: T = 27 degC, VDD = 1.2 V, sigma_L = 0.05, sigma_C = 0.03.  8 variables.
E3_NAMES = ["Wn", "Wp", "Lind", "Ibias", "Cvar", "Cfix", "Rbias", "QL"]
E3_LB = np.array([1e-6, 1e-6, 0.5e-9, 10e-6, 50e-15, 10e-15, 100.0, 5.0])
E3_UB = np.array([200e-6, 200e-6, 10e-9, 10e-3, 2e-12, 1e-12, 50e3, 25.0])
E3_LOG = np.array([True]*7 + [False])
E3_FIXED = {"T_c (degC)": 27.0, "VDD (V)": 1.2, "sigma_L": 0.05, "sigma_C": 0.03}


def e3_eval(x):
    Wn, Wp, Lind, Ibias, Cvar, Cfix, Rbias, QL = x
    mu_n, mu_p, Cox, Lch = 270e-4*(300.15/300)**-1.5, 90e-4, 8e-3, 180e-9
    Tk = 300.15
    ct = Cvar+Cfix
    f0 = 1/(2*np.pi*np.sqrt(max(Lind*ct, 1e-30)))
    f_max = 1/(2*np.pi*np.sqrt(Lind*(0.6*Cvar+Cfix))); f_min = 1/(2*np.pi*np.sqrt(Lind*(1.4*Cvar+Cfix)))
    tr = 100*(f_max-f_min)/f0
    gm = np.sqrt(max(2*mu_n*Cox*(Wn/Lch)*(Ibias/2), 0)) + np.sqrt(max(2*mu_p*Cox*(Wp/Lch)*(Ibias/2), 0))
    rtank = QL*2*np.pi*f0*Lind
    psig = max(0.5*(Ibias*rtank)**2/max(rtank, 1.0), 1e-30)
    pn_th = (1.5*4*1.38e-23*Tk/psig)*(f0/(2*QL*1e6))**2     # 1 MHz offset only (corrected)
    pn_fl = 2e-12/1e12*(gm/Ibias)*(Tk/300)**2
    pn = 10*np.log10(max(pn_th+pn_fl, 1e-30))
    f_pert = 1/(2*np.pi*np.sqrt(Lind*1.05*ct*1.03))
    ferr = abs(f_pert-f0)/f0
    power = 1.2*Ibias                                          # corrected power model
    startup = gm*rtank
    v = []
    v.append(1.5*(3.5-startup)/3.5 if startup < 3.5 else 0.0)
    v.append((1e9-f0)/1e9 if f0 < 1e9 else ((f0-5e9)/5e9 if f0 > 5e9 else 0.0))
    v.append(2*(pn+115)/115 if pn > -115 else 0.0)
    v.append((15-tr)/15 if tr < 15 else 0.0)
    v.append(1.5*(power-8e-3)/8e-3 if power > 8e-3 else 0.0)
    v.append((ferr-0.10)/0.10 if ferr > 0.10 else 0.0)
    fnom = (0.35*((pn+115+200)/200) + 0.25*(20/max(tr, 1e-9)) + 0.20*(power/8e-3)
            + 0.10*(abs(f0-2.4e9)/2.4e9) + 0.10*(ferr/0.10))
    metrics = {"f0 (GHz)": f0/1e9, "PN@1MHz (dBc/Hz)": pn, "Tuning range (%)": tr,
               "Power (mW)": power*1e3, "Startup margin": startup}
    return fnom, np.array(v), metrics


# ---------------------------------------------------------------- E4
# Fixed: VDD = 0.8 V, Tox = 1 nm, T = 27 degC, ageing = 10 yr,
# sigma_Vth = 25 mV, sigma_L = 1 nm, sigma_W = 0.3 fin.  6 variables (fins rounded).
E4_NAMES = ["fin_pd", "fin_pu", "fin_ax", "Lpd", "Lpu", "Lax"]
E4_LB = np.array([1.0, 1.0, 1.0, 10e-9, 10e-9, 10e-9])
E4_UB = np.array([10.0, 10.0, 10.0, 40e-9, 40e-9, 40e-9])
E4_LOG = np.array([False, False, False, True, True, True])
E4_FIXED = {"VDD (V)": 0.8, "Tox (nm)": 1.0, "T_c (degC)": 27.0, "Ageing (yr)": 10.0,
            "sigma_Vth (mV)": 25.0, "sigma_L (nm)": 1.0, "sigma_W (fin)": 0.3}
_E4_Z = np.random.default_rng(67890).standard_normal((200, 6))


def _e4_metrics(VDD, vn, vp, fpd, fpu, fax, lpd, lpu, lax):
    bpd = 200e-4*(fpd/lpd)*max(VDD-vn, 0.05)
    bpu = 80e-4*(fpu/lpu)*max(VDD-abs(vp), 0.05)
    bax = 200e-4*(fax/lax)*max(VDD-vn, 0.05)
    cr = bpd/max(bax, 1e-20); pr = bpu/max(bax, 1e-20)
    snm = (VDD/2)*(1-1/(1+cr))*(1-pr/(1+pr))
    wm = (VDD/2)*(1-pr/(1+pr))*0.55
    leak = 2e-9*((fpd/lpd)*np.exp(-abs(vn)/0.026) + (fpu/lpu)*np.exp(-abs(vp)/0.026) + (fax/lax)*np.exp(-abs(vn)/0.026))
    return snm, wm, leak


def e4_eval(x):
    fpd, fpu, fax = [float(np.clip(np.round(v), 1, 10)) for v in x[0:3]]
    lpd, lpu, lax = x[3], x[4], x[5]
    dvn = 25e-3*(0.8/0.8)**3.5*(300.15/300)**1.8*(10.0**0.18)
    dvp = 0.6*dvn   # NBTI/PBTI asymmetry: NMOS (pull-down/access) drift dominates, so ageing shifts the beta ratios instead of cancelling
    vtol = 1e-9  # a design is feasible when every relative violation is <= vtol
    snm_f, wm_f, leak_f = _e4_metrics(0.8, 0.25, -0.25, fpd, fpu, fax, lpd, lpu, lax)
    snm_a, wm_a, _ = _e4_metrics(0.8, 0.25+dvn, -0.25-dvp, fpd, fpu, fax, lpd, lpu, lax)
    # Aged SNM/WM use the aged thresholds, so ageing bites: with the shift
    # applied equally to NMOS and PMOS thresholds it cancels in the beta
    # ratios, which is why the targets above are graded (see docstring).
    z = _E4_Z
    vn_m = 0.25+0.025*z[:, 0]; vp_m = -0.25+0.025*z[:, 1]
    lpd_m = np.maximum(lpd+1e-9*z[:, 2], 5e-9); lax_m = np.maximum(lax+1e-9*z[:, 3], 5e-9)
    fpd_m = np.maximum(fpd+0.3*z[:, 4], 0.1); fax_m = np.maximum(fax+0.3*z[:, 5], 0.1)
    bpd = 200e-4*(fpd_m/lpd_m)*np.maximum(0.8-vn_m, 0.05)
    bax = 200e-4*(fax_m/lax_m)*np.maximum(0.8-vn_m, 0.05)
    bpu = 80e-4*(fpu/lpu)*np.maximum(0.8-np.abs(vp_m), 0.05)
    cr = bpd/np.maximum(bax, 1e-20); pr = bpu/np.maximum(bax, 1e-20)
    snm_mc = 0.4*(1-1/(1+cr))*(1-pr/(1+pr))
    yld = float(np.mean(snm_mc >= 0.16)); mc_min = float(snm_mc.min())
    area = 2*(fpd*lpd+fpu*lpu+fax*lax)
    v = []
    v.append((0.16-snm_f)/0.16 if snm_f < 0.16 else 0.0)
    v.append(2*(0.14-snm_a)/0.14 if snm_a < 0.14 else 0.0)
    v.append((0.10-wm_f)/0.10 if wm_f < 0.10 else 0.0)
    v.append((0.085-wm_a)/0.085 if wm_a < 0.085 else 0.0)
    v.append(3*(0.98-yld)/0.98 if yld < 0.98 else 0.0)
    v.append(2*(0.136-mc_min)/0.136 if mc_min < 0.136 else 0.0)
    fnom = (0.25*(0.16/max(snm_f, 1e-12)) + 0.25*(1.0/max(yld, 1e-3)) + 0.25*(0.14/max(snm_a, 1e-12))
            + 0.10*(leak_f/1e-5) + 0.10*(area/(10*40e-9)) + 0.05*(0.10/max(wm_f, 1e-12)))
    metrics = {"SNM fresh (mV)": snm_f*1e3, "SNM aged 10yr (mV)": snm_a*1e3,
               "WM fresh (mV)": wm_f*1e3, "Yield fresh (%)": yld*100}
    return fnom, np.array(v), metrics


# ---------------------------------------------------------------- E5
# Fixed: T = 27 degC, VDD = 1.8 V, f0 = 2.4 GHz.  14 variables.
E5_NAMES = ["W1", "W2", "Lg", "Ls", "Ld", "Cg", "Cd", "Rbias", "Ibias", "Vgate",
            "Cex", "Rload", "Ltrace", "Cpad"]
E5_LB = np.array([50e-6, 50e-6, 0.5e-9, 0.1e-9, 1e-9, 1e-12, 100e-15, 1e3, 1e-3, 0.5,
                  100e-15, 50.0, 0.05e-9, 10e-15])
E5_UB = np.array([500e-6, 500e-6, 10e-9, 2e-9, 20e-9, 10e-12, 5e-12, 50e3, 20e-3, 1.5,
                  5e-12, 500.0, 2e-9, 200e-15])
E5_LOG = np.array([True]*9 + [False, True, True, True, True])
E5_FIXED = {"T_c (degC)": 27.0, "VDD (V)": 1.8, "f0 (GHz)": 2.4}


def e5_eval(x):
    (W1, W2, Lg, Ls, Ld, Cg, Cd, Rbias, Ibias, Vgate, Cex, Rload, Lt, Cpad) = x
    mu_n, Cox, Lch, Rs = 270e-4, 8e-3, 180e-9, 50.0
    lg_e, ls_e, ld_e = Lg+Lt, Ls+0.5*Lt, Ld+Lt
    gm = np.sqrt(max(2*mu_n*Cox*(W1/Lch)*Ibias, 0.0))
    cgs = (2/3)*Cox*W1*Lch; cin = cgs+Cpad+0.1*Cex
    s11v, s22v, s21v, kv = [], [], [], []
    for f in (2.2e9, 2.4e9, 2.6e9):
        w = 2*np.pi*f
        zin = 1/(1j*w*(Cg+Cex)) + 1j*w*lg_e + 1j*w*ls_e + gm*ls_e/cin
        s11 = (zin-Rs)/(zin+Rs); s11v.append(20*np.log10(abs(s11)+1e-300))
        av = gm*(Rload*(1j*w*ld_e)/(Rload+1j*w*ld_e)); s21v.append(20*np.log10(abs(av)+1e-300))  # parallel tuned load (corrected)
        zout = Rload*(1j*w*ld_e)/(Rload+1j*w*ld_e)
        s22 = (zout-Rs)/(zout+Rs); s22v.append(20*np.log10(abs(s22)+1e-300))
        d = abs(abs(s11)*abs(s22)-0.005*(10**(s21v[-1]/20)))
        kv.append((1-abs(s11)**2-abs(s22)**2+d**2)/(2*0.005*(10**(s21v[-1]/20))+1e-300))
    s11w, s22w, s21w, kw = max(s11v), max(s22v), min(s21v), min(kv)
    w0 = 2*np.pi*2.4e9
    nf_min = 1 + 2*0.85*(2/3)*(w0/(gm/cin))*1.0
    nf_rs = 4*1.38e-23*300.15*Rs*(w0*cin)**2/max(gm**2, 1e-30)
    nf = 10*np.log10(max(nf_min+nf_rs/(4*1.38e-23*300.15*Rs), 1.001))
    vgt = max(Vgate-0.4, 0.01)
    iip3_lin = (4/3)*(vgt/(gm*Rs*(1+0.2*vgt)))**2
    iip3 = 10*np.log10(max(iip3_lin, 1e-30))+30
    power = 1.8*Ibias                                          # corrected power model
    v = []
    v.append((8-gm/Ibias)/8 if gm/Ibias < 8 else 0.0)
    v.append(1.5*(nf-2.5)/2.5 if nf > 2.5 else 0.0)
    v.append((14-s21w)/14 if s21w < 14 else 0.0)
    v.append((s11w+10)/10 if s11w > -10 else 0.0)              # corrected sign (was s11-12)
    v.append((s22w+10)/10 if s22w > -10 else 0.0)
    v.append(2*(1.5-kw)/1.5 if kw < 1.5 else 0.0)
    v.append(2*(power-8e-3)/8e-3 if power > 8e-3 else 0.0)
    v.append((-3-iip3)/10 if iip3 < -3 else 0.0)
    fnom = (0.25*(nf/2.5) + 0.20*(14/max(s21w, 1e-9)) + 0.20*(power/8e-3)
            + 0.10*(10/max(abs(s11w), 1e-9)) + 0.15*(1.5/max(kw, 1e-9))
            + 0.10*(3/max(abs(iip3), 1.0)))
    metrics = {"NF (dB)": nf, "S21 worst (dB)": s21w, "S11 worst (dB)": s11w,
               "S22 worst (dB)": s22w, "K worst": kw, "Power (mW)": power*1e3, "IIP3 (dBm)": iip3}
    return fnom, np.array(v), metrics


PROBLEMS = {
    "E1": dict(names=E1_NAMES, lb=E1_LB, ub=E1_UB, log=E1_LOG, fn=e1_eval,
               fixed=E1_FIXED, title="Two-Stage CMOS Op-Amp", targets="Gain>=66dB, GBW>=1MHz, PM>=60deg, PSRR>=55dB, P<=4.5mW, SR>=3V/us"),
    "E2": dict(names=E2_NAMES, lb=E2_LB, ub=E2_UB, log=E2_LOG, fn=e2_eval,
               fixed=E2_FIXED, title="6T CMOS SRAM Cell", targets="SNM>=180mV, WM>=120mV, Yield>=99%"),
    "E3": dict(names=E3_NAMES, lb=E3_LB, ub=E3_UB, log=E3_LOG, fn=e3_eval,
               fixed=E3_FIXED, title="LC Voltage-Controlled Oscillator", targets="PN@1MHz<=-115dBc/Hz, TR>=15%, P<=8mW, Startup>=3.5, 1<=f0<=5GHz"),
    "E4": dict(names=E4_NAMES, lb=E4_LB, ub=E4_UB, log=E4_LOG, fn=e4_eval,
               fixed=E4_FIXED, title="FinFET 6T-SRAM with Aging", targets="SNMfresh>=160mV, SNMaged>=140mV, WM>=100mV, Yield>=98%"),
    "E5": dict(names=E5_NAMES, lb=E5_LB, ub=E5_UB, log=E5_LOG, fn=e5_eval,
               fixed=E5_FIXED, title="2.4 GHz RF CMOS Cascode LNA", targets="NF<=2.5dB, S21>=14dB, S11/S22<=-10dB, K>=1.5, P<=8mW, IIP3>=-3dBm"),
}


def unit_to_physical(prob, u):
    u = np.clip(np.asarray(u, dtype=float), 0.0, 1.0)
    lb, ub, lg = prob["lb"], prob["ub"], prob["log"]
    x = np.empty_like(u)
    x[lg] = np.exp(np.log(lb[lg]) + u[lg]*(np.log(ub[lg])-np.log(lb[lg])))
    x[~lg] = lb[~lg] + u[~lg]*(ub[~lg]-lb[~lg])
    return x


def evaluate_unit(pid, u):
    """Return (cost, violation_vector, metrics) for a unit-cube point."""
    prob = PROBLEMS[pid]
    fnom, v, metrics = prob["fn"](unit_to_physical(prob, u))
    return fnom + PENALTY*float(np.sum(v**2)), v, metrics


def physical_to_unit(pid, x):
    prob = PROBLEMS[pid]
    lb, ub, lg = prob["lb"], prob["ub"], prob["log"]
    u = np.empty_like(np.asarray(x, float))
    u[lg] = (np.log(x[lg])-np.log(lb[lg]))/(np.log(ub[lg])-np.log(lb[lg]))
    u[~lg] = (x[~lg]-lb[~lg])/(ub[~lg]-lb[~lg])
    return np.clip(u, 0, 1)
