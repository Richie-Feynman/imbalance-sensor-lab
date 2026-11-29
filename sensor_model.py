"""Physics model for the Imbalance-Monitoring MEMS Accelerometer Lab.

Capacitive MEMS accelerometer (proof mass - spring - damper, differential
parallel-plate readout) mounted on a motor bearing housing, used to measure the
1X (once-per-revolution) imbalance vibration.

Model elements
--------------
* Mechanics: proof mass m, spring k (cubic hardening beta), damping coefficient
  c = 2*zeta*sqrt(k*m) (fixed by the gas-film design).
* Electrostatics: differential bias Vb on plates of area A and gap d0 gives a
  negative spring k_el = 2*eps0*A*Vb^2/d0^3 and a cubic softening term
  2*k_el/d0^2  ->  k_eff = k - k_el (pull-in when k_eff <= 0).
* Readout: V_out = G*Vb*x/d0 (voltage-mode differential half bridge),
  followed by a 2nd-order Butterworth anti-alias / measurement filter (BW) and
  an N-bit ADC with full scale +/-FS.
* Noise: Brownian sqrt(4 kB T c)/m, amplifier e_n*G, ADC quantisation q/sqrt(12).
* Temperature: k(T) = k (1 + TCk (T - 25 C)).
* Application: imbalance U (g*mm) on a rotor whose housing has effective mass
  M_eff gives a 1X housing acceleration a = U*w^2/M_eff.
"""
from __future__ import annotations

import numpy as np

KB = 1.380649e-23
EPS0 = 8.8541878128e-12
G0 = 9.80665
T_REF = 25.0

# ----------------------------------------------------------------------------
# Parameters
# ----------------------------------------------------------------------------
# key: (label, unit, default, min, max, step, group, help)
PARAMS = {
    # mechanical
    "m_mg":    ("Proof mass m", "mg", 2.0, 0.2, 10.0, 0.1, "Mechanical", "Seismic (proof) mass"),
    "k":       ("Spring stiffness k", "N/m", 200.0, 10.0, 1000.0, 5.0, "Mechanical", "Linear suspension stiffness"),
    "zeta":    ("Damping ratio ζ", "-", 0.70, 0.05, 2.0, 0.01, "Mechanical", "Nominal ratio c/(2√(km)); sets gas-film damping c"),
    "beta":    ("Cubic hardening β", "-", 2.0, 0.0, 10.0, 0.1, "Mechanical", "k3 = β·k/d0² (spring non-linearity)"),
    "tck_ppm": ("Stiffness temp. coeff.", "ppm/K", -60.0, -200.0, 0.0, 5.0, "Mechanical", "Silicon Young's modulus drift"),
    # transducer / electrical
    "d0_um":   ("Electrode gap d0", "µm", 2.0, 0.5, 6.0, 0.1, "Transducer", "Nominal plate gap"),
    "area_mm2": ("Electrode area A", "mm²", 0.5, 0.05, 3.0, 0.05, "Transducer", "Total overlap area of one capacitor (comb fingers)"),
    "vb":      ("Bias voltage Vb", "V", 5.0, 0.5, 15.0, 0.1, "Transducer", "Differential bridge excitation"),
    "gain":    ("Amplifier gain G", "V/V", 2.5, 0.5, 20.0, 0.1, "Electronics", "Charge/voltage amplifier gain"),
    "en_uv":   ("Amplifier noise e_n", "µV/√Hz", 12.0, 1.0, 50.0, 0.5, "Electronics", "Input-referred amplifier voltage noise"),
    "bw_hz":   ("Measurement bandwidth", "Hz", 1000.0, 100.0, 3000.0, 50.0, "Electronics", "2nd-order Butterworth low-pass cut-off"),
    "adc_bits": ("ADC resolution", "bit", 16, 8, 24, 1, "Electronics", "Converter word length"),
    "adc_fs":  ("ADC full scale ±FS", "V", 2.5, 0.5, 5.0, 0.1, "Electronics", "Bipolar input range"),
    "fs_hz":   ("Sampling rate", "Hz", 4096.0, 1024.0, 16384.0, 256.0, "Electronics", "ADC sample rate"),
    # operating point / application
    "amax_g":  ("Required range ±a_max", "g", 4.0, 1.0, 16.0, 0.5, "Application", "Largest housing acceleration to measure"),
    "temp_c":  ("Housing temperature", "°C", 70.0, -20.0, 120.0, 1.0, "Application", "Operating temperature for drift check"),
    "rpm_min": ("Minimum motor speed", "rpm", 750.0, 300.0, 3000.0, 50.0, "Application", "Lowest running speed (VFD)"),
    "rpm_max": ("Maximum motor speed", "rpm", 3000.0, 600.0, 6000.0, 50.0, "Application", "Highest running speed"),
    "u_gmm":   ("Healthy residual imbalance U", "g·mm", 200.0, 10.0, 2000.0, 10.0, "Application", "e.g. ISO 21940 G6.3 for a 10 kg rotor at 3000 rpm"),
    "fault_x": ("Fault imbalance factor", "×", 3.0, 1.2, 10.0, 0.1, "Application", "Faulty imbalance = factor × healthy"),
    "meff_kg": ("Effective housing mass M_eff", "kg", 20.0, 2.0, 200.0, 1.0, "Application", "Converts imbalance force to housing acceleration"),
    "nrev":    ("Revolutions per analysis block", "rev", 8, 2, 64, 1, "Application", "Order-tracking block length"),
}

DEFAULTS = {k: v[2] for k, v in PARAMS.items()}

# Design requirements (derived in Milestone 2)
REQ = {
    "flat_pct": 5.0,       # max |response error| in 12.5-500 Hz (%)
    "f_hi": 500.0,          # upper analysis frequency (10X at 3000 rpm)
    "nonlin_pct": 1.0,     # max non-linearity over +/-a_max (% FS)
    "gap_ratio": 0.30,     # max x/d0 at a_max
    "el_ratio": 0.50,      # max k_el/k (pull-in margin)
    "snr_db": 20.0,        # min SNR of healthy 1X component at rpm_min
    "vnoise_mms": 0.07,    # max velocity-noise RMS 10-1000 Hz (10% of ISO 0.71 mm/s)
    "drift_pct": 1.0,      # max sensitivity change at operating temperature
    "headroom": 0.9,       # output swing must stay below 90% of ADC FS
}


def p_full(p: dict) -> dict:
    q = dict(DEFAULTS)
    q.update({k: v for k, v in p.items() if k in DEFAULTS})
    return q


# ----------------------------------------------------------------------------
# Core physics
# ----------------------------------------------------------------------------
def basics(p: dict, T: float | None = None) -> dict:
    m = p["m_mg"] * 1e-6
    d0 = p["d0_um"] * 1e-6
    A = p["area_mm2"] * 1e-6
    k_mech0 = p["k"]
    T = p["temp_c"] if T is None else T
    k_mech = k_mech0 * (1 + p["tck_ppm"] * 1e-6 * (T - T_REF))
    c = 2 * p["zeta"] * np.sqrt(k_mech0 * m)
    k_el = 2 * EPS0 * A * p["vb"] ** 2 / d0 ** 3
    k_eff = k_mech - k_el
    k3 = p["beta"] * k_mech0 / d0 ** 2 - 2 * k_el / d0 ** 2
    C0 = EPS0 * A / d0
    return dict(m=m, d0=d0, A=A, k_mech=k_mech, k_el=k_el, k_eff=k_eff, k3=k3,
                c=c, C0=C0, T=T)


def static_x(a_g, p: dict, T: float | None = None):
    """Proof-mass displacement (m) for static acceleration a_g (g). NaN if collapsed."""
    b = basics(p, T)
    a_g = np.asarray(a_g, float)
    F = b["m"] * G0 * a_g
    if b["k_eff"] <= 0:
        return np.full_like(a_g, np.nan)
    x = F / b["k_eff"]
    for _ in range(60):
        f = b["k_eff"] * x + b["k3"] * x ** 3 - F
        df = b["k_eff"] + 3 * b["k3"] * x ** 2
        df = np.where(df <= 0, np.nan, df)
        x = x - f / df
    x = np.where(np.abs(x) > 0.95 * b["d0"], np.nan, x)
    return x


def static_v(a_g, p: dict, T: float | None = None):
    """Output voltage (mV) for static acceleration (g), before ADC."""
    b = basics(p, T)
    return 1e3 * p["gain"] * p["vb"] * static_x(a_g, p, T) / b["d0"]


def sens_mv_per_g(p: dict, T: float | None = None) -> float:
    b = basics(p, T)
    if b["k_eff"] <= 0:
        return np.nan
    return 1e3 * p["gain"] * p["vb"] / b["d0"] * b["m"] * G0 / b["k_eff"]


def h_mech(f, p: dict):
    b = basics(p)
    f = np.asarray(f, float)
    if b["k_eff"] <= 0:
        return np.full(f.shape, np.nan, complex)
    wn = np.sqrt(b["k_eff"] / b["m"])
    zeta_eff = b["c"] / (2 * np.sqrt(b["k_eff"] * b["m"]))
    r = 2 * np.pi * f / wn
    return 1 / (1 - r ** 2 + 2j * zeta_eff * r)


def h_filter(f, p: dict):
    s = 1j * np.asarray(f, float) / p["bw_hz"]
    return 1 / (s ** 2 + np.sqrt(2) * s + 1)


def h_total(f, p: dict):
    return h_mech(f, p) * h_filter(f, p)


def noise(p: dict) -> dict:
    """Input-referred noise densities in ug/rtHz and RMS figures."""
    b = basics(p)
    S = sens_mv_per_g(p) * 1e-3          # V/g
    if not np.isfinite(S):
        return dict(brown=np.nan, elec=np.nan, adc=np.nan, total=np.nan,
                    rms_mg=np.nan, vel_mms=np.nan)
    brown = np.sqrt(4 * KB * (b["T"] + 273.15) * b["c"]) / b["m"] / G0 * 1e6
    elec = p["en_uv"] * 1e-6 * p["gain"] / S * 1e6
    q = 2 * p["adc_fs"] / 2 ** int(p["adc_bits"])
    adc = q / np.sqrt(12) / np.sqrt(p["fs_hz"] / 2) / S * 1e6
    tot = np.sqrt(brown ** 2 + elec ** 2 + adc ** 2)
    enbw = 1.11 * p["bw_hz"]
    rms_mg = tot * np.sqrt(enbw) * 1e-3
    # velocity noise RMS 10 Hz .. min(1 kHz, BW): integral of (a_n/(2 pi f))^2 df
    fhi = min(1000.0, p["bw_hz"])
    an = tot * 1e-6 * G0
    vel = an / (2 * np.pi) * np.sqrt(1 / 10.0 - 1 / fhi) * 1e3     # mm/s
    return dict(brown=brown, elec=elec, adc=adc, total=tot, rms_mg=rms_mg, vel_mms=vel)


def imbalance_accel_mg(u_gmm, rpm, meff):
    w = 2 * np.pi * np.asarray(rpm) / 60
    return u_gmm * 1e-6 * w ** 2 / meff / G0 * 1e3


def f3db(p: dict) -> float:
    f = np.logspace(0, 5, 4000)
    h = np.abs(h_total(f, p))
    if not np.all(np.isfinite(h)):
        return np.nan
    idx = np.where(h < 1 / np.sqrt(2))[0]
    return float(f[idx[0]]) if idx.size else np.nan


def nonlinearity_pct(p: dict) -> float:
    a = np.linspace(-p["amax_g"], p["amax_g"], 81)
    v = static_v(a, p, T_REF)
    if not np.all(np.isfinite(v)):
        return np.nan
    fit = np.polyfit(a, v, 1)
    return float(100 * np.max(np.abs(v - np.polyval(fit, a))) / (v.max() - v.min()))


def metrics(p: dict) -> dict:
    p = p_full(p)
    b = basics(p)
    out = {}
    out["k_el (N/m)"] = b["k_el"]
    out["k_eff (N/m)"] = b["k_eff"]
    out["k_el/k"] = b["k_el"] / p["k"]
    collapsed = b["k_eff"] <= 0
    out["collapsed"] = bool(collapsed)
    wn = np.sqrt(max(b["k_eff"], 1e-30) / b["m"])
    out["f0 (Hz)"] = wn / (2 * np.pi) if not collapsed else np.nan
    out["zeta_eff"] = b["c"] / (2 * np.sqrt(max(b["k_eff"], 1e-30) * b["m"])) if not collapsed else np.nan
    out["f-3dB (Hz)"] = f3db(p)
    out["C0 (pF)"] = b["C0"] * 1e12
    S = sens_mv_per_g(p, T_REF)
    out["S (mV/g)"] = S
    out["S_mech (nm/g)"] = b["m"] * G0 / b["k_eff"] * 1e9 if not collapsed else np.nan
    out["dC (fF/g)"] = b["C0"] * (b["m"] * G0 / b["k_eff"]) / b["d0"] * 1e15 if not collapsed else np.nan
    xmax = static_x(np.array([p["amax_g"]]), p, T_REF)[0]
    out["x/d0 at a_max"] = xmax / b["d0"]
    out["Non-linearity (%FS)"] = nonlinearity_pct(p)
    f_band = np.linspace(p["rpm_min"] / 60, REQ["f_hi"], 400)
    err = 100 * (np.abs(h_total(f_band, p)) - 1)
    fpk = np.logspace(0, 5, 3000)
    hp = np.abs(h_total(fpk, p))
    out["Peak gain (dB)"] = float(20 * np.log10(hp.max())) if np.all(np.isfinite(hp)) else np.nan
    out["Flatness err 12.5-500 Hz (%)"] = float(np.max(np.abs(err))) if np.all(np.isfinite(err)) else np.nan
    n = noise(p)
    out["Brownian noise (ug/rtHz)"] = n["brown"]
    out["Amplifier noise (ug/rtHz)"] = n["elec"]
    out["ADC noise (ug/rtHz)"] = n["adc"]
    out["Total noise (ug/rtHz)"] = n["total"]
    out["Noise RMS in BW (mg)"] = n["rms_mg"]
    out["Velocity noise 10-1000 Hz (mm/s)"] = n["vel_mms"]
    out["Dynamic range (dB)"] = 20 * np.log10(p["amax_g"] * 1e3 / n["rms_mg"]) if np.isfinite(n["rms_mg"]) else np.nan
    # 1X detection at the lowest speed
    f1 = p["rpm_min"] / 60
    bin_hz = f1 / p["nrev"]
    a1 = imbalance_accel_mg(p["u_gmm"], p["rpm_min"], p["meff_kg"])
    nbin = n["total"] * np.sqrt(bin_hz) * 1e-3   # mg
    out["1X signal at rpm_min (mg)"] = a1
    out["Noise in 1X bin (mg)"] = nbin
    out["1X SNR at rpm_min (dB)"] = 20 * np.log10(a1 / nbin) if np.isfinite(nbin) else np.nan
    # smallest imbalance resolvable (SNR = 1 -> 3 sigma)
    out["Min. detectable U at rpm_min (g·mm)"] = 3 * nbin / a1 * p["u_gmm"] if np.isfinite(nbin) else np.nan
    # temperature
    S_T = sens_mv_per_g(p, p["temp_c"])
    out["Sensitivity drift at T (%)"] = 100 * (S_T / S - 1) if np.isfinite(S) else np.nan
    swing = static_v(np.array([p["amax_g"]]), p, p["temp_c"])[0] * 1e-3
    out["Output swing at a_max (V)"] = swing
    out["Headroom used (%)"] = 100 * abs(swing) / p["adc_fs"] if np.isfinite(swing) else np.nan
    return out


def checks(m: dict) -> dict:
    """Pass/fail for every requirement. Returns {name: (ok, value_str, limit_str)}."""
    def ok(v, lim, lower=False):
        if v is None or not np.isfinite(v):
            return False
        return v >= lim if lower else v <= lim
    c = {}
    c["No pull-in (k_el/k)"] = (ok(m["k_el/k"], REQ["el_ratio"]), f"{m['k_el/k']:.2f}", f"≤ {REQ['el_ratio']}")
    c["Flat response 12.5–500 Hz"] = (ok(m["Flatness err 12.5-500 Hz (%)"], REQ["flat_pct"]),
                                      f"{m['Flatness err 12.5-500 Hz (%)']:.2f} %", f"≤ {REQ['flat_pct']} %")
    c["Linearity over ±a_max"] = (ok(m["Non-linearity (%FS)"], REQ["nonlin_pct"]),
                                  f"{m['Non-linearity (%FS)']:.2f} %FS", f"≤ {REQ['nonlin_pct']} %FS")
    c["Proof-mass travel x/d0"] = (ok(m["x/d0 at a_max"], REQ["gap_ratio"]), f"{m['x/d0 at a_max']:.2f}", f"≤ {REQ['gap_ratio']}")
    c["No ADC clipping"] = (ok(m["Headroom used (%)"], 100 * REQ["headroom"]), f"{m['Headroom used (%)']:.0f} %", f"≤ {100*REQ['headroom']:.0f} %")
    c["1X SNR at lowest speed"] = (ok(m["1X SNR at rpm_min (dB)"], REQ["snr_db"], lower=True),
                                   f"{m['1X SNR at rpm_min (dB)']:.1f} dB", f"≥ {REQ['snr_db']} dB")
    c["Velocity noise (ISO 20816)"] = (ok(m["Velocity noise 10-1000 Hz (mm/s)"], REQ["vnoise_mms"]),
                                       f"{m['Velocity noise 10-1000 Hz (mm/s)']:.3f} mm/s", f"≤ {REQ['vnoise_mms']} mm/s")
    c["Temperature drift"] = (ok(abs(m["Sensitivity drift at T (%)"]), REQ["drift_pct"]),
                              f"{m['Sensitivity drift at T (%)']:+.2f} %", f"≤ ±{REQ['drift_pct']} %")
    return c


def all_pass(p: dict) -> bool:
    return all(v[0] for v in checks(metrics(p)).values())


# ----------------------------------------------------------------------------
# Virtual calibration
# ----------------------------------------------------------------------------
def calibration(p: dict, n_levels=11, reps=10, T=None, seed=1, ref_pct=0.02, temp_sigma=0.1):
    p = p_full(p)
    T = T_REF if T is None else T
    rng = np.random.default_rng(seed)
    lo, hi = -p["amax_g"], p["amax_g"]
    levels = np.linspace(lo, hi, n_levels)
    n = noise(p)
    sig_v = n["total"] * 1e-6 * np.sqrt(1.11 * p["bw_hz"]) * sens_mv_per_g(p, T)   # mV
    q = 2 * p["adc_fs"] / 2 ** int(p["adc_bits"]) * 1e3                               # mV
    rows = []
    for direction in ("up", "down"):
        for a in (levels if direction == "up" else levels[::-1]):
            a_act = a + rng.normal(0, ref_pct / 100 * (hi - lo), reps)
            Tt = T + rng.normal(0, temp_sigma, reps)
            v = np.array([static_v(np.array([aa]), p, tt)[0] for aa, tt in zip(a_act, Tt)])
            v = v + rng.normal(0, sig_v, reps)
            v = np.clip(v, -p["adc_fs"] * 1e3, p["adc_fs"] * 1e3)
            v = np.round(v / q) * q
            for vv in v:
                rows.append((direction, a, vv))
    d = np.array([(r[1], r[2]) for r in rows])
    X, Y = d[:, 0], d[:, 1]
    S, b0 = np.polyfit(X, Y, 1)
    r2 = 1 - np.sum((Y - (S * X + b0)) ** 2) / np.sum((Y - Y.mean()) ** 2)
    lv = np.unique(X)
    means = np.array([Y[X == v].mean() for v in lv])
    sds = np.array([Y[X == v].std(ddof=1) for v in lv])
    fs_span = abs(S) * (hi - lo)
    lin = 100 * np.max(np.abs(means - (S * lv + b0))) / fs_span
    sd_pool = np.sqrt(np.mean(sds ** 2))
    return dict(rows=rows, S=S, offset=b0, r2=r2, levels=lv, means=means, sds=sds,
                lin_pct=lin, sd_pool=sd_pool, resolution_mg=sd_pool / abs(S) * 1e3,
                lod_mg=3 * sds[len(sds) // 2] / abs(S) * 1e3)


# ----------------------------------------------------------------------------
# Imbalance detection demo (time domain run-up through the sensor model)
# ----------------------------------------------------------------------------
def runup(p: dict, duration=8.0, seed=3, misalign_mg=2.0, k_sigma=4.0, spr=64):
    p = p_full(p)
    rng = np.random.default_rng(seed)
    fs = p["fs_hz"]
    t = np.arange(0, duration, 1 / fs)
    rpm = p["rpm_min"] + (p["rpm_max"] - p["rpm_min"]) * t / duration
    f_rot = rpm / 60
    theta = 2 * np.pi * np.cumsum(f_rot) / fs
    w = 2 * np.pi * f_rot
    S = sens_mv_per_g(p, p["temp_c"])
    n = noise(p)
    sig_v = n["total"] * 1e-6 * np.sqrt(fs / 2) * S           # mV, white over Nyquist
    q = 2 * p["adc_fs"] / 2 ** int(p["adc_bits"]) * 1e3
    H1 = h_total(f_rot, p)
    H2 = h_total(2 * f_rot, p)

    def sensor_out(u_gmm, phase=0.4):
        a1 = u_gmm * 1e-6 * w ** 2 / p["meff_kg"] / G0                # g
        a = a1 * np.abs(H1) * np.cos(theta + phase + np.angle(H1))
        a += misalign_mg * 1e-3 * np.abs(H2) * np.cos(2 * theta + np.angle(H2))
        v = static_v(a, p, p["temp_c"]) + rng.normal(0, sig_v, t.size)
        v = np.clip(v, -p["adc_fs"] * 1e3, p["adc_fs"] * 1e3)
        v = np.round(v / q) * q
        return v / S                                                    # g (calibrated)

    out = {}
    for name, u in (("healthy", p["u_gmm"]), ("faulty", p["u_gmm"] * p["fault_x"])):
        a_meas = sensor_out(u)
        th_u = np.arange(theta[0], theta[-1], 2 * np.pi / spr)
        a_ang = np.interp(th_u, theta, a_meas)
        rpm_ang = np.interp(th_u, theta, rpm)
        L = spr * int(p["nrev"])
        U, sp = [], []
        for i in range(0, a_ang.size - L, L):
            X = np.fft.rfft(a_ang[i:i + L]) * 2 / L
            A1 = np.abs(X[int(p["nrev"])]) * G0                        # m/s^2
            ww = 2 * np.pi * rpm_ang[i:i + L].mean() / 60
            U.append(A1 * p["meff_kg"] / ww ** 2 * 1e6)                 # g*mm
            sp.append(rpm_ang[i:i + L].mean())
        out[name] = dict(a=a_meas, rpm_blocks=np.array(sp), U=np.array(U),
                         raw1x=np.array(U) * 1e-6 * (2 * np.pi * np.array(sp) / 60) ** 2 / p["meff_kg"] / G0 * 1e3)
        if name == "faulty":
            m_ = a_ang.size
            O = np.abs(np.fft.rfft(a_ang * np.hanning(m_))) * 2 / m_
            out["orders"] = (np.fft.rfftfreq(m_, 1 / spr), O)
            F = np.abs(np.fft.rfft(a_meas * np.hanning(a_meas.size))) * 2 / a_meas.size
            out["fft"] = (np.fft.rfftfreq(a_meas.size, 1 / fs), F)
    h = out["healthy"]["U"]
    thr = h.mean() + k_sigma * h.std(ddof=1)
    out["threshold"] = thr
    out["detect_rate"] = float(np.mean(out["faulty"]["U"] > thr))
    out["false_alarm"] = float(np.mean(h > thr))
    out["U_est_healthy"] = float(h.mean())
    out["U_est_faulty"] = float(out["faulty"]["U"].mean())
    out["t"] = t
    out["rpm"] = rpm
    return out


# ----------------------------------------------------------------------------
# Sweeps
# ----------------------------------------------------------------------------
def sweep_1d(p: dict, key: str, values) -> list[dict]:
    rows = []
    for v in values:
        q = dict(p_full(p))
        q[key] = v
        m = metrics(q)
        m[key] = v
        m["All requirements met"] = all(c[0] for c in checks(m).values())
        rows.append(m)
    return rows


def sweep_2d(p: dict, kx: str, xs, ky: str, ys, metric: str):
    Z = np.full((len(ys), len(xs)), np.nan)
    OK = np.zeros((len(ys), len(xs)), bool)
    for i, y in enumerate(ys):
        for j, x in enumerate(xs):
            q = dict(p_full(p))
            q[kx], q[ky] = x, y
            m = metrics(q)
            Z[i, j] = m[metric]
            OK[i, j] = all(c[0] for c in checks(m).values())
    return Z, OK
