"""Imbalance Sensor Lab - our own Sensor Lab Studio.

Interactive simulator for the capacitive MEMS accelerometer proposed for
early detection of rotor imbalance in industrial motors.
Run with:  streamlit run app.py
"""
import io
import time

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

import digikey as dk
import market as mk
import sensor_model as sm

st.set_page_config(page_title="Imbalance Sensor Lab", page_icon="⚙️", layout="wide")

RED, BLUE, GREY, GOLD, GREEN = "#b0302a", "#3b6ea8", "#7a7a7a", "#e8b04a", "#2e8b57"

PRESETS = {
    "Final design (Milestone 3)": dict(k=300.0, zeta=0.60),
    "Milestone 2 baseline": dict(),
    "Soft spring / high sensitivity": dict(k=100.0, vb=5.0),
    "High bias voltage (10 V)": dict(vb=10.0),
    "Consumer-IMU-like (noisy)": dict(m_mg=0.5, k=60.0, vb=1.5, en_uv=30.0, adc_bits=12),
}
GROUPS = ["Mechanical", "Transducer", "Electronics", "Application"]


# --------------------------------------------------------------------------
# State handling: presets + URL query parameters (?preset=...&k=...)
# --------------------------------------------------------------------------
def apply_preset(name):
    vals = dict(sm.DEFAULTS)
    vals.update(PRESETS[name])
    for k, v in vals.items():
        st.session_state[k] = type(sm.PARAMS[k][2])(v)


if "init" not in st.session_state:
    qp = st.query_params
    preset = qp.get("preset", "Final design (Milestone 3)")
    preset = next((p for p in PRESETS if p.lower().startswith(preset.lower())), "Final design (Milestone 3)")
    st.session_state["preset"] = preset
    apply_preset(preset)
    for k in sm.PARAMS:
        if k in qp:
            st.session_state[k] = type(sm.PARAMS[k][2])(float(qp[k]))
    st.session_state["init"] = True


def on_preset():
    apply_preset(st.session_state["preset"])


# --------------------------------------------------------------------------
# Sidebar
# --------------------------------------------------------------------------
with st.sidebar:
    st.markdown("## ⚙️ Design parameters")
    st.selectbox("Load a preset design", list(PRESETS), key="preset", on_change=on_preset)
    st.caption("Change any slider – every tab updates instantly.")
    for g in GROUPS:
        with st.expander(f"**{g}**", expanded=g in ("Mechanical", "Transducer")):
            for key, (label, unit, default, lo, hi, step, grp, hlp) in sm.PARAMS.items():
                if grp != g:
                    continue
                if isinstance(default, int):
                    st.slider(f"{label} [{unit}]", int(lo), int(hi), step=int(step), key=key, help=hlp)
                else:
                    st.slider(f"{label} [{unit}]", float(lo), float(hi), step=float(step), key=key, help=hlp)
    st.divider()
    st.caption("Team: Omar Sameh · Mazen Motawie · Ali El Din Mokhtar\n\nSensing Technology Design Project – GUC")

P = {k: st.session_state[k] for k in sm.PARAMS}
M = sm.metrics(P)
C = sm.checks(M)
n_ok = sum(v[0] for v in C.values())

# --------------------------------------------------------------------------
# Header + KPI row
# --------------------------------------------------------------------------
st.markdown("# Imbalance Sensor Lab")
st.markdown("**Capacitive MEMS accelerometer for early detection of rotor imbalance in industrial motors** — "
            "vary the design on the left and watch sensitivity, bandwidth, noise and imbalance-detection performance respond.")

if M["collapsed"]:
    st.error("⚠️ Electrostatic pull-in: the electrostatic spring k_el exceeds the mechanical spring k. "
             "Reduce bias voltage or electrode area, or increase the gap or stiffness.")

k1, k2, k3, k4, k5, k6 = st.columns(6)
fmt = lambda v, f: "—" if not np.isfinite(v) else f.format(v)
k1.metric("Sensitivity", fmt(M["S (mV/g)"], "{:.0f} mV/g"))
k2.metric("Resonance f₀", fmt(M["f0 (Hz)"], "{:.0f} Hz"))
k3.metric("–3 dB bandwidth", fmt(M["f-3dB (Hz)"], "{:.0f} Hz"))
k4.metric("Noise (µg/√Hz)", fmt(M["Total noise (ug/rtHz)"], "{:.1f}"))
k5.metric("1X SNR @ min speed", fmt(M["1X SNR at rpm_min (dB)"], "{:.1f} dB"))
k6.metric("Requirements met", f"{n_ok} / {len(C)}", delta="design OK" if n_ok == len(C) else "check failures",
          delta_color="normal" if n_ok == len(C) else "inverse")

tabs = st.tabs(["📋 Design summary", "📈 Frequency response", "📏 Static & calibration", "🔊 Noise & resolution",
                "⚙️ Imbalance detection", "🔁 Parameter sweep", "🗺️ Design map (2D)", "⚖️ Compare designs", "🛒 Market advisor"])


def layout(fig, h=380, title=None, **kw):
    fig.update_layout(height=h, margin=dict(l=10, r=10, t=95, b=10), template="plotly_white",
                      title=dict(text=title, y=0.985, yanchor="top", x=0.0, font=dict(size=15)),
                      legend=dict(orientation="h", y=1.0, yanchor="bottom", x=0), **kw)
    return fig


# --------------------------------------------------------------------------
# 1. Design summary
# --------------------------------------------------------------------------
with tabs[0]:
    c1, c2 = st.columns([1.05, 1])
    with c1:
        st.subheader("Requirement check")
        df = pd.DataFrame([{"Requirement": k, "Value": v[1], "Limit": v[2], "Status": "✅ pass" if v[0] else "❌ fail"}
                           for k, v in C.items()])
        st.dataframe(df, hide_index=True, width="stretch")
        st.caption("Limits come from the application (Milestone 2): 1X at 12.5–50 Hz, harmonics up to 10X ≈ 500 Hz, "
                   "±4 g housing vibration, ISO 20816 velocity zones, 70 °C housing temperature.")
    with c2:
        st.subheader("Derived quantities")
        keys = ["k_el (N/m)", "k_eff (N/m)", "f0 (Hz)", "zeta_eff", "f-3dB (Hz)", "C0 (pF)", "S_mech (nm/g)",
                "dC (fF/g)", "S (mV/g)", "x/d0 at a_max", "Non-linearity (%FS)", "Dynamic range (dB)",
                "Min. detectable U at rpm_min (g·mm)"]
        st.dataframe(pd.DataFrame({"Quantity": keys, "Value": [f"{M[k]:.4g}" for k in keys]}),
                     hide_index=True, width="stretch")
    with st.expander("Model equations"):
        st.latex(r"m\ddot x + c\dot x + k_{eff}x + k_3x^3 = m\,a,\quad k_{eff}=k(1+\alpha_k\Delta T)-\frac{2\varepsilon_0AV_b^2}{d_0^3},\quad c = 2\zeta\sqrt{km}")
        st.latex(r"V_{out}=G\,V_b\,\frac{x}{d_0},\qquad S=\frac{G V_b}{d_0}\frac{m g}{k_{eff}},\qquad H(j\omega)=\frac{1}{1-r^2+2j\zeta_{eff}r}\cdot H_{LPF}(j\omega)")
        st.latex(r"a_{n}=\sqrt{a_{Brown}^2+\left(\frac{e_nG}{S}\right)^2+\left(\frac{q/\sqrt{12}}{S\sqrt{f_s/2}}\right)^2},\quad a_{Brown}=\frac{\sqrt{4k_BTc}}{m},\quad a_{1X}=\frac{U\omega^2}{M_{eff}}")

# --------------------------------------------------------------------------
# 2. Frequency response
# --------------------------------------------------------------------------
with tabs[1]:
    f = np.logspace(0, 4.5, 600)
    Hm, Hf, Ht = sm.h_mech(f, P), sm.h_filter(f, P), sm.h_total(f, P)
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.65, 0.35], vertical_spacing=0.05)
    for H, name, col, dash in ((Hm, "MEMS element", BLUE, "dot"), (Hf, "Anti-alias filter", GREY, "dot"), (Ht, "Total sensor", RED, "solid")):
        fig.add_trace(go.Scatter(x=f, y=20 * np.log10(np.abs(H)), name=name, line=dict(color=col, dash=dash, width=2.5 if name == "Total sensor" else 1.5)), 1, 1)
        fig.add_trace(go.Scatter(x=f, y=np.degrees(np.unwrap(np.angle(H))), showlegend=False, line=dict(color=col, dash=dash)), 2, 1)
    for r in (1, 2):
        fig.add_vrect(x0=P["rpm_min"] / 60, x1=500, fillcolor=GOLD, opacity=0.15, line_width=0, row=r, col=1)
    fig.add_hline(y=20 * np.log10(1 + sm.REQ["flat_pct"] / 100), line_dash="dash", line_color=GREEN, row=1, col=1)
    fig.add_hline(y=20 * np.log10(1 - sm.REQ["flat_pct"] / 100), line_dash="dash", line_color=GREEN, row=1, col=1)
    fig.update_xaxes(type="log", title="Frequency (Hz)", row=2, col=1)
    fig.update_xaxes(type="log", row=1, col=1)
    fig.update_yaxes(title="Gain (dB)", range=[-20, 8], row=1, col=1)
    fig.update_yaxes(title="Phase (°)", row=2, col=1)
    st.plotly_chart(layout(fig, 520, title="Normalised frequency response (shaded: imbalance analysis band 1X … 10X, green: ±5 % flatness)"), width="stretch")
    c1, c2, c3 = st.columns(3)
    c1.metric("Flatness error in band", fmt(M["Flatness err 12.5-500 Hz (%)"], "{:.2f} %"))
    c2.metric("Effective damping ζ_eff", fmt(M["zeta_eff"], "{:.3f}"))
    c3.metric("Phase lag at 50 Hz (1X @ 3000 rpm)", fmt(-np.degrees(np.angle(sm.h_total(np.array([50.0]), P)[0])), "{:.1f} °"))
    st.info("Imbalance shows up at 1X (12.5–50 Hz). Harmonics up to 10X (≤ 500 Hz) are needed to tell imbalance from misalignment and looseness, "
            "so the response must be flat to 500 Hz. A slightly under-damped MEMS element (ζ ≈ 0.6) offsets the droop of the anti-alias filter.")

# --------------------------------------------------------------------------
# 3. Static & calibration
# --------------------------------------------------------------------------
with tabs[2]:
    c1, c2 = st.columns(2)
    a = np.linspace(-1.5 * P["amax_g"], 1.5 * P["amax_g"], 301)
    with c1:
        fig = go.Figure()
        for T, col in ((25.0, BLUE), (P["temp_c"], RED)):
            fig.add_trace(go.Scatter(x=a, y=sm.static_v(a, P, T), name=f"V_out at {T:.0f} °C", line=dict(color=col)))
        fig.add_hrect(y0=-P["adc_fs"] * 1e3, y1=P["adc_fs"] * 1e3, fillcolor=GREEN, opacity=0.07, line_width=0)
        fig.add_hline(y=P["adc_fs"] * 1e3, line_dash="dash", line_color=GREEN, annotation_text="ADC full scale")
        fig.add_hline(y=-P["adc_fs"] * 1e3, line_dash="dash", line_color=GREEN)
        fig.add_vrect(x0=-P["amax_g"], x1=P["amax_g"], fillcolor=GOLD, opacity=0.12, line_width=0)
        fig.update_xaxes(title="Acceleration (g)")
        fig.update_yaxes(title="Output (mV)")
        st.plotly_chart(layout(fig, 400, title="Static transfer curve (shaded: required ±a_max)"), width="stretch")
    with c2:
        aa = np.linspace(-P["amax_g"], P["amax_g"], 161)
        v = sm.static_v(aa, P, 25.0)
        fig = go.Figure()
        if np.all(np.isfinite(v)):
            fit = np.polyfit(aa, v, 1)
            err = 100 * (v - np.polyval(fit, aa)) / (v.max() - v.min())
            fig.add_trace(go.Scatter(x=aa, y=err, line=dict(color=RED), name="deviation from best straight line"))
        fig.add_hrect(y0=-sm.REQ["nonlin_pct"], y1=sm.REQ["nonlin_pct"], fillcolor=GREEN, opacity=0.1, line_width=0)
        fig.update_xaxes(title="Acceleration (g)")
        fig.update_yaxes(title="Non-linearity (% FS)")
        st.plotly_chart(layout(fig, 400, title=f"Non-linearity = {M['Non-linearity (%FS)']:.2f} % FS (green: ±1 % limit)"), width="stretch")

    st.subheader("Virtual calibration")
    cc1, cc2, cc3, cc4 = st.columns(4)
    nl = cc1.slider("Calibration levels", 5, 21, 11, 2)
    reps = cc2.slider("Repeats per level", 3, 30, 10)
    Tcal = cc3.slider("Calibration temperature (°C)", -20, 120, 25)
    seed = cc4.number_input("Random seed", 0, 999, 1)
    cal = sm.calibration(P, nl, reps, Tcal, seed)
    rows = pd.DataFrame(cal["rows"], columns=["sweep", "a_ref (g)", "V_out (mV)"])
    fig = go.Figure()
    for d, col in (("up", BLUE), ("down", RED)):
        r = rows[rows.sweep == d]
        fig.add_trace(go.Scatter(x=r["a_ref (g)"], y=r["V_out (mV)"], mode="markers", name=f"{d} sweep",
                                 marker=dict(color=col, size=5, opacity=0.6)))
    xx = np.linspace(-P["amax_g"], P["amax_g"], 2)
    fig.add_trace(go.Scatter(x=xx, y=cal["S"] * xx + cal["offset"], name="least-squares fit", line=dict(color="black", dash="dash")))
    fig.update_xaxes(title="Reference acceleration (g)")
    fig.update_yaxes(title="Measured output (mV)")
    c1, c2 = st.columns([2, 1])
    c1.plotly_chart(layout(fig, 380), width="stretch")
    with c2:
        st.metric("Calibrated sensitivity", f"{cal['S']:.1f} mV/g")
        st.metric("R²", f"{cal['r2']:.5f}")
        st.metric("Non-linearity", f"{cal['lin_pct']:.2f} % FS")
        st.metric("Resolution (1σ)", f"{cal['resolution_mg']:.2f} mg")
        st.metric("Limit of detection (3σ)", f"{cal['lod_mg']:.2f} mg")
        st.download_button("Download calibration data (CSV)", rows.to_csv(index=False), "calibration.csv", "text/csv")

# --------------------------------------------------------------------------
# 4. Noise & resolution
# --------------------------------------------------------------------------
with tabs[3]:
    nz = sm.noise(P)
    c1, c2 = st.columns([1, 1.4])
    with c1:
        fig = go.Figure(go.Bar(x=["Brownian (thermo-mechanical)", "Amplifier e_n", "ADC quantisation", "Total"],
                               y=[nz["brown"], nz["elec"], nz["adc"], nz["total"]],
                               marker_color=[BLUE, RED, GREY, "black"],
                               text=[f"{v:.2f}" for v in (nz["brown"], nz["elec"], nz["adc"], nz["total"])], textposition="outside"))
        fig.update_yaxes(title="Input-referred noise (µg/√Hz)", type="log")
        st.plotly_chart(layout(fig, 400, title="Noise budget"), width="stretch")
    with c2:
        rpm = np.linspace(P["rpm_min"], P["rpm_max"], 200)
        sig_h = sm.imbalance_accel_mg(P["u_gmm"], rpm, P["meff_kg"])
        sig_f = sig_h * P["fault_x"]
        nbin = nz["total"] * np.sqrt(rpm / 60 / P["nrev"]) * 1e-3
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=rpm, y=sig_f, name=f"1X signal, faulty ({P['fault_x']:.1f}×U)", line=dict(color=RED)))
        fig.add_trace(go.Scatter(x=rpm, y=sig_h, name="1X signal, healthy", line=dict(color=BLUE)))
        fig.add_trace(go.Scatter(x=rpm, y=nbin, name="noise in order-tracked 1X bin", line=dict(color="black", dash="dash")))
        fig.add_trace(go.Scatter(x=rpm, y=np.full_like(rpm, M["Noise RMS in BW (mg)"]), name="broadband noise RMS (full BW)", line=dict(color=GREY, dash="dot")))
        fig.update_yaxes(type="log", title="Acceleration (mg)")
        fig.update_xaxes(title="Motor speed (rpm)")
        st.plotly_chart(layout(fig, 400, title="Imbalance signal vs noise floor across the speed range"), width="stretch")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Noise RMS over BW", fmt(M["Noise RMS in BW (mg)"], "{:.2f} mg"))
    c2.metric("Velocity noise 10–1000 Hz", fmt(M["Velocity noise 10-1000 Hz (mm/s)"], "{:.3f} mm/s"))
    c3.metric("Dynamic range", fmt(M["Dynamic range (dB)"], "{:.1f} dB"))
    c4.metric("Min. detectable imbalance", fmt(M["Min. detectable U at rpm_min (g·mm)"], "{:.1f} g·mm"))
    st.info("The amplifier dominates the noise, and its input-referred value e_n·G/S does not depend on G: "
            "only a larger mechanical or electrostatic sensitivity (m/k, V_b/d₀) lowers it. Order tracking keeps only one narrow 1X bin, "
            "so the useful noise is far below the broadband RMS.")

# --------------------------------------------------------------------------
# 5. Imbalance detection demo
# --------------------------------------------------------------------------
with tabs[4]:
    st.markdown("A motor is run up from the minimum to the maximum speed. The signal passes through the full sensor model "
                "(frequency response, non-linearity, noise, ADC), is resampled at constant shaft angle using the Hall pulse "
                "(computed order tracking) and the speed-normalised index **U\\* = A₁ₓ·M_eff/ω²** is computed per block.")
    c1, c2, c3 = st.columns(3)
    dur = c1.slider("Run-up duration (s)", 4.0, 20.0, 8.0, 1.0)
    ksig = c2.slider("Alarm threshold (healthy mean + kσ)", 2.0, 8.0, 4.0, 0.5)
    mis = c3.slider("Misalignment 2X level (mg)", 0.0, 50.0, 2.0, 1.0)
    if M["collapsed"]:
        st.warning("Sensor collapsed – no output.")
    else:
        R = sm.runup(P, dur, 3, mis, ksig)
        d1, d2, d3, d4 = st.columns(4)
        d1.metric("Detection rate (faulty blocks)", f"{100*R['detect_rate']:.0f} %")
        d2.metric("False-alarm rate (healthy blocks)", f"{100*R['false_alarm']:.0f} %")
        d3.metric("Estimated U, healthy", f"{R['U_est_healthy']:.0f} g·mm", delta=f"true {P['u_gmm']:.0f}", delta_color="off")
        d4.metric("Estimated U, faulty", f"{R['U_est_faulty']:.0f} g·mm", delta=f"true {P['u_gmm']*P['fault_x']:.0f}", delta_color="off")
        fig = make_subplots(rows=1, cols=3, subplot_titles=("Plain FFT vs order spectrum (faulty)", "Raw 1X amplitude", "Speed-normalised index U*"))
        fr, F = R["fft"]
        fo, O = R["orders"]
        fbar = (P["rpm_min"] + P["rpm_max"]) / 120
        fig.add_trace(go.Scatter(x=fr / fbar, y=F / F.max(), name="plain FFT", line=dict(color=GREY)), 1, 1)
        fig.add_trace(go.Scatter(x=fo, y=O / O.max(), name="order spectrum", line=dict(color=RED)), 1, 1)
        fig.update_xaxes(range=[0, 4], title="Order", row=1, col=1)
        for name, col in (("healthy", BLUE), ("faulty", RED)):
            fig.add_trace(go.Scatter(x=R[name]["rpm_blocks"], y=R[name]["raw1x"], name=f"{name}", line=dict(color=col), showlegend=False), 1, 2)
            fig.add_trace(go.Scatter(x=R[name]["rpm_blocks"], y=R[name]["U"], name=f"{name} rotor", line=dict(color=col)), 1, 3)
        fig.add_hline(y=R["threshold"], line_dash="dash", line_color="black", annotation_text="alarm threshold", row=1, col=3)
        fig.update_xaxes(title="Speed (rpm)", row=1, col=2)
        fig.update_xaxes(title="Speed (rpm)", row=1, col=3)
        fig.update_yaxes(title="A₁ₓ (mg)", row=1, col=2)
        fig.update_yaxes(title="U* (g·mm)", row=1, col=3)
        layout(fig, 450)
        fig.update_layout(legend=dict(orientation="h", y=-0.28, yanchor="top", x=0), margin=dict(t=40, b=10))
        st.plotly_chart(fig, width="stretch")
        t = R["t"]
        sel = t < 0.5
        fig = go.Figure(go.Scatter(x=t[sel], y=R["faulty"]["a"][sel] * 1e3, line=dict(color=RED, width=1), name="measured (faulty)"))
        fig.update_xaxes(title="Time (s)")
        fig.update_yaxes(title="Acceleration (mg)")
        st.plotly_chart(layout(fig, 260, title="First 0.5 s of the measured housing acceleration"), width="stretch")

# --------------------------------------------------------------------------
# 6. Parameter sweep (1D)
# --------------------------------------------------------------------------
SWEEPABLE = ["m_mg", "k", "zeta", "d0_um", "area_mm2", "vb", "gain", "en_uv", "bw_hz", "adc_bits", "beta", "temp_c"]
METRICS = ["S (mV/g)", "f0 (Hz)", "f-3dB (Hz)", "Flatness err 12.5-500 Hz (%)", "Non-linearity (%FS)", "x/d0 at a_max",
           "Headroom used (%)", "k_el/k", "Total noise (ug/rtHz)", "1X SNR at rpm_min (dB)",
           "Velocity noise 10-1000 Hz (mm/s)", "Dynamic range (dB)", "Sensitivity drift at T (%)", "Min. detectable U at rpm_min (g·mm)"]
LIMITS = {"Flatness err 12.5-500 Hz (%)": sm.REQ["flat_pct"], "Non-linearity (%FS)": sm.REQ["nonlin_pct"],
          "x/d0 at a_max": sm.REQ["gap_ratio"], "Headroom used (%)": 100 * sm.REQ["headroom"], "k_el/k": sm.REQ["el_ratio"],
          "1X SNR at rpm_min (dB)": sm.REQ["snr_db"], "Velocity noise 10-1000 Hz (mm/s)": sm.REQ["vnoise_mms"]}
lab = lambda k: f"{sm.PARAMS[k][0]} [{sm.PARAMS[k][1]}]"

with tabs[5]:
    c1, c2, c3 = st.columns([1.2, 1.6, 0.8])
    key = c1.selectbox("Variable to sweep", SWEEPABLE, index=1, format_func=lab)
    lo, hi = float(sm.PARAMS[key][3]), float(sm.PARAMS[key][4])
    rng_ = c2.slider("Sweep range", lo, hi, (lo, hi), key=f"rng_{key}")
    npts = c3.slider("Points", 5, 80, 40)
    mets = st.multiselect("Performance metrics to plot", METRICS,
                          default=["S (mV/g)", "f0 (Hz)", "Flatness err 12.5-500 Hz (%)", "Non-linearity (%FS)",
                                   "Headroom used (%)", "1X SNR at rpm_min (dB)"])
    vals = np.linspace(rng_[0], rng_[1], npts)
    if isinstance(sm.PARAMS[key][2], int):
        vals = np.unique(np.round(vals).astype(int))
    rows = sm.sweep_1d(P, key, vals)
    df = pd.DataFrame(rows)
    if mets:
        ncol = 3
        nrow = int(np.ceil(len(mets) / ncol))
        fig = make_subplots(rows=nrow, cols=ncol, subplot_titles=mets, horizontal_spacing=0.07, vertical_spacing=0.14)
        okv = df[key][df["All requirements met"]]
        for i, mt in enumerate(mets):
            r, c = i // ncol + 1, i % ncol + 1
            fig.add_trace(go.Scatter(x=df[key], y=df[mt], mode="lines+markers", marker=dict(size=4), line=dict(color=RED), showlegend=False), r, c)
            if len(okv):
                fig.add_vrect(x0=okv.min(), x1=okv.max(), fillcolor=GREEN, opacity=0.1, line_width=0, row=r, col=c)
            fig.add_vline(x=P[key], line_dash="dot", line_color=BLUE, row=r, col=c)
            if mt in LIMITS:
                fig.add_hline(y=LIMITS[mt], line_dash="dash", line_color="black", row=r, col=c)
            fig.update_xaxes(title=lab(key) if r == nrow else None, row=r, col=c)
        st.plotly_chart(layout(fig, 320 * nrow, title="Green band: all requirements met · blue dotted: current design · dashed: requirement limit"),
                        width="stretch")
    st.dataframe(df[[key] + mets + ["All requirements met"]].round(4), hide_index=True, width="stretch")
    st.download_button("Download sweep (CSV)", df.to_csv(index=False), f"sweep_{key}.csv", "text/csv")

# --------------------------------------------------------------------------
# 7. Design map (2D)
# --------------------------------------------------------------------------
with tabs[6]:
    c1, c2, c3 = st.columns(3)
    kx = c1.selectbox("x-axis variable", SWEEPABLE, index=1, format_func=lab, key="kx")
    ky = c2.selectbox("y-axis variable", SWEEPABLE, index=5, format_func=lab, key="ky")
    met = c3.selectbox("Colour = metric", METRICS, index=METRICS.index("1X SNR at rpm_min (dB)"))
    c1, c2, c3 = st.columns(3)
    rx = c1.slider("x range", float(sm.PARAMS[kx][3]), float(sm.PARAMS[kx][4]),
                   (float(sm.PARAMS[kx][3]), float(sm.PARAMS[kx][4])), key=f"rx_{kx}")
    ry = c2.slider("y range", float(sm.PARAMS[ky][3]), float(sm.PARAMS[ky][4]),
                   (float(sm.PARAMS[ky][3]), float(sm.PARAMS[ky][4])), key=f"ry_{ky}")
    ng = c3.slider("Grid resolution", 10, 50, 30)
    if kx == ky:
        st.warning("Choose two different variables.")
    else:
        xs, ys = np.linspace(*rx, ng), np.linspace(*ry, ng)
        Z, OK = sm.sweep_2d(P, kx, xs, ky, ys, met)
        fig = go.Figure(go.Heatmap(x=xs, y=ys, z=Z, colorscale="Viridis", colorbar=dict(title=met[:18])))
        fig.add_trace(go.Contour(x=xs, y=ys, z=OK.astype(float), showscale=False, contours=dict(start=0.5, end=0.5, coloring="none"),
                                 line=dict(color="white", width=3), name="feasible boundary"))
        fig.add_trace(go.Scatter(x=[P[kx]], y=[P[ky]], mode="markers", marker=dict(symbol="star", size=16, color=RED, line=dict(color="white", width=1)),
                                 name="current design"))
        fig.update_xaxes(title=lab(kx))
        fig.update_yaxes(title=lab(ky))
        st.plotly_chart(layout(fig, 540, title="White contour encloses designs that meet all requirements"), width="stretch")
        st.caption(f"{OK.mean()*100:.0f} % of the grid meets every requirement.")

# --------------------------------------------------------------------------
# 8. Compare designs
# --------------------------------------------------------------------------
with tabs[7]:
    sel = st.multiselect("Designs to compare (current sidebar design is always included)", list(PRESETS), default=list(PRESETS)[:3])
    designs = {"Current (sidebar)": P}
    for s_ in sel:
        q = dict(sm.DEFAULTS)
        q.update(PRESETS[s_])
        designs[s_] = q
    cols = ["S (mV/g)", "f0 (Hz)", "f-3dB (Hz)", "Flatness err 12.5-500 Hz (%)", "Non-linearity (%FS)", "Headroom used (%)",
            "Total noise (ug/rtHz)", "1X SNR at rpm_min (dB)", "k_el/k"]
    tab = []
    fig = go.Figure()
    palette = [RED, BLUE, GREY, GREEN, GOLD, "purple"]
    f = np.logspace(0, 4.3, 400)
    for i, (n_, q) in enumerate(designs.items()):
        mm = sm.metrics(q)
        cc = sm.checks(mm)
        tab.append({"Design": n_, **{c: round(mm[c], 3) for c in cols}, "Req. met": f"{sum(v[0] for v in cc.values())}/{len(cc)}"})
        fig.add_trace(go.Scatter(x=f, y=np.abs(sm.h_total(f, q)) * mm["S (mV/g)"], name=n_, line=dict(color=palette[i % 6])))
    st.dataframe(pd.DataFrame(tab), hide_index=True, width="stretch")
    fig.add_vrect(x0=12.5, x1=500, fillcolor=GOLD, opacity=0.15, line_width=0)
    fig.update_xaxes(type="log", title="Frequency (Hz)")
    fig.update_yaxes(type="log", title="Sensitivity |S(f)| (mV/g)")
    st.plotly_chart(layout(fig, 420, title="Absolute frequency response of the compared designs"), width="stretch")


# --------------------------------------------------------------------------
# 9. Market advisor
# --------------------------------------------------------------------------
with tabs[8]:
    st.markdown("### 🛒 Market advisor – which off-the-shelf accelerometer should we buy?")
    st.markdown(f"Eight real MEMS accelerometers are run through **the same application model** as our design, using the "
                f"*Application* settings in the sidebar (speed {P['rpm_min']:.0f}–{P['rpm_max']:.0f} rpm, ±{P['amax_g']:.0f} g, "
                f"{P['temp_c']:.0f} °C, U = {P['u_gmm']:.0f} g·mm). Specs and prices: manufacturer pages and distributors, "
                f"snapshot {mk.SNAPSHOT_DATE} – use the live links to check today's price and stock.")
    # ---- live Digi-Key data (optional) ---------------------------------------
    try:
        creds = dk.credentials(st.secrets)
    except Exception:
        creds = dk.credentials(None)
    live, live_time, live_err = {}, None, None
    if creds:
        cid, csec, sandbox = creds

        @st.cache_data(ttl=6 * 3600, show_spinner="Fetching live prices from Digi-Key…")
        def _dk_prices(queries: tuple, sandbox: bool, _cid: str, _sec: str):
            cl = dk.DigiKeyClient(_cid, _sec, sandbox=sandbox)
            out = {}
            for q in queries:
                try:
                    p_ = dk.pick_match(cl.keyword_search(q, limit=10), q)
                    out[q] = dk.product_summary(p_) if p_ else {"error": "not found"}
                except dk.DigiKeyError as e:
                    if "connect" in str(e) or "credentials" in str(e):
                        raise          # not cached: retried on the next visit
                    out[q] = {"error": str(e)}
            return out, time.strftime("%d %b %Y %H:%M UTC", time.gmtime())

        try:
            live, live_time = _dk_prices(tuple(p_["dk_query"] for p_ in mk.PARTS), sandbox, cid, csec)
            n_ok = sum(1 for v in live.values() if not v.get("error"))
            if n_ok == 0:
                live_err = next(iter(live.values())).get("error")
        except Exception as e:  # noqa: BLE001
            live_err = str(e)
        cA, cB = st.columns([4, 1])
        if live_err:
            cA.warning(f"Digi-Key API unavailable ({live_err}) – showing the {mk.SNAPSHOT_DATE} snapshot.")
        else:
            cA.success(f"🟢 Live prices, stock and status from the Digi-Key API{' (sandbox)' if sandbox else ''} – "
                       f"fetched {live_time}, refreshed every 6 h. {n_ok}/{len(mk.PARTS)} parts matched.")
        if cB.button("Refresh now"):
            _dk_prices.clear()
            st.rerun()
    else:
        st.info(f"⚪ Prices are the {mk.SNAPSHOT_DATE} snapshot. Add Digi-Key API keys (Streamlit secrets → "
                "`[digikey] client_id / client_secret`) to switch on live prices, stock and part discovery.")

    c1, c2, c3, c4 = st.columns(4)
    budget = c1.slider("Budget per measurement point (USD)", 5, 200, 50, 5)
    w_perf = c2.slider("Priority: performance", 0, 10, 6)
    w_cost = c3.slider("Priority: low cost", 0, 10, 5)
    w_int = c4.slider("Priority: easy integration (ESP32, 3-axis)", 0, 10, 4)
    only_active = st.toggle("Hide parts that are end-of-life", value=False)

    # ---- discovery of further parts on Digi-Key -------------------------------
    extra_parts = []
    if creds and not live_err:
        with st.expander("🔎 Discover more accelerometers on Digi-Key", expanded=False):
            st.markdown("Search Digi-Key's catalogue. Range, bandwidth, axes and temperature are read from Digi-Key's "
                        "parameters and pre-screened against our application. Noise density is not a Digi-Key field: "
                        "type it in from the datasheet to add a part to the ranking.")
            d1, d2, d3 = st.columns([3, 1, 1])
            kw = d1.text_input("Keywords", "accelerometer vibration 3 axis digital")
            lim = d2.slider("Results", 10, 50, 25, 5)
            instock = d3.toggle("In stock only", value=True)

            @st.cache_data(ttl=6 * 3600, show_spinner="Searching Digi-Key…")
            def _dk_discover(kw: str, lim: int, instock: bool, sandbox: bool, _cid: str, _sec: str):
                cl = dk.DigiKeyClient(_cid, _sec, sandbox=sandbox)
                resp = cl.keyword_search(kw, limit=lim, in_stock=instock)
                return [dk.discovered_part(p_) for p_ in (resp.get("Products") or [])]

            if st.button("Search Digi-Key"):
                try:
                    st.session_state["dk_found"] = _dk_discover(kw, lim, instock, creds[2], creds[0], creds[1])
                except Exception as e:  # noqa: BLE001
                    st.error(f"Search failed: {e}")
            found = [f for f in st.session_state.get("dk_found", []) if f["part"] not in {p_["dk_query"] for p_ in mk.PARTS}]
            if found:
                f_hi = 10 * P["rpm_max"] / 60
                df = pd.DataFrame([{
                    "Part": f["part"], "Maker": f["maker"], "Range (±g)": f["range_g"], "Bandwidth (Hz)": f["bw_hz"],
                    "Axes": f["axes"], "Max T (°C)": f["tmax"], "Status": f["status"], "Price qty 1 (USD)": f["price_usd"],
                    "Stock": f["stock"],
                    "Pre-screen": "✅" if (f["range_g"] or 0) >= P["amax_g"] and (f["bw_hz"] or 0) >= f_hi
                    and (f["tmax"] or 0) >= P["temp_c"] + 10 and f["status"] == "Active" else "❌",
                    "Noise (µg/√Hz) from datasheet": np.nan} for f in found])
                ed = st.data_editor(df, hide_index=True, width="stretch", key="dk_editor",
                                    disabled=[c for c in df.columns if not c.startswith("Noise")],
                                    column_config={"Noise (µg/√Hz) from datasheet": st.column_config.NumberColumn(
                                        min_value=1.0, max_value=5000.0, step=0.5,
                                        help="Noise spectral density from the part's datasheet")})
                noise_by = {r_["Part"]: r_["Noise (µg/√Hz) from datasheet"] for _, r_ in ed.iterrows()}
                extra_parts = mk.discovered_to_parts(found, noise_by)
                if extra_parts:
                    st.caption(f"{len(extra_parts)} discovered part(s) added to the ranking below.")

    rows = []
    for part in [mk.with_live(p_, live.get(p_["dk_query"])) for p_ in mk.PARTS] + extra_parts:
        if only_active and part["status"] != "Active":
            continue
        ev = mk.evaluate(part, P)
        rows.append(dict(part=part, ev=ev, score=mk.score(ev, part, w_perf, w_cost, w_int, budget)))
    rows.sort(key=lambda r: -r["score"])
    adv = mk.advise(rows, budget)

    # ---- advisor summary
    st.markdown("#### Advisor summary")
    if adv["best"] is None:
        st.warning(f"No part meets every requirement within ${budget}. Raise the budget or relax the application "
                   "settings (e.g. lower the housing temperature or the required range).")
    else:
        b, cheap, perf = adv["best"], adv["budget"], adv["performance"]
        def why(r):
            p_, e_ = r["part"], r["ev"]
            cost = "price n/a" if e_["cost"] is None else f"${e_['cost']:.2f}" + (" for 2 units" if e_["n_units"] == 2 else "")
            return (f"{p_['noise']:g} µg/√Hz, {p_['bw_hz']/1000:g} kHz bandwidth, ±{p_['range_g']} g, {cost}; "
                    f"1X SNR {e_['snr']:.0f} dB at {P['rpm_min']:.0f} rpm, detects imbalance changes down to "
                    f"{e_['minU']:.0f} g·mm.")
        st.success(f"**Recommended: {b['part']['part']}** ({b['part']['maker']}) – score {b['score']:.0f}/100. {why(b)} "
                   f"{b['part']['notes']}")
        cols = st.columns(2)
        if cheap is not b:
            cols[0].info(f"**Budget pick: {cheap['part']['part']}** – cheapest part that passes every check. {why(cheap)}")
        else:
            cols[0].info(f"**Budget pick:** the recommended part is also the cheapest one that passes every check.")
        if perf is not b:
            cols[1].info(f"**Best raw performance: {perf['part']['part']}** – largest SNR and bandwidth margin. {why(perf)}")
        else:
            cols[1].info("**Best raw performance:** the recommended part also has the largest performance margin.")
    if adv["avoid"]:
        txt = "; ".join(f"**{r['part']['part']}** ({', '.join(mk.failed(r['ev'])) or r['part']['status']})" for r in adv["avoid"])
        st.error(f"**Not recommended:** {txt}.")
    S_our = M["Total noise (ug/rtHz)"]
    st.caption(f"For comparison, our simulated custom design has {S_our:.0f} µg/√Hz and a {M['f-3dB (Hz)']:.0f} Hz bandwidth. "
               "A purchased part is how the prototype would be built in practice; the simulator remains the tool for "
               "understanding the trade-offs inside it.")

    # ---- comparison table
    st.markdown("#### Comparison")
    tab = []
    for r in rows:
        p_, e_ = r["part"], r["ev"]
        tab.append({"Score": round(r["score"]), "Part": p_["part"], "Maker": p_["maker"], "Type": p_["kind"],
                    "Range (±g)": p_["range_g"], "Noise (µg/√Hz)": p_["noise"], "Bandwidth (Hz)": p_["bw_hz"],
                    "Axes": p_["axes"], "Interface": p_["interface"], "Max T (°C)": p_["tmax"], "Status": p_["status"],
                    "Cost / point (USD)": None if e_["cost"] is None else round(e_["cost"], 2),
                    "Price source": p_.get("price_source", "Digi-Key live" if p_ in extra_parts else "snapshot"),
                    "Digi-Key stock": p_.get("stock"),
                    "1X SNR (dB)": round(e_["snr"], 1), "Vel. noise (mm/s)": round(e_["vel"], 3),
                    "Checks passed": f"{e_['n_pass']}/{len(e_['checks'])}"})
    st.dataframe(pd.DataFrame(tab), hide_index=True, width="stretch")

    # ---- chart
    fig = go.Figure()
    for r in rows:
        p_, e_ = r["part"], r["ev"]
        x = e_["cost"] if e_["cost"] is not None else 1.5
        fig.add_trace(go.Scatter(x=[x], y=[p_["noise"]], mode="markers+text", text=[p_["part"]], textposition="top center" if e_["cost"] is not None else "middle right",
                                 marker=dict(size=10 + r["score"] / 4, color=GREEN if e_["all_pass"] else RED,
                                             symbol="circle" if e_["cost"] is not None else "x", line=dict(color="white", width=1)),
                                 showlegend=False, hovertext=p_["price_note"]))
    fig.add_trace(go.Scatter(x=[1, 400], y=[S_our, S_our], mode="lines", line=dict(dash="dot", color=BLUE), name="our design (noise)"))
    fig.add_trace(go.Scatter(x=[budget, budget], y=[10, 1000], mode="lines", line=dict(dash="dash", color="black"), name="budget"))
    fig.update_xaxes(type="log", range=[0, np.log10(400)], title="Cost per measurement point (USD, log) – × = no current price")
    fig.update_yaxes(type="log", range=[1, 3], title="Noise density (µg/√Hz, log)")
    st.plotly_chart(layout(fig, 430, title="Price vs noise (green: passes all checks, bubble size: score)"), width="stretch")

    # ---- details + live links
    st.markdown("#### Check live prices and datasheets")
    for r in rows:
        p_, e_ = r["part"], r["ev"]
        with st.expander(f"{p_['part']} – {p_['maker']} – {p_['price_note']}"):
            cc = st.columns([2, 1])
            cc[0].markdown(f"{p_['notes']}\n\n" + "  \n".join(f"{'✅' if v else '❌'} {k}" for k, v in e_["checks"].items()))
            links = mk.search_links(p_["part"])
            cc[1].markdown((f"[Digi-Key product page]({p_['dk_url']})  \n" if p_.get("dk_url") else "") +
                           f"[Manufacturer page]({p_['source']})  \n" +"  \n".join(f"[{k} search]({v})" for k, v in links.items()))
