"""
Interactive single-cell proteome dynamics simulation.

Visualises Simpson's paradox in the pᴿ–κ plane:
  red  = low-nutrition population
  blue = high-nutrition population
Three linear trendlines: per-population + combined, with slope annotations.

Usage
-----
    pip install dash
    python -m unused.proteome_exploration.interactive_app   (from the repo root)
    Open http://127.0.0.1:8050
"""

import numpy as np
from scipy import optimize
import dash
from dash import dcc, html, Input, Output
import plotly.graph_objects as go

# ── Integration constant ───────────────────────────────────────────────────────
DT = 0.002
SQRT_DT = np.sqrt(DT)

# ── Parameter configuration ────────────────────────────────────────────────────
# (id, display label, default value, slider min, slider max, log-scale?)
PARAM_CFG = [
    ("AN", "A_N", 1e-3, 1e-5, 5e-3, True),
    ("AT", "A_T", 1e-4, 1e-6, 5e-4, True),
    ("kt0", "k_t0", 2.6, 0.1, 10.0, False),
    ("kn_low", "k_n (low nut.)", 4.8, 0.1, 20.0, False),
    ("kn_high", "k_n (high nut.)", 10.0, 1.0, 50.0, False),
    ("pR_min", "p_R,min", 0.049, 0.001, 0.25, False),
    ("pR_max", "p_R,max", 0.55, 0.2, 1.0, False),
    ("alpha", "α  (pX only)", 4.5, 0.1, 20.0, False),
    ("beta", "β  (pX only)", 1.1, 0.1, 10.0, False),
]

# Upper bound for noise σ (diffusion coefficient) of each parameter
_NOISE_MAX = {
    "AN": 3e-4, "AT": 3e-5, "kt0": 1.0,
    "kn_low": 2.0, "kn_high": 5.0,
    "pR_min": 0.02, "pR_max": 0.1,
    "alpha": 2.0, "beta": 0.5,
    "fR": 0.1,
    "a": 5e-3,
    "pR": 0.15,
}


# ── Model ──────────────────────────────────────────────────────────────────────

def _a_step_implicit(a_start, pR, kn_e, AN_e, kt_e, AT_e, pRmax_e, pRmin_e, dt, n_iters=10):
    """Backward (implicit) Euler step for the stiff nutrient variable a: solves
    x = a_start + dt*F(x) for the new a via bracketed bisection, instead of
    forward-Euler stepping the deterministic drift F (which is locally very
    stiff near a≈AT and overshoots past a=0 under noisy/fast-varying
    parameters -- see the a≈AT gotcha in prot_single_cell_sim.py/CLAUDE.md,
    where the same instability was diagnosed and fixed as a_step_implicit).
    a=0 is a provable entrance boundary whenever pRmax_e >= pR (the normal
    case): F(0) = kn_e*(pRmax_e-pR) >= 0, so the bisection bracket (0, U)
    with U = max(a_start + dt*F(0), 0) structurally forbids a from crossing
    zero. a_start should already be clipped to >=0 (i.e. any additive noise
    on a applied before calling this, not inside it)."""
    def F(x):
        f_x = 1.0/(1.0 + (x/AN_e)**2)
        g_x = (x/AT_e)**2/(1.0 + (x/AT_e)**2)
        return kn_e*f_x*(pRmax_e - pR) - kt_e*g_x*(pR - pRmin_e)

    lo = np.zeros_like(a_start)
    hi = np.maximum(a_start + dt*F(lo), 0.0)
    for _ in range(n_iters):
        mid = 0.5*(lo + hi)
        below = mid - a_start - dt*F(mid) < 0
        lo = np.where(below, mid, lo)
        hi = np.where(below, hi, mid)
    return 0.5*(lo + hi)


def _get_steady_state(params: dict, nutrition: bool) -> tuple:
    """Scalar steady-state solve for (a, pR). Falls back to (1e-5, 0.3)."""
    AN, AT = params["AN"], params["AT"]
    kt0 = params["kt0"]
    kn0 = params["kn_high"] if nutrition else params["kn_low"]
    pR_min, pR_max = params["pR_min"], params["pR_max"]

    def eqs(x):
        a = max(float(x[0]), 1e-12)
        pR = float(x[1])
        f = 1.0/(1.0 + (a/AN)**2)
        fp = -2*a/AN**2/(1.0 + (a/AN)**2)**2
        g = (a/AT)**2/(1.0 + (a/AT)**2)
        gp = 2*a/AT**2/(1.0 + (a/AT)**2)**2
        den = -fp*g + f*gp
        fR = (-fp*g*pR_max + f*gp*pR_min)/den if abs(den) > 1e-20 else 0.3
        return [fR - pR,
                kn0*f*(pR_max - pR) - kt0*g*(pR - pR_min)]

    try:
        sol, _, ier, _ = optimize.fsolve(eqs, [1e-5, 0.3], full_output=True)
        if ier == 1 and sol[0] > 0:
            return float(sol[0]), float(sol[1])
    except Exception:
        pass
    return 1e-5, 0.3


def simulate_population(
        params: dict,
        noise_sigmas: dict,
        nutrition: bool,
        n_cells: int,
        n_steps: int,
        burn_in_frac: float = 0.2,
) -> tuple:
    """
    Vectorised Euler-Maruyama SDE for n_cells independent cells.

    All noise sources are diffusion coefficients σ; per-step noise = σ·√dt·η,
    so the amplitude is dt-independent (correct Itô scaling).

    Returns time-averaged (pR, kappa) arrays of shape (n_cells,),
    averaging only over steps after the burn-in period.
    """
    AN = params["AN"]
    AT = params["AT"]
    kt0 = params["kt0"]
    kn0 = params["kn_high"] if nutrition else params["kn_low"]
    pR_min = params["pR_min"]
    pR_max = params["pR_max"]

    # Per-step standard deviations
    s_AN = noise_sigmas.get("AN", 0.0)*SQRT_DT
    s_AT = noise_sigmas.get("AT", 0.0)*SQRT_DT
    s_kt0 = noise_sigmas.get("kt0", 0.0)*SQRT_DT
    s_kn = noise_sigmas.get("kn_high" if nutrition else "kn_low", 0.0)*SQRT_DT
    s_pRmin = noise_sigmas.get("pR_min", 0.0)*SQRT_DT
    s_pRmax = noise_sigmas.get("pR_max", 0.0)*SQRT_DT
    s_a  = noise_sigmas.get("a",  0.0)*SQRT_DT  # nutrient a noise
    s_pR = noise_sigmas.get("pR", 0.0)*SQRT_DT  # intrinsic pR noise

    # Quenched fR offset: drawn once per cell, fixed for the whole trajectory.
    # σ is a plain std (no √dt) since this is not a diffusion process.
    fR_offset = noise_sigmas.get("fR", 0.0)*np.random.randn(n_cells)

    a0, pR0 = _get_steady_state(params, nutrition)
    a = np.full(n_cells, a0)
    pR = np.full(n_cells, pR0)

    burn_steps = int(n_steps * burn_in_frac)
    pR_sum    = np.zeros(n_cells)
    kappa_sum = np.zeros(n_cells)
    n_avg = 0

    for step in range(n_steps):
        r = lambda: np.random.randn(n_cells)  # noqa: E731

        AN_e = np.clip(AN + s_AN*r(), 1e-12, None)
        AT_e = np.clip(AT + s_AT*r(), 1e-12, None)
        kt_e = np.clip(kt0 + s_kt0*r(), 1e-12, None)
        kn_e = np.clip(kn0 + s_kn*r(), 1e-12, None)
        pRmin_e = np.clip(pR_min + s_pRmin*r(), 1e-6, None)
        pRmax_e = np.clip(pR_max + s_pRmax*r(), None, 1.0 - 1e-6)
        pRmax_e = np.maximum(pRmax_e, pRmin_e + 1e-4)

        # Vectorised Hill functions
        f_a = 1.0/(1.0 + (a/AN_e)**2)
        fp_a = -2*a/AN_e**2/(1.0 + (a/AN_e)**2)**2
        g_a = (a/AT_e)**2/(1.0 + (a/AT_e)**2)
        gp_a = 2*a/AT_e**2/(1.0 + (a/AT_e)**2)**2

        den = -fp_a*g_a + f_a*gp_a
        den_ok = np.abs(den) > 1e-20
        safe_den = np.where(den_ok, den, 1.0)  # dummy value where guarded, to avoid a 0-division warning
        fR = np.where(den_ok, (-fp_a*g_a*pRmax_e + f_a*gp_a*pRmin_e)/safe_den, 0.3)
        fR = fR + fR_offset

        kn = kn_e*f_a
        kt = kt_e*g_a
        Jt = kt*(pR - pRmin_e)

        a_noisy = np.clip(a + s_a*r(), 0.0, None)  # explicit noise kick, clipped before the implicit relaxation
        a = _a_step_implicit(a_noisy, pR, kn_e, AN_e, kt_e, AT_e, pRmax_e, pRmin_e, DT)
        pR = np.clip(pR + Jt*(fR - pR)*DT + s_pR*pR*r(), pR_min, pR_max)

        if step >= burn_steps:
            pR_sum    += pR
            kappa_sum += np.clip(kt*(pR - pRmin_e), 0.0, None)
            n_avg     += 1

    n_avg = max(n_avg, 1)
    g_fin      = (a/AT)**2/(1.0 + (a/AT)**2)
    kappa_last = np.clip(kt0*g_fin*(pR - pR_min), 0.0, None)
    return pR_sum / n_avg, kappa_sum / n_avg, pR.copy(), kappa_last


def _linear_trend(x: np.ndarray, y: np.ndarray):
    """
    Linear regression of y on x.
    Returns (x_plot, y_plot, slope) or (empty, empty, None) on failure.
    """
    mask = np.isfinite(x) & np.isfinite(y)
    x, y = x[mask], y[mask]
    if len(x) < 2 or np.std(x) < 1e-12:
        return np.array([]), np.array([]), None
    c = np.polyfit(x, y, 1)
    xr = np.linspace(x.min(), x.max(), 100)
    return xr, np.polyval(c, xr), float(c[0])


# ── Dash layout helpers ────────────────────────────────────────────────────────

def _val_slider(pid: str, default, smin, smax, is_log: bool) -> dcc.Slider:
    if is_log:
        return dcc.Slider(
            id=f"{pid}-slider",
            min=np.log10(smin), max=np.log10(smax),
            step=0.01, value=np.log10(default),
            marks=None, updatemode="mouseup",
            tooltip={"placement": "bottom", "always_visible": False},
        )
    return dcc.Slider(
        id=f"{pid}-slider",
        min=smin, max=smax,
        step=(smax - smin)/200,
        value=default,
        marks=None, updatemode="mouseup",
        tooltip={"placement": "bottom", "always_visible": False},
    )


def _noise_slider(pid: str, default_val: float = 0.0) -> dcc.Slider:
    nm = _NOISE_MAX[pid]
    return dcc.Slider(
        id=f"{pid}-noise",
        min=0, max=nm, step=nm/100, value=default_val,
        marks=None, updatemode="mouseup",
        tooltip={"placement": "bottom", "always_visible": False},
    )


def _param_block(pid, label, default, smin, smax, is_log) -> html.Div:
    log_tag = "  [log]" if is_log else ""
    return html.Div([
        html.Div(
            f"{label}{log_tag}",
            style={"font-size": "12px", "font-weight": "600", "margin-bottom": "1px"},
        ),
        html.Div([
            html.Div(_val_slider(pid, default, smin, smax, is_log), style={"flex": "2"}),
            html.Div(
                html.Span("σ", style={"font-size": "10px", "color": "#aaa"}),
                style={"padding": "0 4px", "display": "flex", "align-items": "center"},
            ),
            html.Div(_noise_slider(pid), style={"flex": "1"}),
        ], style={"display": "flex", "align-items": "center"}),
    ], style={"margin-bottom": "10px"})


# ── App layout ─────────────────────────────────────────────────────────────────

app = dash.Dash(__name__, title="Proteome Dynamics")

_controls = html.Div([
    html.H4("Controls", style={"margin": "0 0 10px 0", "font-size": "15px"}),

    # ── Visualisation options ────────────────────────────────────────────────
    dcc.RadioItems(
        id="view-mode",
        options=[{"label": "  Time average", "value": "avg"},
                 {"label": "  Last step",    "value": "last"}],
        value="avg",
        style={"font-size": "13px", "margin-bottom": "6px"},
    ),
    dcc.Checklist(
        id="normalize-check",
        options=[{"label": "  Normalize ribosome fraction  (pᴿ / ⟨pᴿ⟩)", "value": "norm"}],
        value=[],
        style={"font-size": "13px", "margin-bottom": "10px"},
    ),

    html.Hr(style={"margin": "8px 0"}),

    # ── Simulation settings ──────────────────────────────────────────────────
    html.Div("Cells per population", style={"font-size": "12px", "font-weight": "600"}),
    dcc.Slider(id="n-cells", min=50, max=500, step=10, value=200,
               marks={50: "50", 200: "200", 500: "500"}, updatemode="mouseup"),

    html.Div("Steps  (× dt = 0.002)", style={"font-size": "12px", "font-weight": "600",
                                             "margin-top": "6px"}),
    dcc.Slider(id="n-steps", min=200, max=10000, step=100, value=2000,
               marks={200: "200", 2000: "2 k", 5000: "5 k", 10000: "10 k"}, updatemode="mouseup"),

    html.Div("Burn-in fraction", style={"font-size": "12px", "font-weight": "600",
                                        "margin-top": "6px"}),
    dcc.Slider(id="burn-in", min=0.0, max=0.5, step=0.05, value=0.2,
               marks={0: "0", 0.2: "0.2", 0.5: "0.5"}, updatemode="mouseup"),

    html.Hr(style={"margin": "12px 0"}),

    # ── Parameter sliders ────────────────────────────────────────────────────
    html.Div([
        html.Span("Parameter", style={"font-size": "11px", "color": "#999", "flex": "2"}),
        html.Span("σ  noise →", style={"font-size": "11px", "color": "#999"}),
    ], style={"display": "flex", "margin-bottom": "4px"}),

    *[_param_block(pid, lbl, dflt, smin, smax, log)
      for pid, lbl, dflt, smin, smax, log in PARAM_CFG],

    html.Hr(style={"margin": "6px 0"}),
    html.Div("Nutrient  a  noise  σ", style={"font-size": "12px", "font-weight": "600"}),
    _noise_slider("a"),

    html.Div("f_R noise  σ  (per-cell, quenched)", style={"font-size": "12px", "font-weight": "600",
                                                          "margin-top": "8px"}),
    _noise_slider("fR"),

    html.Div("Intrinsic pᴿ noise  σ  (multiplicative)", style={"font-size": "12px", "font-weight": "600",
                                              "margin-top": "8px"}),
    _noise_slider("pR"),

    html.Hr(style={"margin": "12px 0"}),
    html.Pre(id="params-display",
             style={"font-size": "10px", "color": "#666", "margin": "0", "line-height": "1.5"}),

], style={
    "width": "330px", "min-width": "330px",
    "padding": "14px",
    "background": "#fafafa",
    "border-left": "1px solid #e0e0e0",
    "overflow-y": "auto",
    "height": "100vh",
    "box-sizing": "border-box",
})

app.layout = html.Div([
    dcc.Store(id="sim-data"),
    html.Div(
        dcc.Graph(id="main-plot", style={"height": "100vh"}),
        style={"flex": "1", "min-width": "0"},
    ),
    _controls,
], style={"display": "flex", "height": "100vh", "font-family": "Arial, sans-serif"})

# ── Callbacks ──────────────────────────────────────────────────────────────────

# Inputs that trigger the simulation (sliders only; checkbox excluded)
_sim_inputs = (
        [Input("n-cells", "value"), Input("n-steps", "value"), Input("burn-in", "value")]
        + [Input(f"{pid}-slider", "value") for pid, *_ in PARAM_CFG]
        + [Input(f"{pid}-noise", "value") for pid, *_ in PARAM_CFG]
        + [Input("a-noise",  "value")]
        + [Input("fR-noise", "value")]
        + [Input("pR-noise", "value")]
)


@app.callback(
    Output("sim-data", "data"),
    Output("params-display", "children"),
    _sim_inputs,
)
def run_simulation(*args):
    """Run SDE and cache raw results. Does NOT fire on checkbox change."""
    n_cells      = int(args[0] or 200)
    n_steps      = int(args[1] or 2000)
    burn_in_frac = float(args[2] or 0.2)
    n_p = len(PARAM_CFG)
    sliders = args[3: 3 + n_p]
    noises = args[3 + n_p: 3 + 2*n_p]
    sigma_a  = float(args[3 + 2*n_p]     or 0.0)
    sigma_fR = float(args[3 + 2*n_p + 1] or 0.0)
    sigma_pR = float(args[3 + 2*n_p + 2] or 0.0)

    params = {}
    noise_sigmas = {"a": sigma_a, "fR": sigma_fR, "pR": sigma_pR}
    for i, (pid, _, default, _, _, is_log) in enumerate(PARAM_CFG):
        raw = sliders[i]
        if raw is None:
            raw = np.log10(default) if is_log else default
        params[pid] = 10**float(raw) if is_log else float(raw)
        noise_sigmas[pid] = float(noises[i] or 0.0)

    pR_lo_avg, k_lo_avg, pR_lo_last, k_lo_last = simulate_population(params, noise_sigmas, False, n_cells, n_steps, burn_in_frac)
    pR_hi_avg, k_hi_avg, pR_hi_last, k_hi_last = simulate_population(params, noise_sigmas, True,  n_cells, n_steps, burn_in_frac)

    data = {
        "pR_lo_avg":  pR_lo_avg.tolist(),  "k_lo_avg":  k_lo_avg.tolist(),
        "pR_hi_avg":  pR_hi_avg.tolist(),  "k_hi_avg":  k_hi_avg.tolist(),
        "pR_lo_last": pR_lo_last.tolist(), "k_lo_last": k_lo_last.tolist(),
        "pR_hi_last": pR_hi_last.tolist(), "k_hi_last": k_hi_last.tolist(),
    }

    lines = []
    for pid, lbl, _, _, _, is_log in PARAM_CFG:
        v = params[pid]
        s = noise_sigmas.get(pid, 0.0)
        fmt = f"{v:.2e}" if (is_log or v < 0.01 or v > 999) else f"{v:.3f}"
        lines.append(f"{lbl:<16s}= {fmt}   σ={s:.3f}")
    lines.append(f"{'a noise σ':<16s}= {sigma_a:.2e}")
    lines.append(f"{'fR noise σ':<16s}= {sigma_fR:.3f}")
    lines.append(f"{'pR noise σ':<16s}= {sigma_pR:.3f}")

    return data, "\n".join(lines)


@app.callback(
    Output("main-plot", "figure"),
    Input("sim-data", "data"),
    Input("normalize-check", "value"),
    Input("view-mode", "value"),
)
def draw_figure(data, normalize, view_mode):
    """Redraw figure from cached sim data. Fires on toggle/checkbox change without rerunning sim."""
    if data is None:
        return go.Figure()

    suffix = "last" if view_mode == "last" else "avg"
    pR_lo = np.array(data[f"pR_lo_{suffix}"])
    k_lo  = np.array(data[f"k_lo_{suffix}"])
    pR_hi = np.array(data[f"pR_hi_{suffix}"])
    k_hi  = np.array(data[f"k_hi_{suffix}"])

    do_norm = "norm" in (normalize or [])

    if do_norm:
        pR_mean = np.mean(np.concatenate([pR_lo, pR_hi]))
        y_lo = pR_lo/pR_mean
        y_hi = pR_hi/pR_mean
        y_label = "pᴿ / ⟨pᴿ⟩  (normalised)"
    else:
        y_lo = pR_lo
        y_hi = pR_hi
        y_label = "Ribosome fraction  pᴿ"

    # Trendlines: x = κ, y = pᴿ (or normalised pᴿ)
    k_all = np.concatenate([k_lo, k_hi])
    y_all = np.concatenate([y_lo, y_hi])
    xL, yL, sL = _linear_trend(k_lo, y_lo)
    xH, yH, sH = _linear_trend(k_hi, y_hi)
    xA, yA, sA = _linear_trend(k_all, y_all)

    def slope_label(s):
        return f"  (slope={s:.2f})" if s is not None else ""

    fig = go.Figure()

    # Scatter points
    fig.add_trace(go.Scatter(
        x=k_lo, y=y_lo, mode="markers", name="Low nutrition",
        marker=dict(color="red", size=5, opacity=0.55),
    ))
    fig.add_trace(go.Scatter(
        x=k_hi, y=y_hi, mode="markers", name="High nutrition",
        marker=dict(color="blue", size=5, opacity=0.55),
    ))

    # Trendlines with slope in legend
    if len(xL):
        fig.add_trace(go.Scatter(
            x=xL, y=yL, mode="lines",
            name=f"Trend (low){slope_label(sL)}",
            line=dict(color="darkred", width=2.5),
        ))
    if len(xH):
        fig.add_trace(go.Scatter(
            x=xH, y=yH, mode="lines",
            name=f"Trend (high){slope_label(sH)}",
            line=dict(color="darkblue", width=2.5),
        ))
    if len(xA):
        fig.add_trace(go.Scatter(
            x=xA, y=yA, mode="lines",
            name=f"Trend (all){slope_label(sA)}",
            line=dict(color="black", width=2.5, dash="dash"),
        ))

    fig.update_layout(
        title=dict(text="Ribosome fraction pᴿ vs growth rate κ", font=dict(size=16)),
        xaxis_title="Growth rate  κ",
        yaxis_title=y_label,
        legend=dict(x=0.01, y=0.99, bgcolor="rgba(255,255,255,0.8)"),
        margin=dict(l=65, r=20, t=60, b=60),
        template="plotly_white",
    )
    return fig


# ── Entry point ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    app.run(debug=True, host="127.0.0.1")
