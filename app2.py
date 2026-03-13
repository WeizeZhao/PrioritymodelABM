import ast
from dataclasses import dataclass
from typing import Tuple

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
from matplotlib.gridspec import GridSpec
from scipy.optimize import minimize_scalar
from scipy.stats import beta as beta_dist
from scipy.stats import norm, uniform

st.set_page_config(page_title="Feedback Loop ABM — Streamlit", layout="wide")


# ---------------------------
# Data model
# ---------------------------

@dataclass
class ModelBState:
    N: int
    K: int
    gamma: float
    R: int
    w1: float
    UL: float
    LL: float
    sumage1: float
    sumage2: float
    rho: float
    seed: int

    w2: float
    w3: float

    int1: np.ndarray
    int2: np.ndarray
    choice1: np.ndarray
    choice2: np.ndarray

    agealpha1: np.ndarray
    agebeta1: np.ndarray
    agealpha2: np.ndarray
    agebeta2: np.ndarray

    m1m: np.ndarray
    ystarm: np.ndarray
    autlossm: np.ndarray
    sortinglevel: np.ndarray
    frequency2: np.ndarray

    round_done: int
    range1: np.ndarray
    range2: np.ndarray
    P: float


# ---------------------------
# Core math utilities
# ---------------------------


def utilitya(x, alpha1, beta1, gamma):
    i1 = beta_dist.cdf(x, alpha1, beta1)
    return np.exp(np.abs(gamma * (i1 - 0.5)))



def fit_agents(int_vals: np.ndarray, sumage: float) -> Tuple[np.ndarray, np.ndarray]:
    """
    For each intrinsic value v, find alpha in (1.001, sumage-1.001)
    minimizing |betainv(0.5, alpha, sumage-alpha) - v|.
    """
    n = int_vals.size
    alpha_vec = np.zeros(n, dtype=float)
    beta_vec = np.zeros(n, dtype=float)

    hi = max(1.002, sumage - 1.001)
    for t, v in enumerate(int_vals):
        def obj(a):
            med = beta_dist.ppf(0.5, a, sumage - a)
            return abs(med - v)

        res = minimize_scalar(
            obj,
            bounds=(1.001, hi),
            method="bounded",
            options={"xatol": 1e-6, "maxiter": 200},
        )
        aopt = float(res.x)
        alpha_vec[t] = aopt
        beta_vec[t] = sumage - aopt

    return alpha_vec, beta_vec



def fit_beta_bounded(data: np.ndarray, UL: float, LL: float) -> Tuple[float, float]:
    data = np.asarray(data)
    if data.size < 2 or np.std(data, ddof=0) < 1e-12:
        alpha_hat = 2.0
        beta_hat = 2.0
    else:
        mu = float(np.mean(data))
        sd = float(np.std(data, ddof=0))
        mu = min(max(mu, 1e-6), 1 - 1e-6)
        alpha_hat = ((1 - mu) * mu**2) / (sd**2) - mu
        beta_hat = ((1 - mu) / mu) * alpha_hat
        if (not np.isfinite(alpha_hat)) or (not np.isfinite(beta_hat)) or alpha_hat <= 0 or beta_hat <= 0:
            alpha_hat = 2.0
            beta_hat = 2.0

    s = alpha_hat + beta_hat
    if s > UL:
        alpha_hat = max(1.001, UL * (alpha_hat / s))
        beta_hat = max(1.001, UL * (beta_hat / s))
    elif s < LL:
        alpha_hat = max(1.001, LL * (alpha_hat / s))
        beta_hat = max(1.001, LL * (beta_hat / s))

    return float(alpha_hat), float(beta_hat)



def make_pools(i: int, leftgroup1: np.ndarray, rightgroup1: np.ndarray, K: int, N: int, rng: np.random.Generator):
    """
    Python version of MATLAB make_pools().
    Returns four shuffled pools.
    """
    si = np.arange(N)
    so = np.arange(N)

    if np.isin(i, leftgroup1):
        inp1 = rng.choice(leftgroup1, size=K, replace=False)
        outp1 = rng.choice(rightgroup1, size=K, replace=False)
        si = si[~np.isin(si, inp1)]
        so = so[~np.isin(so, outp1)]
    else:
        inp1 = rng.choice(rightgroup1, size=K, replace=False)
        outp1 = rng.choice(leftgroup1, size=K, replace=False)
        si = si[~np.isin(si, inp1)]
        so = so[~np.isin(so, outp1)]

    inrand = rng.choice(si, size=K, replace=False)
    outrand = rng.choice(so, size=K, replace=False)

    rng.shuffle(inp1)
    rng.shuffle(outp1)
    rng.shuffle(inrand)
    rng.shuffle(outrand)

    return inp1, outp1, inrand, outrand



def eval_m1(m1, INP1, OUTP1, INRAND, OUTRAND, K,
            choice2, aalpha, abeta, gamma, UL, LL, w1, w2, w3):
    s1 = int(np.ceil(m1 * K))
    s2 = int(K - s1)

    in_idx = np.concatenate([INP1[:s1], INRAND[:s2]])
    out_idx = np.concatenate([OUTP1[:s1], OUTRAND[:s2]])

    cin = choice2[in_idx]
    cout = choice2[out_idx]

    ain, bin_ = fit_beta_bounded(cin, UL, LL)
    aout, bout = fit_beta_bounded(cout, UL, LL)

    x = np.linspace(0.0, 1.0, 1001)
    y0 = np.exp(np.abs(gamma * (beta_dist.cdf(x, aalpha, abeta) - 0.5)))
    y1 = np.exp(np.abs(gamma * (beta_dist.cdf(x, ain, bin_) - 0.5)))
    y2 = np.exp(np.abs(gamma * (beta_dist.cdf(x, aout, bout) - 0.5)))

    y = w1 * y0 + w2 * y1 - w3 * y2
    idx = int(np.argmin(y))
    return float(x[idx]), float(y[idx])


# ---------------------------
# Plotting
# ---------------------------


def plot_fig1_composite(choice1, choice2, range1, current_round):
    """
    Composite Figure 1 matching the MATLAB layout:
      - top stacked bar
      - right horizontal stacked bar
      - center scatter
    Initial gray points and trajectory arrows are intentionally omitted.
    """
    left_idx = choice1 < 0.5
    right_idx = ~left_idx

    choice1l = choice1[left_idx]
    choice1r = choice1[right_idx]
    choice2l = choice2[left_idx]
    choice2r = choice2[right_idx]

    bins = np.arange(0.0, 1.0001, 0.05)

    yy1l, _ = np.histogram(choice1l, bins=bins)
    yy1r, _ = np.histogram(choice1r, bins=bins)
    yy1all = max(1, np.sum(yy1l) + np.sum(yy1r))
    yy1l = yy1l / yy1all
    yy1r = yy1r / yy1all

    yy2l, _ = np.histogram(choice2l, bins=bins)
    yy2r, _ = np.histogram(choice2r, bins=bins)
    yy2all = max(1, np.sum(yy2l) + np.sum(yy2r))
    yy2l = yy2l / yy2all
    yy2r = yy2r / yy2all

    fig = plt.figure(figsize=(5.8, 5.4), layout="constrained")
    gs = GridSpec(2, 2, figure=fig, height_ratios=[1.0, 4.0], width_ratios=[4.0, 1.0])

    ax_top = fig.add_subplot(gs[0, 0])
    ax_scatter = fig.add_subplot(gs[1, 0])
    ax_right = fig.add_subplot(gs[1, 1])

    centers = bins[:-1]

    ax_top.bar(centers, yy1l, width=0.045, align="edge")
    ax_top.bar(centers, yy1r, width=0.045, align="edge", bottom=yy1l)
    ax_top.set_ylim(0, 0.5)
    ax_top.set_xlim(0, 1)
    ax_top.set_xticks([])
    ax_top.set_yticks([])
    for spine in ax_top.spines.values():
        spine.set_visible(False)

    ax_right.barh(centers, yy2l, height=0.045, align="edge")
    ax_right.barh(centers, yy2r, height=0.045, align="edge", left=yy2l)
    ax_right.set_xlim(0, 0.5)
    ax_right.set_ylim(0, 1)
    ax_right.set_xticks([])
    ax_right.set_yticks([])
    for spine in ax_right.spines.values():
        spine.set_visible(False)

    ax_scatter.scatter(choice1[left_idx], choice2[left_idx], s=14)
    ax_scatter.scatter(choice1[right_idx], choice2[right_idx], s=14)
    ax_scatter.set_xlim(0, 1)
    ax_scatter.set_ylim(0, 1)
    ax_scatter.set_xlabel("choice1")
    ax_scatter.set_ylabel("choice2")
    ax_scatter.set_title(f"Figure 1 — Round = {current_round}")
    ax_scatter.grid(True, alpha=0.3)

    plt.subplots_adjust(hspace=0.05, wspace=0.05)
    return fig


def plot_single_series(rr, values, title, ylabel, ylim=None):
    fig, ax = plt.subplots(figsize=(5.2, 4.0))
    if rr.size == 0:
        ax.text(0.5, 0.5, "No data yet.", ha="center", va="center")
        ax.set_axis_off()
        return fig

    ax.plot(rr, values, '-', linewidth=2)
    ax.set_xlim(rr.min(), rr.max())

    if ylim is not None:
        ax.set_ylim(*ylim)
    else:
        vmin = np.nanmin(values)
        vmax = np.nanmax(values)
        if np.isfinite(vmin) and np.isfinite(vmax):
            if abs(vmax - vmin) < 1e-12:
                pad = max(0.05, abs(vmax) * 0.05)
            else:
                pad = 0.05 * (vmax - vmin)
            ax.set_ylim(vmin - pad, vmax + pad)

    ax.set_xlabel('Iteration')
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    return fig


def compute_fig4_series(ms: ModelBState):
    if ms.round_done == 0:
        return np.array([], dtype=int), np.array([]), np.array([]), np.array([])

    act_rate = np.sum(ms.autlossm[:, :ms.round_done] != 0, axis=0) / ms.N
    autloss_temp = ms.autlossm[:, :ms.round_done].copy()
    autloss_temp[autloss_temp == 0] = np.nan
    mean_disu = np.nanmean(autloss_temp, axis=0)
    mean_m1 = np.mean(ms.m1m[:, :ms.round_done], axis=0)
    sorting = ms.sortinglevel[:ms.round_done]

    idx_keep = np.where(act_rate >= ms.P)[0]
    if idx_keep.size == 0:
        return np.array([], dtype=int), np.array([]), np.array([]), np.array([])

    rr = idx_keep + 1
    return rr, mean_m1[idx_keep], sorting[idx_keep], mean_disu[idx_keep]



# ---------------------------
# Initialization
# ---------------------------


def initialize_model(N, K, gamma, R, w1, UL, LL, sumage1, sumage2, rho, seed, P) -> ModelBState:
    rng = np.random.default_rng(seed)

    alpha1 = 1.001
    beta1 = 10 - alpha1
    limit1 = beta_dist.ppf(0.5, alpha1, beta1)
    limit2 = 1.0 - limit1

    z1 = rng.multivariate_normal(mean=[0, 0], cov=[[1, 0], [0, 1]], size=N)
    u1 = norm.cdf(z1)
    x1 = np.column_stack([
        uniform.ppf(u1[:, 0], loc=limit1, scale=(limit2 - limit1)),
        uniform.ppf(u1[:, 1], loc=limit1, scale=(limit2 - limit1)),
    ])

    int1 = x1[:, 0].copy()
    int2 = x1[:, 1].copy()

    w2 = (1 - w1) * (1 - rho)
    w3 = (1 - w1) * rho

    agealpha1, agebeta1 = fit_agents(int1, sumage1)
    agealpha2, agebeta2 = fit_agents(int2, sumage2)

    choice1 = int1.copy()
    choice2 = int2.copy()

    m1m = np.full((N, R), 0.5, dtype=float)
    ystarm = np.zeros((N, R), dtype=float)
    autlossm = np.zeros((N, R), dtype=float)
    sortinglevel = np.zeros(R, dtype=float)

    range2 = np.linspace(0, 1, 101)
    frequency2 = np.zeros((R, range2.size), dtype=float)
    range1 = np.linspace(0, 1, 21)

    return ModelBState(
        N=N,
        K=K,
        gamma=gamma,
        R=R,
        w1=w1,
        UL=UL,
        LL=LL,
        sumage1=sumage1,
        sumage2=sumage2,
        rho=rho,
        seed=seed,
        w2=w2,
        w3=w3,
        int1=int1,
        int2=int2,
        choice1=choice1,
        choice2=choice2,
        agealpha1=agealpha1,
        agebeta1=agebeta1,
        agealpha2=agealpha2,
        agebeta2=agebeta2,
        m1m=m1m,
        ystarm=ystarm,
        autlossm=autlossm,
        sortinglevel=sortinglevel,
        frequency2=frequency2,
        round_done=0,
        range1=range1,
        range2=range2,
        P=P,
    )


# ---------------------------
# Simulation stepper
# ---------------------------


def run_sim(ms: ModelBState, steps_to_run: int, redraw_every: int, placeholders):
    rng = np.random.default_rng(ms.seed + ms.round_done)

    top_ph, scatter_ph, right_ph, fig4_ph, prog_ph = placeholders

    for step_local in range(steps_to_run):
        if ms.round_done >= ms.R:
            break

        ms.round_done += 1
        round_idx = ms.round_done - 1  # zero-based index

        i = int(rng.integers(ms.N))

        leftgroup1 = np.where(ms.int1 < 0.5)[0]
        rightgroup1 = np.where(ms.int1 >= 0.5)[0]

        inp1, outp1, inrand, outrand = make_pools(i, leftgroup1, rightgroup1, ms.K, ms.N, rng)

        if round_idx > 0:
            m1o = ms.m1m[i, round_idx - 1]
        else:
            m1o = 0.5

        m1v = np.arange(0.0, 1.01, 0.1)
        m1v = m1v[np.abs(m1v - m1o) > 1e-12]
        m1p = float(rng.choice(m1v))

        x2starp, y2starp = eval_m1(
            m1p, inp1, outp1, inrand, outrand, ms.K,
            ms.choice2, ms.agealpha2[i], ms.agebeta2[i], ms.gamma, ms.UL, ms.LL, ms.w1, ms.w2, ms.w3
        )

        x2staro, y2staro = eval_m1(
            m1o, inp1, outp1, inrand, outrand, ms.K,
            ms.choice2, ms.agealpha2[i], ms.agebeta2[i], ms.gamma, ms.UL, ms.LL, ms.w1, ms.w2, ms.w3
        )

        if y2starp < y2staro:
            m1_sel, x2_sel, y2_sel = m1p, x2starp, y2starp
        else:
            m1_sel, x2_sel, y2_sel = m1o, x2staro, y2staro

        ms.m1m[i, round_idx:] = m1_sel
        ms.ystarm[i, round_idx:] = y2_sel
        ms.choice2[i] = x2_sel
        ms.autlossm[i, round_idx:] = utilitya(ms.choice2[i], ms.agealpha2[i], ms.agebeta2[i], ms.gamma)

        yy2, _ = np.histogram(ms.choice2, bins=np.append(ms.range2, 1.01))
        yy2 = yy2 / len(ms.choice2)
        ms.frequency2[round_idx, :] = yy2[: ms.range2.size]

        # Update choice1 with optimal m1
        m1 = m1_sel
        samplesized1 = int(np.ceil(m1 * ms.K))
        samplesized2 = int(ms.K - samplesized1)

        ingroup_location = np.concatenate([inp1[:samplesized1], inrand[:samplesized2]])
        outgroup_location = np.concatenate([outp1[:samplesized1], outrand[:samplesized2]])

        ingroup_choice1 = ms.choice1[ingroup_location]
        outgroup_choice1 = ms.choice1[outgroup_location]

        x = np.linspace(0.0, 1.0, 1001)
        y11 = utilitya(x, ms.agealpha1[i], ms.agebeta1[i], ms.gamma)

        expalphain1, expbetain1 = fit_beta_bounded(ingroup_choice1, ms.UL, ms.LL)
        y21 = utilitya(x, expalphain1, expbetain1, ms.gamma)

        expalphaout1, expbetaout1 = fit_beta_bounded(outgroup_choice1, ms.UL, ms.LL)
        y31 = utilitya(x, expalphaout1, expbetaout1, ms.gamma)

        y1 = ms.w1 * y11 + ms.w2 * y21 - ms.w3 * y31
        x1star = int(np.argmin(y1))
        ms.choice1[i] = x[x1star]
        ms.sortinglevel[round_idx] = abs(np.corrcoef(ms.choice1, ms.choice2)[0, 1])

        # Periodic redraw
        if (ms.round_done % max(1, redraw_every) == 0) or (ms.round_done == ms.R) or (step_local == steps_to_run - 1):
            rr, series_m1, series_sort, series_disu = compute_fig4_series(ms)
            top_ph.pyplot(plot_fig1_composite(ms.choice1, ms.choice2, ms.range1, ms.round_done), clear_figure=True)
            scatter_ph.pyplot(plot_single_series(rr, series_m1, 'Mean Partisanship Priority', 'Mean m1', ylim=(0, 1)), clear_figure=True)
            right_ph.pyplot(plot_single_series(rr, series_sort, 'Sorting Level', 'Sorting level', ylim=(0, 1)), clear_figure=True)
            fig4_ph.pyplot(plot_single_series(rr, series_disu, 'Mean Authenticity Loss', 'Mean authenticity loss'), clear_figure=True)
            prog_ph.progress(ms.round_done / ms.R)

    return ms


# ---------------------------
# UI layout
# ---------------------------

st.title("Feedback Loop ABM - Streamlit")

with st.sidebar:
    st.header("Parameters")

    N = st.number_input("Number of agents (N)", min_value=100, max_value=5000, value=1000, step=50)
    K = st.number_input("Sample set size (K)", min_value=2, max_value=100, value=10, step=1)
    gamma = st.number_input("Sensitivity (gamma)", min_value=1.0, value=10.0, step=1.0)
    R = st.number_input("Number of iterations (R)", min_value=100, value=20000, step=100)
    w1 = st.number_input("Authenticity concern (w1)", min_value=0.0, max_value=1.0, value=0.2, step=0.05)
    UL = st.number_input("Upper limit (UL)", min_value=1.1, value=20.0, step=0.5)
    LL = st.number_input("Lower limit (LL)", min_value=1.0, value=3.0, step=0.5)
    sumage1 = st.number_input("D1 authenticity sharpness", min_value=2.1, value=10.0, step=0.5)
    sumage2 = st.number_input("D2 authenticity sharpness", min_value=2.1, value=10.0, step=0.5)
    rho = st.number_input("Out-group strength (rho)", min_value=0.0, max_value=1.0, value=0.5, step=0.05)
    P = st.number_input("Activation gate (P)", min_value=0.0, max_value=1.0, value=0.20, step=0.05)
    seed = st.number_input("Random seed", min_value=0, max_value=99999, value=1, step=1)

    redraw_every = st.slider("Redraw every N steps", min_value=1, max_value=2000, value=max(1, int(R) // 200))
    steps_per_click = st.slider("Steps per click", min_value=100, max_value=int(R), value=min(int(R), 10000), step=100)

col_btn1, col_btn2 = st.columns([1, 1])

# Render Generate first so Run becomes available immediately
if col_btn1.button("Generate System", key="btn_generate_b"):
    ms = initialize_model(
        int(N), int(K), float(gamma), int(R), float(w1), float(UL), float(LL),
        float(sumage1), float(sumage2), float(rho), int(seed), float(P)
    )
    st.session_state["model_b_state"] = ms
    st.session_state["model_b_ready"] = True

ready = bool(st.session_state.get("model_b_ready", False))
run_clicked = col_btn2.button("Run Simulation", key="btn_run_b", disabled=not ready)

# 2x2 display area
row1_col1, row1_col2 = st.columns(2)
row2_col1, row2_col2 = st.columns(2)

with row1_col1:
    fig1_placeholder = st.empty()
with row1_col2:
    m1_placeholder = st.empty()
with row2_col1:
    sorting_placeholder = st.empty()
with row2_col2:
    disu_placeholder = st.empty()

progress_placeholder = st.empty()

# Draw initial state right after generation
if ready and ("model_b_state" in st.session_state):
    ms = st.session_state["model_b_state"]
    if ms.round_done == 0:
        rr, series_m1, series_sort, series_disu = compute_fig4_series(ms)
        fig1_placeholder.pyplot(plot_fig1_composite(ms.choice1, ms.choice2, ms.range1, ms.round_done), clear_figure=True)
        m1_placeholder.pyplot(plot_single_series(rr, series_m1, 'Mean Partisanship Priority', 'Mean m1', ylim=(0, 1)), clear_figure=True)
        sorting_placeholder.pyplot(plot_single_series(rr, series_sort, 'Sorting Level', 'Sorting level', ylim=(0, 1)), clear_figure=True)
        disu_placeholder.pyplot(plot_single_series(rr, series_disu, 'Mean Authenticity Loss', 'Mean authenticity loss'), clear_figure=True)

if run_clicked and ready:
    ms = st.session_state["model_b_state"]
    ms = run_sim(
        ms,
        steps_to_run=int(steps_per_click),
        redraw_every=int(redraw_every),
        placeholders=(fig1_placeholder, m1_placeholder, sorting_placeholder, disu_placeholder, progress_placeholder),
    )
    st.session_state["model_b_state"] = ms

st.markdown(
    """
    ---
    **Instructions**  
    1. Set the parameters in the sidebar and click **Generate System** to create the initial state.  
    2. Click **Run Simulation** to iterate and update all four panels.  
    3. Click **Run Simulation** again to continue from the current state.  
    """
)
