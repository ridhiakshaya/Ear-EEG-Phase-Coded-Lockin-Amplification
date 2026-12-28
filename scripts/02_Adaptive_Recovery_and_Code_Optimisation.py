"""# Adaptive estimation, EEG recovery and code optimisation (EXP07-09)

Simulation-only analysis using synthetic EEG and a simplified Randles-type circuit. No patient data or hardware/clinical validation. Original research code provided by Akshaya Ridhi; packaging changes are described in CHANGELOG.md."""


# %% EXP07: Adaptive dual-timescale phase-coded lock-in

# ==========================================================
# EXP07: ADAPTIVE DUAL-TIMESCALE PHASE-CODED LOCK-IN
# Ear-EEG Electrode-Tissue Impedance Estimation
# ==========================================================

import numpy as np
import matplotlib.pyplot as plt

rng7 = np.random.default_rng(2026)

# ----------------------------------------------------------
# 1. SIMULATION PARAMETERS
# ----------------------------------------------------------

Rs = 10e3
Rct_initial = 200e3
Rct_changed = 100e3
Cdl = 20e-9

f0 = 37
w0 = 2*np.pi*f0
Ip = 1e-9

fs7 = 3700
samples_per_cycle = 100

cycles_per_chip = 5
chip_samples = cycles_per_chip*samples_per_cycle

guard_samples = samples_per_cycle

# One complete balanced positive-negative pair
code_pattern = np.array([1, -1])

pair_samples = len(code_pattern)*chip_samples

T_fast = pair_samples/fs7

# Slow estimator uses four balanced pairs
slow_pairs = 4
T_slow = slow_pairs*T_fast

T_sim = 15

N7 = int(T_sim*fs7)
t7 = np.arange(N7)/fs7

carrier7 = np.exp(1j*w0*t7)

code7 = code_pattern[
    (np.arange(N7)//chip_samples) % len(code_pattern)
]

valid7 = (
    np.arange(N7) % chip_samples
    >= guard_samples
)

# ----------------------------------------------------------
# 2. DYNAMIC ELECTRODE IMPEDANCE MODEL
# ----------------------------------------------------------

# Simulated electrode-contact changes:
# 0-5 s   : Rct = 200 kOhm
# 5-10 s  : Rct = 100 kOhm
# 10-15 s : Rct = 200 kOhm

change_times = [5.0, 10.0]

Rct7 = np.full(N7, Rct_initial)

Rct7[
    (t7 >= change_times[0])
    & (t7 < change_times[1])
] = Rct_changed

Z_true7 = (
    Rs
    + Rct7/(1 + 1j*w0*Rct7*Cdl)
)

Z_initial = (
    Rs
    + Rct_initial/(1 + 1j*w0*Rct_initial*Cdl)
)

Z_changed = (
    Rs
    + Rct_changed/(1 + 1j*w0*Rct_changed*Cdl)
)

i_coded7 = (
    Ip*code7*np.real(carrier7)
)

# ----------------------------------------------------------
# 3. EXACT PHYSICAL RC ELECTRODE RESPONSE
# ----------------------------------------------------------

v_cap7 = np.zeros(N7)

Zp_initial = (
    Rct_initial
    / (1 + 1j*w0*Rct_initial*Cdl)
)

v_cap7[0] = Ip*np.real(Zp_initial)

# Identify all boundaries where either:
# (a) excitation code changes
# (b) electrode resistance changes

boundaries = np.flatnonzero(
    (np.diff(code7) != 0)
    | (np.diff(Rct7) != 0)
) + 1

boundaries = np.concatenate(
    ([0], boundaries, [N7])
)

# Exact RC solution for each constant-parameter interval

for start, end in zip(
    boundaries[:-1],
    boundaries[1:]
):

    idx = np.arange(start, end)

    c = code7[start]
    Rct_local = Rct7[start]

    tau_local = Rct_local*Cdl

    Zp_local = (
        Rct_local
        / (1 + 1j*w0*tau_local)
    )

    elapsed = (idx-start)/fs7

    particular = (
        Ip*c*np.real(
            Zp_local*carrier7[idx]
        )
    )

    initial_error = (
        v_cap7[start] - particular[0]
    )

    v_cap7[idx] = (
        particular
        + initial_error*np.exp(
            -elapsed/tau_local
        )
    )

    # Preserve capacitor voltage continuity
    # at code and resistance transitions

    if end < N7:

        next_particular = (
            Ip*c*np.real(
                Zp_local*carrier7[end]
            )
        )

        v_cap7[end] = (
            next_particular
            + initial_error*np.exp(
                -(end-start)/(fs7*tau_local)
            )
        )

v_coded7 = Rs*i_coded7 + v_cap7

# ----------------------------------------------------------
# 4. IDENTICAL INTERFERENCE MODEL FROM EXP06
# ----------------------------------------------------------

eeg7 = (
    15e-6*np.sin(2*np.pi*2*t7)
    + 10e-6*np.sin(2*np.pi*6*t7 + 0.4)
    + 20e-6*np.sin(2*np.pi*10*t7 + 0.8)
    + 8e-6*np.sin(2*np.pi*22*t7 + 1.2)
    + 5e-6*np.sin(2*np.pi*40*t7 + 0.6)
)

mains7 = (
    50e-6*np.sin(
        2*np.pi*50*t7 + 0.3
    )
)

noise7 = rng7.normal(
    0, 5e-6, N7
)

cofreq7 = (
    20e-6*np.cos(w0*t7 + 0.4)
)

background7 = (
    eeg7
    + mains7
    + noise7
    + cofreq7
)

x7 = v_coded7 + background7

# ----------------------------------------------------------
# 5. BALANCED COHERENT I/Q ESTIMATION
# ----------------------------------------------------------

n_pairs = N7//pair_samples

N_used = n_pairs*pair_samples

reference7 = (
    code7*np.conj(carrier7)
)

def pair_estimate(x_in):

    product = (
        x_in[:N_used]
        * reference7[:N_used]
        * valid7[:N_used]
    ).reshape(n_pairs, pair_samples)

    counts = valid7[:N_used].reshape(
        n_pairs, pair_samples
    ).sum(axis=1)

    return (
        2*np.sum(product, axis=1)
        / (Ip*counts)
    )

# Fast estimate: one balanced pair

Z_fast7 = pair_estimate(x7)

Z_fast_clean7 = pair_estimate(
    v_coded7
)

# Slow estimate: rolling average of
# four complete balanced pairs

def slow_estimate(z_fast):

    z_slow = np.full(
        len(z_fast),
        np.nan + 1j*np.nan,
        dtype=complex
    )

    for k in range(
        slow_pairs-1,
        len(z_fast)
    ):

        z_slow[k] = np.mean(
            z_fast[
                k-slow_pairs+1:k+1
            ]
        )

    return z_slow

Z_slow7 = slow_estimate(Z_fast7)

Z_slow_clean7 = slow_estimate(
    Z_fast_clean7
)

# Causal timestamps:
# estimate becomes available at window end

end_indices = (
    np.arange(1, n_pairs+1)
    * pair_samples
)

t_est7 = end_indices/fs7

Z_ref7 = (
    Rs
    + np.where(
        (t_est7 >= change_times[0])
        & (t_est7 < change_times[1]),
        Rct_changed,
        Rct_initial
    )
    / (
        1 + 1j*w0*Cdl*np.where(
            (t_est7 >= change_times[0])
            & (t_est7 < change_times[1]),
            Rct_changed,
            Rct_initial
        )
    )
)

# ----------------------------------------------------------
# 6. ADAPTIVE DUAL-TIMESCALE ESTIMATOR
# ----------------------------------------------------------

# Initial design thresholds.
# These are not optimised thresholds.

threshold_high = 0.05
threshold_low = 0.02

# Minimum hold duration in balanced pairs

hold_pairs = slow_pairs

def adaptive_estimate(
    z_fast,
    z_slow
):

    z_adaptive = np.full(
        len(z_fast),
        np.nan + 1j*np.nan,
        dtype=complex
    )

    change_indicator = np.full(
        len(z_fast),
        np.nan
    )

    # mode = 0 : slow estimator
    # mode = 1 : fast estimator
    # mode = -1: startup

    mode = np.full(
        len(z_fast),
        -1,
        dtype=int
    )

    fast_mode = False
    hold_counter = 0

    for k in range(len(z_fast)):

        # Wait until slow window is available

        if not np.isfinite(z_slow[k]):

            continue

        D = (
            abs(z_fast[k] - z_slow[k])
            / max(abs(z_slow[k]), 1e-12)
        )

        change_indicator[k] = D

        # Detect significant impedance variation

        if not fast_mode:

            if D > threshold_high:

                fast_mode = True
                hold_counter = hold_pairs

        else:

            if hold_counter > 0:

                hold_counter -= 1

            elif D < threshold_low:

                fast_mode = False

        # Select estimator

        if fast_mode:

            z_adaptive[k] = z_fast[k]
            mode[k] = 1

        else:

            z_adaptive[k] = z_slow[k]
            mode[k] = 0

    return (
        z_adaptive,
        change_indicator,
        mode
    )

(
    Z_adaptive7,
    D7,
    mode7
) = adaptive_estimate(
    Z_fast7,
    Z_slow7
)

(
    Z_adaptive_clean7,
    D_clean7,
    mode_clean7
) = adaptive_estimate(
    Z_fast_clean7,
    Z_slow_clean7
)

# ----------------------------------------------------------
# 7. PERFORMANCE EVALUATION
# ----------------------------------------------------------

# Common evaluation interval:
# exclude startup for all three estimators.

common_mask = (
    np.isfinite(Z_slow7)
    & np.isfinite(Z_adaptive7)
)

# Stationary intervals:
# exclude one slow-window duration following
# each physical impedance transition.
#
# These masks are ONLY for evaluation.
# The adaptive algorithm does not use them.

stationary_mask = common_mask.copy()

for tc in change_times:

    stationary_mask &= ~(
        (t_est7 >= tc)
        & (t_est7 < tc + T_slow)
    )

dynamic_mask = (
    common_mask & ~stationary_mask
)

def complex_nrmse(
    estimate,
    reference,
    mask
):

    mask = (
        mask
        & np.isfinite(estimate)
    )

    if not np.any(mask):
        return np.nan

    numerator = np.sum(
        abs(
            estimate[mask]
            - reference[mask]
        )**2
    )

    denominator = np.sum(
        abs(reference[mask])**2
    )

    return (
        100*np.sqrt(
            numerator/denominator
        )
    )

def magnitude_rmse(
    estimate,
    reference,
    mask
):

    mask = (
        mask
        & np.isfinite(estimate)
    )

    return np.sqrt(
        np.mean(
            (
                abs(estimate[mask])
                - abs(reference[mask])
            )**2
        )
    )/1e3

def phase_rmse(
    estimate,
    reference,
    mask
):

    mask = (
        mask
        & np.isfinite(estimate)
    )

    return np.sqrt(
        np.mean(
            np.angle(
                estimate[mask]
                / reference[mask],
                deg=True
            )**2
        )
    )

# ----------------------------------------------------------
# 8. DYNAMIC TRACKING LATENCY
# ----------------------------------------------------------

# Settling criterion:
# Complex error within 5% of the impedance
# step magnitude for two consecutive updates.
#
# Latency measured from the physical transition
# to the SECOND qualifying estimate.

def tracking_latency(
    estimate,
    transition_time,
    old_Z,
    new_Z,
    consecutive=2
):

    tolerance = (
        0.05*abs(new_Z-old_Z)
    )

    # Do not search beyond the next transition

    later_changes = [
        tc for tc in change_times
        if tc > transition_time
    ]

    stop_time = (
        min(later_changes)
        if later_changes
        else T_sim
    )

    valid_indices = np.flatnonzero(
        (t_est7 >= transition_time)
        & (t_est7 < stop_time)
        & np.isfinite(estimate)
    )

    count = 0

    for k in valid_indices:

        error = abs(
            estimate[k] - new_Z
        )

        if error <= tolerance:

            count += 1

        else:

            count = 0

        if count >= consecutive:

            return (
                t_est7[k]
                - transition_time
            )

    return np.nan

# ----------------------------------------------------------
# 9. CONSOLIDATED METRICS
# ----------------------------------------------------------

estimators = {
    "FAST": Z_fast7,
    "SLOW": Z_slow7,
    "ADAPTIVE": Z_adaptive7
}

clean_estimators = {
    "FAST": Z_fast_clean7,
    "SLOW": Z_slow_clean7,
    "ADAPTIVE": Z_adaptive_clean7
}

results7 = {}

for name, estimate in estimators.items():

    latency_down = tracking_latency(
        estimate,
        change_times[0],
        Z_initial,
        Z_changed
    )

    latency_up = tracking_latency(
        estimate,
        change_times[1],
        Z_changed,
        Z_initial
    )

    clean_latency_down = tracking_latency(
        clean_estimators[name],
        change_times[0],
        Z_initial,
        Z_changed
    )

    clean_latency_up = tracking_latency(
        clean_estimators[name],
        change_times[1],
        Z_changed,
        Z_initial
    )

    results7[name] = {

        "Overall_NRMSE": complex_nrmse(
            estimate,
            Z_ref7,
            common_mask
        ),

        "Stationary_NRMSE": complex_nrmse(
            estimate,
            Z_ref7,
            stationary_mask
        ),

        "Dynamic_NRMSE": complex_nrmse(
            estimate,
            Z_ref7,
            dynamic_mask
        ),

        "Clean_Stationary_NRMSE":
            complex_nrmse(
                clean_estimators[name],
                Z_ref7,
                stationary_mask
            ),

        "Magnitude_RMSE": magnitude_rmse(
            estimate,
            Z_ref7,
            common_mask
        ),

        "Phase_RMSE": phase_rmse(
            estimate,
            Z_ref7,
            common_mask
        ),

        "Latency_Down": latency_down,

        "Latency_Up": latency_up,

        "Clean_Latency_Down":
            clean_latency_down,

        "Clean_Latency_Up":
            clean_latency_up
    }

# ----------------------------------------------------------
# 10. ADAPTIVE SWITCHING ANALYSIS
# ----------------------------------------------------------

fast_fraction = (
    100*np.mean(
        mode7[common_mask] == 1
    )
)

stationary_fast_fraction = (
    100*np.mean(
        mode7[stationary_mask] == 1
    )
)

# Detect entries into fast mode

fast_entries = np.flatnonzero(
    (mode7[1:] == 1)
    & (mode7[:-1] == 0)
) + 1

# Count fast-mode entries outside
# transition evaluation intervals

false_entries = np.sum(
    stationary_mask[fast_entries]
)

print("\nEXP07: ADAPTIVE DUAL-TIMESCALE LOCK-IN")
print("="*60)

print(
    f"Probe frequency: {f0:.2f} Hz"
)

print(
    f"Initial impedance: "
    f"{abs(Z_initial)/1e3:.4f} kOhm"
)

print(
    f"Initial phase: "
    f"{np.angle(Z_initial, deg=True):.4f} deg"
)

print(
    f"Changed impedance: "
    f"{abs(Z_changed)/1e3:.4f} kOhm"
)

print(
    f"Changed phase: "
    f"{np.angle(Z_changed, deg=True):.4f} deg"
)

print(
    f"Fast window: {T_fast:.6f} s"
)

print(
    f"Slow window: {T_slow:.6f} s"
)

print(
    f"Update interval: {T_fast:.6f} s"
)

print(
    f"Retained samples: "
    f"{100*np.mean(valid7[:N_used]):.2f}%"
)

print(
    f"High threshold: "
    f"{100*threshold_high:.2f}%"
)

print(
    f"Low threshold: "
    f"{100*threshold_low:.2f}%"
)

print(
    f"Minimum fast-mode hold: "
    f"{hold_pairs*T_fast:.4f} s"
)

print(
    f"Completed balanced pairs: {n_pairs}"
)

print(
    f"Common evaluation estimates: "
    f"{np.sum(common_mask)}"
)

for name, result in results7.items():

    print(f"\n{name} ESTIMATOR")
    print("-"*45)

    print(
        f"Overall complex NRMSE: "
        f"{result['Overall_NRMSE']:.4f}%"
    )

    print(
        f"Stationary complex NRMSE: "
        f"{result['Stationary_NRMSE']:.4f}%"
    )

    print(
        f"Dynamic complex NRMSE: "
        f"{result['Dynamic_NRMSE']:.4f}%"
    )

    print(
        f"Clean stationary NRMSE: "
        f"{result['Clean_Stationary_NRMSE']:.6f}%"
    )

    print(
        f"Magnitude RMSE: "
        f"{result['Magnitude_RMSE']:.4f} kOhm"
    )

    print(
        f"Phase RMSE: "
        f"{result['Phase_RMSE']:.4f} deg"
    )

    print(
        f"Tracking latency (down): "
        f"{result['Latency_Down']*1000:.2f} ms"
    )

    print(
        f"Tracking latency (up): "
        f"{result['Latency_Up']*1000:.2f} ms"
    )

    print(
        f"Clean latency (down): "
        f"{result['Clean_Latency_Down']*1000:.2f} ms"
    )

    print(
        f"Clean latency (up): "
        f"{result['Clean_Latency_Up']*1000:.2f} ms"
    )

print("\nADAPTIVE SWITCHING PERFORMANCE")
print("-"*45)

print(
    f"Overall fast-mode usage: "
    f"{fast_fraction:.2f}%"
)

print(
    f"Stationary fast-mode usage: "
    f"{stationary_fast_fraction:.2f}%"
)

print(
    f"Fast-mode entries: "
    f"{len(fast_entries)}"
)

print(
    f"Stationary fast-mode entries: "
    f"{false_entries}"
)

# Comparative improvement

slow_error = results7["SLOW"][
    "Overall_NRMSE"
]

adaptive_error = results7["ADAPTIVE"][
    "Overall_NRMSE"
]

fast_stationary_error = results7["FAST"][
    "Stationary_NRMSE"
]

adaptive_stationary_error = results7[
    "ADAPTIVE"
]["Stationary_NRMSE"]

print("\nCOMPARATIVE PERFORMANCE")
print("-"*45)

print(
    f"Overall NRMSE reduction vs slow: "
    f"{100*(1-adaptive_error/slow_error):.2f}%"
)

print(
    f"Stationary NRMSE reduction vs fast: "
    f"{100*(1-adaptive_stationary_error/fast_stationary_error):.2f}%"
)

# ----------------------------------------------------------
# 11. ISOLATED CO-FREQUENCY REJECTION CONTROL
# ----------------------------------------------------------

# Compare estimates with and without the
# stationary 37 Hz interfering component.

Z_with_cofreq = pair_estimate(
    v_coded7 + cofreq7
)

Z_without_cofreq = pair_estimate(
    v_coded7
)

cofreq_error = complex_nrmse(
    Z_with_cofreq,
    Z_without_cofreq,
    np.ones(n_pairs, dtype=bool)
)

print("\nCO-FREQUENCY REJECTION CONTROL")
print("-"*45)

print(
    f"Isolated 37 Hz interference error: "
    f"{cofreq_error:.10f}%"
)

# ==========================================================
# 12. CONSOLIDATED RESULTS FIGURE
# ==========================================================

fig, ax = plt.subplots(
    2, 2,
    figsize=(12, 8)
)

# ----------------------------------------------------------
# A. Dynamic impedance magnitude
# ----------------------------------------------------------

ax[0, 0].plot(
    t7,
    abs(Z_true7)/1e3,
    "k--",
    linewidth=1.5,
    label="Ground truth"
)

ax[0, 0].step(
    t_est7,
    abs(Z_fast7)/1e3,
    where="post",
    linewidth=1,
    alpha=0.8,
    label="Fast estimator"
)

ax[0, 0].step(
    t_est7,
    abs(Z_slow7)/1e3,
    where="post",
    linewidth=1.4,
    label="Slow estimator"
)

ax[0, 0].step(
    t_est7,
    abs(Z_adaptive7)/1e3,
    where="post",
    linewidth=2,
    label="Adaptive estimator"
)

ax[0, 0].set_title(
    "(a) Dynamic impedance magnitude"
)

ax[0, 0].set_xlabel("Time (s)")
ax[0, 0].set_ylabel("Magnitude (kΩ)")
ax[0, 0].legend(fontsize=8)

# ----------------------------------------------------------
# B. Dynamic impedance phase
# ----------------------------------------------------------

ax[0, 1].plot(
    t7,
    np.angle(Z_true7, deg=True),
    "k--",
    linewidth=1.5,
    label="Ground truth"
)

ax[0, 1].step(
    t_est7,
    np.angle(Z_fast7, deg=True),
    where="post",
    linewidth=1,
    alpha=0.8,
    label="Fast estimator"
)

ax[0, 1].step(
    t_est7,
    np.angle(Z_slow7, deg=True),
    where="post",
    linewidth=1.4,
    label="Slow estimator"
)

ax[0, 1].step(
    t_est7,
    np.angle(Z_adaptive7, deg=True),
    where="post",
    linewidth=2,
    label="Adaptive estimator"
)

ax[0, 1].set_title(
    "(b) Dynamic impedance phase"
)

ax[0, 1].set_xlabel("Time (s)")
ax[0, 1].set_ylabel("Phase (degrees)")
ax[0, 1].legend(fontsize=8)

# ----------------------------------------------------------
# C. Change detection and switching
# ----------------------------------------------------------

ax[1, 0].step(
    t_est7,
    100*D7,
    where="post",
    label="Change indicator"
)

ax[1, 0].axhline(
    100*threshold_high,
    linestyle="--",
    label="High threshold"
)

ax[1, 0].axhline(
    100*threshold_low,
    linestyle=":",
    label="Low threshold"
)

# Shade intervals where fast mode is selected

for k in range(len(t_est7)):

    if mode7[k] == 1:

        ax[1, 0].axvspan(
            t_est7[k],
            min(
                t_est7[k]+T_fast,
                T_sim
            ),
            color="orange",
            alpha=0.12
        )

ax[1, 0].axvspan(
    0, 0,
    color="orange",
    alpha=0.12,
    label="Fast mode"
)

ax[1, 0].set_title(
    "(c) Adaptive change detection"
)

ax[1, 0].set_xlabel("Time (s)")
ax[1, 0].set_ylabel("Relative difference (%)")
ax[1, 0].legend(fontsize=8)

# ----------------------------------------------------------
# D. NRMSE comparison
# ----------------------------------------------------------

names = ["Fast", "Slow", "Adaptive"]

overall_values = [
    results7[k]["Overall_NRMSE"]
    for k in estimators
]

stationary_values = [
    results7[k]["Stationary_NRMSE"]
    for k in estimators
]

dynamic_values = [
    results7[k]["Dynamic_NRMSE"]
    for k in estimators
]

positions = np.arange(len(names))
width = 0.25

ax[1, 1].bar(
    positions-width,
    overall_values,
    width,
    label="Overall"
)

ax[1, 1].bar(
    positions,
    stationary_values,
    width,
    label="Stationary"
)

ax[1, 1].bar(
    positions+width,
    dynamic_values,
    width,
    label="Dynamic"
)

ax[1, 1].set_xticks(
    positions,
    names
)

ax[1, 1].set_title(
    "(d) Complex estimation error"
)

ax[1, 1].set_ylabel("Complex NRMSE (%)")
ax[1, 1].legend(fontsize=8)

# Mark physical transitions

for axis in [
    ax[0, 0],
    ax[0, 1],
    ax[1, 0]
]:

    for tc in change_times:

        axis.axvline(
            tc,
            color="gray",
            linestyle=":",
            alpha=0.7
        )

    axis.set_xlim(0, T_sim)

for axis in ax.flat:

    axis.grid(alpha=0.25)

plt.tight_layout()

plt.savefig(
    "EXP07_Adaptive_Phase_Coded_Lockin.pdf",
    bbox_inches="tight"
)

plt.savefig(
    "EXP07_Adaptive_Phase_Coded_Lockin.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()


# %% EXP07B: Hysteresis-optimised adaptive lock-in
import numpy as np
import matplotlib.pyplot as plt

# 1. Simulation parameters (same as EXP07)
fs, f0, Ip = 3700, 37, 1e-9
w0 = 2*np.pi*f0
Rs, Cdl = 10e3, 20e-9
R0, R1 = 200e3, 100e3
T = 15
changes = [5., 10.]
chip, guard = 500, 100
pair = 2*chip
slow_pairs = 4
Tf, Ts = pair/fs, slow_pairs*pair/fs
high, low = .18, .10
hold_pairs, recovery_pairs = 3, 2

# 2. Physical electrode and excitation
n = np.arange(T*fs)
t = n/fs
carrier = np.exp(1j*w0*t)
code = 1-2*((n//chip)%2)
valid = n%chip >= guard
R = np.where((t>=5)&(t<10), R1, R0)
def impedance(r):
    return Rs+r/(1+1j*w0*r*Cdl)
Ztrue = impedance(R)
Z0, Z1 = impedance(R0), impedance(R1)
i = Ip*code*carrier.real
vc = np.zeros(len(t))
vc[0] = Ip*(Z0-Rs).real
boundaries = np.r_[0, np.flatnonzero((np.diff(code)!=0)|(np.diff(R)!=0))+1, len(t)]
for a,b in zip(boundaries[:-1],boundaries[1:]):
    tau = R[a]*Cdl
    zp = impedance(R[a])-Rs
    p = Ip*code[a]*(zp*carrier[a:b]).real
    e = vc[a]-p[0]
    vc[a:b] = p+e*np.exp(-np.arange(b-a)/(fs*tau))
    if b<len(t):
        vc[b] = Ip*code[a]*(zp*carrier[b]).real+e*np.exp(-(b-a)/(fs*tau))
v = Rs*i+vc

# 3. Original EXP07 interference conditions
rng = np.random.default_rng(2026)
eeg = (15e-6*np.sin(2*np.pi*2*t)+10e-6*np.sin(2*np.pi*6*t+.4)
       +20e-6*np.sin(2*np.pi*10*t+.8)+8e-6*np.sin(2*np.pi*22*t+1.2)
       +5e-6*np.sin(2*np.pi*40*t+.6))
mains = 50e-6*np.sin(2*np.pi*50*t+.3)
noise = rng.normal(0,5e-6,len(t))
cofreq = 20e-6*np.cos(w0*t+.4)
x = v+eeg+mains+noise+cofreq

# 4. Balanced causal I/Q estimators
npairs = len(t)//pair
used = npairs*pair
te = np.arange(1,npairs+1)*Tf
ref = impedance(np.where((te>=5)&(te<10),R1,R0))
def fast_estimate(signal):
    p = (signal*code*carrier.conj()*valid)[:used].reshape(npairs,pair)
    counts = valid[:used].reshape(npairs,pair).sum(axis=1)
    return 2*p.sum(axis=1)/(Ip*counts)
def slow_estimate(fast):
    out = np.full(len(fast),complex(np.nan,np.nan))
    for k in range(slow_pairs-1,len(fast)):
        out[k] = np.mean(fast[k-slow_pairs+1:k+1])
    return out
F = fast_estimate(x)
S = slow_estimate(F)
Fc = fast_estimate(v)
Sc = slow_estimate(Fc)

# 5. Revised adaptive switching
# No ground truth or transition times enter this function.
def adaptive_estimate(fast,slow,hi=high,lo=low):
    out = np.full(len(fast),complex(np.nan,np.nan))
    D = np.full(len(fast),np.nan)
    mode = np.full(len(fast),-1,dtype=int)
    active = False
    hold = recovery = 0
    for k in range(len(fast)):
        if not np.isfinite(slow[k]):
            continue
        D[k] = abs(fast[k]-slow[k])/max(abs(slow[k]),1e-12)
        if not active:
            if D[k]>hi:
                active = True
                hold = hold_pairs
                recovery = 0
        else:
            if hold>0:
                hold -= 1
            if hold==0:
                recovery = recovery+1 if D[k]<lo else 0
                if recovery>=recovery_pairs:
                    active = False
                    recovery = 0
        out[k] = fast[k] if active else slow[k]
        mode[k] = int(active)
    return out,D,mode
A,D,mode = adaptive_estimate(F,S)
Ac,_,_ = adaptive_estimate(Fc,Sc)

# 6. Evaluation masks (not used by adaptive algorithm)
common = np.isfinite(S)
stationary = common.copy()
for tc in changes:
    stationary &= ~((te>=tc)&(te<tc+Ts))
dynamic = common & ~stationary

def nrmse(z,r,mask):
    return 100*np.sqrt(np.sum(abs(z[mask]-r[mask])**2)/np.sum(abs(r[mask])**2))
def latency(z,tc,old,new):
    stop = min([c for c in changes if c>tc]+[T])
    count = 0
    for k in np.flatnonzero((te>=tc)&(te<stop)&np.isfinite(z)):
        count = count+1 if abs(z[k]-new)<=.05*abs(new-old) else 0
        if count>=2:
            return 1000*(te[k]-tc)
    return np.nan

def fmt_latency(value):
    return f'{value:.2f} ms' if np.isfinite(value) else 'Not settled'

# 7. Consolidated numerical results
print('EXP07B: HYSTERESIS-OPTIMISED ADAPTIVE LOCK-IN')
print('='*65)
print(f'Initial impedance: {abs(Z0)/1e3:.4f} kOhm, {np.angle(Z0,deg=True):.4f} deg')
print(f'Changed impedance: {abs(Z1)/1e3:.4f} kOhm, {np.angle(Z1,deg=True):.4f} deg')
print(f'Fast window: {Tf:.6f} s | Slow window: {Ts:.6f} s')
print(f'Update interval: {Tf:.6f} s | Retention: {100*valid[:used].mean():.2f}%')
print(f'Thresholds: {100*high:.1f}% / {100*low:.1f}%')
print(f'Minimum hold: {hold_pairs*Tf:.4f} s | Recovery updates: {recovery_pairs}')
print(f'Balanced pairs: {npairs} | Common estimates: {common.sum()}')
results = {}
for name,z,zc in [('Fast',F,Fc),('Slow',S,Sc),('Adaptive',A,Ac)]:
    results[name] = [nrmse(z,ref,m) for m in [common,stationary,dynamic]]
    print(f'\n{name.upper()} ESTIMATOR')
    for label,value in zip(['Overall','Stationary','Dynamic'],results[name]):
        print(f'{label} complex NRMSE: {value:.4f}%')
    print(f'Clean stationary NRMSE: {nrmse(zc,ref,stationary):.6f}%')
    print(f'Magnitude RMSE: {np.sqrt(np.mean((abs(z[common])-abs(ref[common]))**2))/1e3:.4f} kOhm')
    print(f'Phase RMSE: {np.sqrt(np.mean(np.angle(z[common]/ref[common],deg=True)**2)):.4f} deg')
    for label,zz in [('Contaminated',z),('Clean',zc)]:
        print(f'{label} latency down: {fmt_latency(latency(zz,5,Z0,Z1))}')
        print(f'{label} latency up: {fmt_latency(latency(zz,10,Z1,Z0))}')
entries = np.flatnonzero((mode[1:]==1)&(mode[:-1]==0))+1
print('\nADAPTIVE SWITCHING')
print(f'Overall fast-mode usage: {100*np.mean(mode[common]==1):.2f}%')
print(f'Stationary fast-mode usage: {100*np.mean(mode[stationary]==1):.2f}%')
print(f'Fast-mode entries: {len(entries)}')
print(f'Stationary fast-mode entries: {stationary[entries].sum()}')
print(f'Overall NRMSE reduction vs slow: {100*(1-results["Adaptive"][0]/results["Slow"][0]):.2f}%')
print(f'Stationary NRMSE reduction vs fast: {100*(1-results["Adaptive"][1]/results["Fast"][1]):.2f}%')
print(f'Isolated 37 Hz interference error: {nrmse(fast_estimate(v+cofreq),Fc,np.ones(npairs,dtype=bool)):.10f}%')

# 8. Threshold sensitivity (same-data tuning, not validation)
rows = []
for hi in [.10,.15,.18,.20,.25]:
    for lo in [.05,.08,.10,.12]:
        if lo>=hi: continue
        z,_,m = adaptive_estimate(F,S,hi,lo)
        rows.append([100*hi,100*lo,*[nrmse(z,ref,q) for q in [common,stationary,dynamic]],100*np.mean(m[common]==1),100*np.mean(m[stationary]==1)])
print('\nTHRESHOLD SENSITIVITY (all values in %)')
print('   High     Low    Overall  Stationary    Dynamic   Fast mode   Stat.fast')
for row in sorted(rows,key=lambda r:r[2]):
    print(' '.join(f'{value:10.4f}' for value in row))

# 9. Consolidated results figure
fig,ax = plt.subplots(2,2,figsize=(12,8))
for axis,transform,title,ylabel in [(ax[0,0],lambda z:abs(z)/1e3,'(a) Dynamic impedance magnitude','Magnitude (kOhm)'),(ax[0,1],lambda z:np.angle(z,deg=True),'(b) Dynamic impedance phase','Phase (degrees)')]:
    axis.plot(t,transform(Ztrue),'k--',label='Ground truth')
    for label,z in [('Fast',F),('Slow',S),('Adaptive',A)]:
        axis.step(te,transform(z),where='post',label=label)
    axis.set(title=title,ylabel=ylabel,xlabel='Time (s)')
    axis.legend(fontsize=8)
axis = ax[1,0]
axis.step(te,100*D,where='post',label='Change indicator')
axis.axhline(100*high,ls='--',label='High threshold')
axis.axhline(100*low,ls=':',label='Low threshold')
for k in np.flatnonzero(mode==1):
    axis.axvspan(te[k],min(te[k]+Tf,T),alpha=.12,color='orange')
axis.axvspan(0,0,alpha=.12,color='orange',label='Fast mode')
axis.set(title='(c) Adaptive change detection',xlabel='Time (s)',ylabel='Relative difference (%)')
axis.legend(fontsize=8)
axis = ax[1,1]
p = np.arange(3)
for j,label in enumerate(['Overall','Stationary','Dynamic']):
    axis.bar(p+(j-1)*.25,[r[j] for r in results.values()],.25,label=label)
axis.set_xticks(p,list(results))
axis.set(title='(d) Complex estimation error',ylabel='Complex NRMSE (%)')
axis.legend(fontsize=8)
for axis in [ax[0,0],ax[0,1],ax[1,0]]:
    for tc in changes: axis.axvline(tc,color='gray',ls=':',alpha=.7)
    axis.set_xlim(0,T)
for axis in ax.flat: axis.grid(alpha=.25)
fig.tight_layout()
fig.savefig('EXP07B_Optimised_Adaptive_Lockin.pdf',bbox_inches='tight')
fig.savefig('EXP07B_Optimised_Adaptive_Lockin.png',dpi=300,bbox_inches='tight')
plt.show()


# %% EXP08: RC-model probe subtraction

# ==========================================================
# EXP08: MODEL-BASED PROBE SUBTRACTION FOR EEG RECOVERY
# Ear-EEG Electrode-Tissue Impedance Estimation
# ==========================================================

import numpy as np
import matplotlib.pyplot as plt

from scipy.signal import iirnotch, lfilter, welch

rng8 = np.random.default_rng(2026)

# ----------------------------------------------------------
# 1. SIMULATION PARAMETERS
# ----------------------------------------------------------

Rs = 10e3
Rct = 200e3
Cdl = 20e-9

f0 = 37
w0 = 2*np.pi*f0

Ip = 1e-9

fs8 = 3700
samples_per_cycle = 100

cycles_per_chip = 10

chip_samples = (
    cycles_per_chip*samples_per_cycle
)

guard_samples = samples_per_cycle

code_pattern = np.array([1, -1, 1, -1])

block_samples = (
    len(code_pattern)*chip_samples
)

n_blocks = 20

N8 = n_blocks*block_samples

t8 = np.arange(N8)/fs8

T_block = block_samples/fs8

carrier8 = np.exp(1j*w0*t8)

code8 = np.tile(
    np.repeat(code_pattern, chip_samples),
    n_blocks
)

valid8 = (
    np.arange(N8) % chip_samples
    >= guard_samples
)

Z_true = (
    Rs
    + Rct/(1 + 1j*w0*Rct*Cdl)
)

# Known excitation current

i_probe8 = (
    Ip*code8*np.real(carrier8)
)

# ----------------------------------------------------------
# 2. PHYSICAL RC ELECTRODE RESPONSE
# ----------------------------------------------------------

# This function calculates the exact RC response
# within each interval of constant code and parameters.
#
# Capacitor voltage continuity is preserved at
# phase reversals and parameter updates.

def physical_rc_response(
    R_series,
    R_transfer,
    C_double,
    initial_voltage=None
):

    R_transfer = np.broadcast_to(
        R_transfer, (N8,)
    )

    C_double = np.broadcast_to(
        C_double, (N8,)
    )

    v_cap = np.zeros(N8)

    Zp_initial = (
        R_transfer[0]
        / (
            1
            + 1j*w0
            * R_transfer[0]
            * C_double[0]
        )
    )

    if initial_voltage is None:

        v_cap[0] = (
            Ip*code8[0]
            * np.real(
                Zp_initial*carrier8[0]
            )
        )

    else:

        v_cap[0] = initial_voltage

    boundaries = np.flatnonzero(
        (np.diff(code8) != 0)
        | (np.diff(R_transfer) != 0)
        | (np.diff(C_double) != 0)
    ) + 1

    boundaries = np.concatenate(
        ([0], boundaries, [N8])
    )

    for start, end in zip(
        boundaries[:-1],
        boundaries[1:]
    ):

        idx = np.arange(start, end)

        c = code8[start]

        R_local = R_transfer[start]
        C_local = C_double[start]

        tau_local = R_local*C_local

        Zp_local = (
            R_local
            / (1 + 1j*w0*tau_local)
        )

        elapsed = (idx-start)/fs8

        particular = (
            Ip*c*np.real(
                Zp_local*carrier8[idx]
            )
        )

        initial_error = (
            v_cap[start] - particular[0]
        )

        v_cap[idx] = (
            particular
            + initial_error*np.exp(
                -elapsed/tau_local
            )
        )

        # Preserve capacitor voltage continuity

        if end < N8:

            next_particular = (
                Ip*c*np.real(
                    Zp_local*carrier8[end]
                )
            )

            v_cap[end] = (
                next_particular
                + initial_error*np.exp(
                    -(end-start)
                    / (fs8*tau_local)
                )
            )

    return (
        R_series*i_probe8 + v_cap
    )


# True physical electrode response.
# Used only to generate the simulated measurement
# and evaluate reconstruction accuracy.

v_probe_true = physical_rc_response(
    Rs,
    Rct,
    Cdl
)

# ----------------------------------------------------------
# 3. SYNTHETIC EEG GROUND TRUTH
# ----------------------------------------------------------

# Original EXP06 EEG components

eeg_base8 = (
    15e-6*np.sin(
        2*np.pi*2*t8
    )
    + 10e-6*np.sin(
        2*np.pi*6*t8 + 0.4
    )
    + 20e-6*np.sin(
        2*np.pi*10*t8 + 0.8
    )
    + 8e-6*np.sin(
        2*np.pi*22*t8 + 1.2
    )
    + 5e-6*np.sin(
        2*np.pi*40*t8 + 0.6
    )
)

# Deliberate physiological test component
# at exactly the impedance probe frequency.
#
# This replaces the separate EXP06 co-frequency
# interference component.

eeg_37Hz = (
    20e-6*np.cos(
        w0*t8 + 0.4
    )
)

eeg_true8 = (
    eeg_base8 + eeg_37Hz
)

# Power-line interference

mains8 = (
    50e-6*np.sin(
        2*np.pi*50*t8 + 0.3
    )
)

# Gaussian measurement noise

noise8 = rng8.normal(
    0,
    5e-6,
    N8
)

# EEG recording without injected probe,
# but with mains interference and noise.

background8 = (
    eeg_true8
    + mains8
    + noise8
)

# ----------------------------------------------------------
# 4. TWO EXPERIMENTAL CONDITIONS
# ----------------------------------------------------------

# Condition A:
# EEG contaminated only by impedance probe.

x_probe_only = (
    eeg_true8
    + v_probe_true
)

# Condition B:
# EEG contaminated by impedance probe,
# mains interference and Gaussian noise.

x_full = (
    background8
    + v_probe_true
)

# ----------------------------------------------------------
# 5. PHASE-CODED COMPLEX IMPEDANCE ESTIMATION
# ----------------------------------------------------------

reference8 = (
    code8*np.conj(carrier8)
)

def block_estimate(x_in):

    product = (
        x_in
        * reference8
        * valid8
    ).reshape(
        n_blocks,
        block_samples
    )

    counts = valid8.reshape(
        n_blocks,
        block_samples
    ).sum(axis=1)

    return (
        2*np.sum(product, axis=1)
        / (Ip*counts)
    )


# Clean control

Z_clean8 = block_estimate(
    v_probe_true
)

# ----------------------------------------------------------
# 6. ESTIMATE PHYSICAL RC PARAMETERS
# ----------------------------------------------------------

# Single-frequency complex impedance provides
# two independent measurements.
#
# Therefore, Rs is assumed known from calibration.
#
# Let:
# a = Re(Z_est) - Rs
# b = Im(Z_est)
#
# Rct_est = (a^2 + b^2)/a
#
# Cdl_est = -b/[w0*(a^2 + b^2)]

def estimate_rc_parameters(Z_est):

    a = Z_est.real - Rs
    b = Z_est.imag

    R_est = np.full(
        len(Z_est), np.nan
    )

    C_est = np.full(
        len(Z_est), np.nan
    )

    accepted = np.zeros(
        len(Z_est), dtype=bool
    )

    # Broad assumed admissible ranges.
    # These are numerical validity constraints,
    # not experimentally established ETI limits.

    R_min = 1e3
    R_max = 10e6

    C_min = 0.1e-9
    C_max = 1e-6

    last_R = np.nan
    last_C = np.nan

    for k in range(len(Z_est)):

        denominator = (
            a[k]**2 + b[k]**2
        )

        if (
            a[k] > 0
            and b[k] < 0
            and denominator > 0
        ):

            R_candidate = (
                denominator/a[k]
            )

            C_candidate = (
                -b[k]
                / (w0*denominator)
            )

            if (
                R_min <= R_candidate <= R_max
                and
                C_min <= C_candidate <= C_max
            ):

                last_R = R_candidate
                last_C = C_candidate

                accepted[k] = True

        # If a new estimate is invalid,
        # retain the previous valid estimate.

        R_est[k] = last_R
        C_est[k] = last_C

    return R_est, C_est, accepted


# ----------------------------------------------------------
# 7. CAUSAL MODEL-BASED PROBE RECONSTRUCTION
# ----------------------------------------------------------

# An impedance estimate becomes available only
# after the corresponding block has finished.
#
# Therefore, block k uses parameters estimated
# from block k-1.
#
# No future measurement samples are used.

def reconstruct_probe(x_in):

    Z_est = block_estimate(x_in)

    R_est, C_est, accepted = (
        estimate_rc_parameters(Z_est)
    )

    valid_indices = np.flatnonzero(
        np.isfinite(R_est)
        & np.isfinite(C_est)
    )

    if len(valid_indices) == 0:

        raise RuntimeError(
            "No physically valid RC estimates."
        )

    first_valid = valid_indices[0]

    if first_valid >= n_blocks-1:

        raise RuntimeError(
            "Insufficient blocks for causal recovery."
        )

    Z_used = np.empty(
        n_blocks,
        dtype=complex
    )

    R_used = np.empty(n_blocks)
    C_used = np.empty(n_blocks)

    # Initial values are used only to initialise
    # the reconstruction state.
    #
    # The startup interval is excluded from
    # all reported performance metrics.

    initial_R = R_est[first_valid]
    initial_C = C_est[first_valid]

    initial_Z = (
        Rs
        + initial_R
        / (
            1
            + 1j*w0*initial_R*initial_C
        )
    )

    Z_used[:] = initial_Z
    R_used[:] = initial_R
    C_used[:] = initial_C

    last_Z = initial_Z

    for k in range(
        first_valid+1,
        n_blocks
    ):

        if accepted[k-1]:

            last_Z = Z_est[k-1]

        Z_used[k] = last_Z

        R_used[k] = R_est[k-1]
        C_used[k] = C_est[k-1]

    # Expand block estimates to sample-level
    # zero-order-held parameter sequences.

    Z_samples = np.repeat(
        Z_used,
        block_samples
    )

    R_samples = np.repeat(
        R_used,
        block_samples
    )

    C_samples = np.repeat(
        C_used,
        block_samples
    )

    # --------------------------------------
    # Method 1: Phasor-based reconstruction
    # --------------------------------------

    # Assumes instantaneous steady-state
    # response at each phase reversal.

    v_probe_phasor = (
        Ip*code8*np.real(
            Z_samples*carrier8
        )
    )

    # --------------------------------------
    # Method 2: Physical RC reconstruction
    # --------------------------------------

    # Models the capacitor voltage continuity
    # and switching transient explicitly.

    v_probe_rc = physical_rc_response(
        Rs,
        R_samples,
        C_samples
    )

    eeg_phasor = (
        x_in - v_probe_phasor
    )

    eeg_rc = (
        x_in - v_probe_rc
    )

    return {
        "Z_est": Z_est,
        "R_est": R_est,
        "C_est": C_est,
        "Accepted": accepted,
        "First_valid": first_valid,
        "Probe_phasor": v_probe_phasor,
        "Probe_RC": v_probe_rc,
        "EEG_phasor": eeg_phasor,
        "EEG_RC": eeg_rc
    }


# Execute reconstruction independently
# for both contamination conditions.

recovery_A = reconstruct_probe(
    x_probe_only
)

recovery_B = reconstruct_probe(
    x_full
)

# ----------------------------------------------------------
# 8. CONVENTIONAL NOTCH FILTER BASELINE
# ----------------------------------------------------------

# A causal second-order 37 Hz notch filter.
#
# Q = 30 is an initial conventional design choice.
#
# Approximate notch bandwidth:
# f0/Q = 1.23 Hz

Q_notch = 30

b_notch, a_notch = iirnotch(
    f0,
    Q_notch,
    fs=fs8
)

eeg_notch_A = lfilter(
    b_notch,
    a_notch,
    x_probe_only
)

eeg_notch_B = lfilter(
    b_notch,
    a_notch,
    x_full
)

# ----------------------------------------------------------
# 9. COMMON EVALUATION INTERVAL
# ----------------------------------------------------------

# Exclude initial estimation and reconstruction
# startup, as well as notch filter startup.
#
# All methods are evaluated over exactly
# the same interval.
#
# Guard samples ARE INCLUDED in EEG evaluation.
# They are excluded only from impedance estimation.

startup_blocks = max(
    2,
    recovery_A["First_valid"] + 2,
    recovery_B["First_valid"] + 2
)

evaluation_start = (
    startup_blocks*block_samples
)

evaluation_mask = (
    np.arange(N8) >= evaluation_start
)

if not np.any(evaluation_mask):

    raise RuntimeError(
        "No samples remain for evaluation."
    )

# ----------------------------------------------------------
# 10. EEG PERFORMANCE METRICS
# ----------------------------------------------------------

def eeg_metrics(
    estimate,
    reference,
    mask=evaluation_mask
):

    y = estimate[mask]
    r = reference[mask]

    error = y-r

    rmse = (
        np.sqrt(np.mean(error**2))
        * 1e6
    )

    nrmse = (
        100
        * np.sqrt(
            np.sum(error**2)
            / np.sum(r**2)
        )
    )

    snr = (
        10*np.log10(
            np.sum(r**2)
            / max(
                np.sum(error**2),
                1e-30
            )
        )
    )

    correlation = np.corrcoef(
        y, r
    )[0, 1]

    return {
        "RMSE": rmse,
        "NRMSE": nrmse,
        "SNR": snr,
        "Correlation": correlation
    }


# ----------------------------------------------------------
# 11. PHYSIOLOGICAL 37 Hz PRESERVATION
# ----------------------------------------------------------

# Estimate the 37 Hz component using simultaneous
# least-squares fitting of the known synthetic
# EEG frequencies and the 50 Hz mains component.
#
# This reduces spectral leakage between tones.

fit_frequencies = [
    2, 6, 10, 22, 37, 40, 50
]

t_fit = t8[evaluation_mask]

fit_columns = [
    np.ones(len(t_fit))
]

for frequency in fit_frequencies:

    fit_columns.append(
        np.cos(
            2*np.pi*frequency*t_fit
        )
    )

    fit_columns.append(
        np.sin(
            2*np.pi*frequency*t_fit
        )
    )

fit_matrix = np.column_stack(
    fit_columns
)

def component_37Hz(signal):

    coefficients = np.linalg.lstsq(
        fit_matrix,
        signal[evaluation_mask],
        rcond=None
    )[0]

    idx = fit_frequencies.index(37)

    cosine_coefficient = (
        coefficients[1 + 2*idx]
    )

    sine_coefficient = (
        coefficients[2 + 2*idx]
    )

    phasor = (
        cosine_coefficient
        - 1j*sine_coefficient
    )

    return phasor


reference_37Hz = component_37Hz(
    eeg_true8
)

def preservation_metrics(signal):

    estimated_component = (
        component_37Hz(signal)
    )

    amplitude = (
        abs(estimated_component)*1e6
    )

    preservation = (
        100
        * abs(estimated_component)
        / abs(reference_37Hz)
    )

    phase_error = np.angle(
        estimated_component
        / reference_37Hz,
        deg=True
    )

    complex_error = (
        100
        * abs(
            estimated_component
            - reference_37Hz
        )
        / abs(reference_37Hz)
    )

    return {
        "Amplitude": amplitude,
        "Preservation": preservation,
        "Phase_error": phase_error,
        "Complex_error": complex_error
    }


# ----------------------------------------------------------
# 12. PROBE RECONSTRUCTION ACCURACY
# ----------------------------------------------------------

def probe_metrics(reconstructed_probe):

    true_probe = (
        v_probe_true[evaluation_mask]
    )

    estimated_probe = (
        reconstructed_probe[
            evaluation_mask
        ]
    )

    residual = (
        true_probe - estimated_probe
    )

    residual_rms = (
        np.sqrt(
            np.mean(residual**2)
        )*1e6
    )

    probe_nrmse = (
        100
        * np.sqrt(
            np.sum(residual**2)
            / np.sum(true_probe**2)
        )
    )

    suppression_db = (
        10*np.log10(
            np.sum(true_probe**2)
            / max(
                np.sum(residual**2),
                1e-30
            )
        )
    )

    return {
        "Residual_RMS": residual_rms,
        "Probe_NRMSE": probe_nrmse,
        "Suppression_dB": suppression_db
    }


# ----------------------------------------------------------
# 13. CONSOLIDATED METHOD COMPARISON
# ----------------------------------------------------------

methods_A = {
    "RAW": x_probe_only,
    "NOTCH": eeg_notch_A,
    "PHASOR": recovery_A["EEG_phasor"],
    "RC_MODEL": recovery_A["EEG_RC"]
}

methods_B = {
    "RAW": x_full,
    "NOTCH": eeg_notch_B,
    "PHASOR": recovery_B["EEG_phasor"],
    "RC_MODEL": recovery_B["EEG_RC"]
}

results_A = {
    name: eeg_metrics(signal, eeg_true8)
    for name, signal in methods_A.items()
}

results_B = {
    name: eeg_metrics(signal, eeg_true8)
    for name, signal in methods_B.items()
}

# Compare against the probe-free recording
# that still contains mains interference and noise.
#
# This isolates the effect of probe removal
# from general EEG denoising.

results_B_background = {
    name: eeg_metrics(signal, background8)
    for name, signal in methods_B.items()
}

preservation_A = {
    name: preservation_metrics(signal)
    for name, signal in methods_A.items()
}

preservation_B = {
    name: preservation_metrics(signal)
    for name, signal in methods_B.items()
}

probe_A_phasor = probe_metrics(
    recovery_A["Probe_phasor"]
)

probe_A_rc = probe_metrics(
    recovery_A["Probe_RC"]
)

probe_B_phasor = probe_metrics(
    recovery_B["Probe_phasor"]
)

probe_B_rc = probe_metrics(
    recovery_B["Probe_RC"]
)

# ----------------------------------------------------------
# 14. PRINT SIMULATION PARAMETERS
# ----------------------------------------------------------

print("\nEXP08: MODEL-BASED EEG RECOVERY")
print("="*65)

print(
    f"Reference impedance magnitude: "
    f"{abs(Z_true)/1e3:.4f} kOhm"
)

print(
    f"Reference impedance phase: "
    f"{np.angle(Z_true, deg=True):.4f} deg"
)

print(
    f"Probe frequency: {f0:.2f} Hz"
)

print(
    f"Peak excitation current: "
    f"{Ip*1e9:.2f} nA"
)

print(
    f"Estimation window: "
    f"{T_block:.6f} s"
)

print(
    f"Retained estimation samples: "
    f"{100*np.mean(valid8):.2f}%"
)

print(
    f"Total simulation duration: "
    f"{N8/fs8:.4f} s"
)

print(
    f"Evaluation starts at: "
    f"{evaluation_start/fs8:.4f} s"
)

print(
    f"Evaluation samples: "
    f"{np.sum(evaluation_mask)}"
)

print(
    f"True EEG peak amplitude: "
    f"{np.max(abs(eeg_true8))*1e6:.4f} uV"
)

print(
    f"True probe peak amplitude: "
    f"{np.max(abs(v_probe_true))*1e6:.4f} uV"
)

print(
    f"True physiological 37 Hz amplitude: "
    f"{abs(reference_37Hz)*1e6:.4f} uV"
)

# ----------------------------------------------------------
# 15. IMPEDANCE AND RC ESTIMATION RESULTS
# ----------------------------------------------------------

def print_parameter_results(
    name,
    recovery
):

    Z_est = recovery["Z_est"]

    R_est = recovery["R_est"]
    C_est = recovery["C_est"]

    accepted = recovery["Accepted"]

    mean_Z = np.mean(Z_est)

    impedance_nrmse = (
        100
        * np.sqrt(
            np.mean(
                abs(Z_est-Z_true)**2
            )
        )
        / abs(Z_true)
    )

    mean_R = np.nanmean(R_est)
    mean_C = np.nanmean(C_est)

    print(f"\n{name}")
    print("-"*50)

    print(
        f"Estimated impedance magnitude: "
        f"{abs(mean_Z)/1e3:.4f} kOhm"
    )

    print(
        f"Estimated impedance phase: "
        f"{np.angle(mean_Z, deg=True):.4f} deg"
    )

    print(
        f"Complex impedance NRMSE: "
        f"{impedance_nrmse:.4f}%"
    )

    print(
        f"Estimated Rct: "
        f"{mean_R/1e3:.4f} kOhm"
    )

    print(
        f"Estimated Cdl: "
        f"{mean_C*1e9:.4f} nF"
    )

    print(
        f"Rct mean relative error: "
        f"{100*abs(mean_R-Rct)/Rct:.4f}%"
    )

    print(
        f"Cdl mean relative error: "
        f"{100*abs(mean_C-Cdl)/Cdl:.4f}%"
    )

    print(
        f"Accepted parameter estimates: "
        f"{np.sum(accepted)}/{len(accepted)}"
    )


print("\nPHYSICAL PARAMETER ESTIMATION")
print("="*65)

print(
    f"True Rct: {Rct/1e3:.4f} kOhm"
)

print(
    f"True Cdl: {Cdl*1e9:.4f} nF"
)

print_parameter_results(
    "CONDITION A: PROBE ONLY",
    recovery_A
)

print_parameter_results(
    "CONDITION B: FULL CONTAMINATION",
    recovery_B
)

# ----------------------------------------------------------
# 16. PRINT EEG RECOVERY METRICS
# ----------------------------------------------------------

def print_eeg_table(title, results):

    print(f"\n{title}")
    print("="*75)

    print(
        f"{'Method':<12}"
        f"{'RMSE (uV)':>13}"
        f"{'NRMSE (%)':>13}"
        f"{'SNR (dB)':>13}"
        f"{'Correlation':>15}"
    )

    for name, result in results.items():

        print(
            f"{name:<12}"
            f"{result['RMSE']:>13.4f}"
            f"{result['NRMSE']:>13.4f}"
            f"{result['SNR']:>13.4f}"
            f"{result['Correlation']:>15.6f}"
        )


print_eeg_table(
    "CONDITION A: PROBE-ONLY EEG RECOVERY",
    results_A
)

print_eeg_table(
    "CONDITION B: FULL CONTAMINATION",
    results_B
)

print_eeg_table(
    "CONDITION B: RECOVERY RELATIVE TO "
    "PROBE-FREE RECORDING",
    results_B_background
)

# ----------------------------------------------------------
# 17. PRINT 37 Hz PRESERVATION RESULTS
# ----------------------------------------------------------

def print_preservation_table(
    title,
    results
):

    print(f"\n{title}")
    print("="*85)

    print(
        f"{'Method':<12}"
        f"{'Amplitude(uV)':>16}"
        f"{'Retained(%)':>15}"
        f"{'Phase err(deg)':>17}"
        f"{'Complex err(%)':>17}"
    )

    for name, result in results.items():

        print(
            f"{name:<12}"
            f"{result['Amplitude']:>16.4f}"
            f"{result['Preservation']:>15.4f}"
            f"{result['Phase_error']:>17.4f}"
            f"{result['Complex_error']:>17.4f}"
        )


print_preservation_table(
    "37 Hz PHYSIOLOGICAL COMPONENT: CONDITION A",
    preservation_A
)

print_preservation_table(
    "37 Hz PHYSIOLOGICAL COMPONENT: CONDITION B",
    preservation_B
)

# ----------------------------------------------------------
# 18. PRINT PROBE SUPPRESSION RESULTS
# ----------------------------------------------------------

print("\nPROBE RECONSTRUCTION AND SUPPRESSION")
print("="*75)

probe_results = {
    "A: PHASOR": probe_A_phasor,
    "A: RC MODEL": probe_A_rc,
    "B: PHASOR": probe_B_phasor,
    "B: RC MODEL": probe_B_rc
}

for name, result in probe_results.items():

    print(f"\n{name}")
    print("-"*40)

    print(
        f"Residual probe RMS: "
        f"{result['Residual_RMS']:.4f} uV"
    )

    print(
        f"Probe reconstruction NRMSE: "
        f"{result['Probe_NRMSE']:.4f}%"
    )

    print(
        f"Probe suppression: "
        f"{result['Suppression_dB']:.4f} dB"
    )

# ----------------------------------------------------------
# 19. COMPARATIVE PERFORMANCE
# ----------------------------------------------------------

print("\nCOMPARATIVE PERFORMANCE")
print("="*65)

rmse_reduction_A = (
    100
    * (
        1
        - results_A["RC_MODEL"]["RMSE"]
        / results_A["RAW"]["RMSE"]
    )
)

rmse_reduction_B = (
    100
    * (
        1
        - results_B["RC_MODEL"]["RMSE"]
        / results_B["RAW"]["RMSE"]
    )
)

probe_reduction_B = (
    100
    * (
        1
        - results_B_background["RC_MODEL"]["RMSE"]
        / results_B_background["RAW"]["RMSE"]
    )
)

rc_vs_phasor = (
    100
    * (
        1
        - probe_B_rc["Residual_RMS"]
        / probe_B_phasor["Residual_RMS"]
    )
)

print(
    f"EEG RMSE reduction, probe-only: "
    f"{rmse_reduction_A:.2f}%"
)

print(
    f"EEG RMSE reduction, full contamination: "
    f"{rmse_reduction_B:.2f}%"
)

print(
    f"Probe-related RMSE reduction: "
    f"{probe_reduction_B:.2f}%"
)

print(
    f"RC residual improvement vs phasor: "
    f"{rc_vs_phasor:.2f}%"
)

print(
    f"37 Hz preservation using notch: "
    f"{preservation_B['NOTCH']['Preservation']:.2f}%"
)

print(
    f"37 Hz preservation using RC model: "
    f"{preservation_B['RC_MODEL']['Preservation']:.2f}%"
)

# ==========================================================
# 20. CONSOLIDATED RESULTS FIGURE
# ==========================================================

fig, ax = plt.subplots(
    2, 3,
    figsize=(16, 9)
)

# ----------------------------------------------------------
# A. Raw EEG contamination
# ----------------------------------------------------------

ax[0, 0].plot(
    t8,
    x_full*1e6,
    linewidth=0.9,
    alpha=0.8,
    label="Raw recording"
)

ax[0, 0].plot(
    t8,
    eeg_true8*1e6,
    linewidth=1.3,
    label="True EEG"
)

ax[0, 0].set_xlim(3.0, 3.5)

ax[0, 0].set_title(
    "(a) Probe-contaminated EEG"
)

ax[0, 0].set_xlabel("Time (s)")
ax[0, 0].set_ylabel("Voltage (µV)")
ax[0, 0].legend(fontsize=8)

# ----------------------------------------------------------
# B. EEG recovery without mains and noise
# ----------------------------------------------------------

ax[0, 1].plot(
    t8,
    eeg_true8*1e6,
    "k--",
    linewidth=1.5,
    label="True EEG"
)

ax[0, 1].plot(
    t8,
    eeg_notch_A*1e6,
    linewidth=0.9,
    alpha=0.8,
    label="Notch"
)

ax[0, 1].plot(
    t8,
    recovery_A["EEG_RC"]*1e6,
    linewidth=1.3,
    label="RC subtraction"
)

ax[0, 1].set_xlim(3.0, 3.5)

ax[0, 1].set_title(
    "(b) Probe-only EEG recovery"
)

ax[0, 1].set_xlabel("Time (s)")
ax[0, 1].set_ylabel("Voltage (µV)")
ax[0, 1].legend(fontsize=8)

# ----------------------------------------------------------
# C. EEG recovery with mains and noise
# ----------------------------------------------------------

ax[0, 2].plot(
    t8,
    background8*1e6,
    "k--",
    linewidth=1.1,
    label="Probe-free recording"
)

ax[0, 2].plot(
    t8,
    recovery_B["EEG_RC"]*1e6,
    linewidth=1.0,
    alpha=0.85,
    label="RC subtraction"
)

ax[0, 2].set_xlim(3.0, 3.5)

ax[0, 2].set_title(
    "(c) Recovery under full contamination"
)

ax[0, 2].set_xlabel("Time (s)")
ax[0, 2].set_ylabel("Voltage (µV)")
ax[0, 2].legend(fontsize=8)

# ----------------------------------------------------------
# D. Frequency-domain comparison
# ----------------------------------------------------------

spectral_signals = {
    "True EEG": eeg_true8,
    "Raw": x_full,
    "Notch": eeg_notch_B,
    "RC subtraction": recovery_B["EEG_RC"]
}

for name, signal in spectral_signals.items():

    frequencies, psd = welch(
        signal[evaluation_mask]*1e6,
        fs=fs8,
        nperseg=7400,
        noverlap=3700
    )

    psd_db = (
        10*np.log10(
            np.maximum(psd, 1e-20)
        )
    )

    ax[1, 0].plot(
        frequencies,
        psd_db,
        linewidth=1.0,
        label=name
    )

ax[1, 0].axvline(
    37,
    linestyle="--",
    alpha=0.5
)

ax[1, 0].set_xlim(0, 70)

ax[1, 0].set_title(
    "(d) EEG spectral preservation"
)

ax[1, 0].set_xlabel("Frequency (Hz)")
ax[1, 0].set_ylabel("PSD (dB re 1 µV²/Hz)")
ax[1, 0].legend(fontsize=8)

# ----------------------------------------------------------
# E. EEG reconstruction RMSE
# ----------------------------------------------------------

method_names = [
    "Raw",
    "Notch",
    "Phasor",
    "RC model"
]

positions = np.arange(4)
width = 0.25

values_A = [
    r["RMSE"]
    for r in results_A.values()
]

values_B = [
    r["RMSE"]
    for r in results_B.values()
]

values_B_background = [
    r["RMSE"]
    for r in results_B_background.values()
]

ax[1, 1].bar(
    positions-width,
    values_A,
    width,
    label="Probe only"
)

ax[1, 1].bar(
    positions,
    values_B,
    width,
    label="Full contamination"
)

ax[1, 1].bar(
    positions+width,
    values_B_background,
    width,
    label="Relative to probe-free"
)

ax[1, 1].set_xticks(
    positions,
    method_names
)

ax[1, 1].set_yscale("log")

ax[1, 1].set_title(
    "(e) EEG reconstruction error"
)

ax[1, 1].set_ylabel("RMSE (µV)")
ax[1, 1].legend(fontsize=8)

# ----------------------------------------------------------
# F. Physiological 37 Hz preservation
# ----------------------------------------------------------

preservation_values_A = [
    r["Preservation"]
    for r in preservation_A.values()
]

preservation_values_B = [
    r["Preservation"]
    for r in preservation_B.values()
]

bars_A = ax[1, 2].bar(
    positions-0.18,
    preservation_values_A,
    0.36,
    label="Probe only"
)

bars_B = ax[1, 2].bar(
    positions+0.18,
    preservation_values_B,
    0.36,
    label="Full contamination"
)

ax[1, 2].axhline(
    100,
    color="black",
    linestyle="--",
    label="Ideal preservation"
)

ax[1, 2].bar_label(
    bars_B,
    fmt="%.1f",
    padding=3,
    fontsize=7
)

ax[1, 2].set_xticks(
    positions,
    method_names
)

ax[1, 2].set_title(
    "(f) Physiological 37 Hz preservation"
)

ax[1, 2].set_ylabel(
    "Recovered amplitude (%)"
)

ax[1, 2].legend(fontsize=8)

for axis in ax.flat:

    axis.grid(alpha=0.25)

plt.tight_layout()

plt.savefig(
    "EXP08_EEG_Recovery.pdf",
    bbox_inches="tight"
)

plt.savefig(
    "EXP08_EEG_Recovery.png",
    dpi=300,
    bbox_inches="tight"
)

# ==========================================================
# 21. ADDITIONAL PHYSICAL MODEL VALIDATION
# ==========================================================

fig2, ax2 = plt.subplots(
    2, 2,
    figsize=(11, 7)
)

# ----------------------------------------------------------
# A. Probe reconstruction near a phase reversal
# ----------------------------------------------------------

transition = (
    12*chip_samples/fs8
)

ax2[0, 0].plot(
    t8,
    v_probe_true*1e6,
    "k--",
    linewidth=1.4,
    label="True physical probe"
)

ax2[0, 0].plot(
    t8,
    recovery_B["Probe_phasor"]*1e6,
    linewidth=1.0,
    label="Phasor reconstruction"
)

ax2[0, 0].plot(
    t8,
    recovery_B["Probe_RC"]*1e6,
    linewidth=1.2,
    label="RC reconstruction"
)

ax2[0, 0].axvspan(
    transition,
    transition+guard_samples/fs8,
    alpha=0.15,
    label="Guard interval"
)

ax2[0, 0].set_xlim(
    transition-0.025,
    transition+0.06
)

ax2[0, 0].set_title(
    "(a) Probe switching transient"
)

ax2[0, 0].set_xlabel("Time (s)")
ax2[0, 0].set_ylabel("Voltage (µV)")
ax2[0, 0].legend(fontsize=8)

# ----------------------------------------------------------
# B. Residual probe error
# ----------------------------------------------------------

residual_phasor = (
    v_probe_true
    - recovery_B["Probe_phasor"]
)

residual_rc = (
    v_probe_true
    - recovery_B["Probe_RC"]
)

ax2[0, 1].plot(
    t8,
    residual_phasor*1e6,
    linewidth=1.0,
    label="Phasor residual"
)

ax2[0, 1].plot(
    t8,
    residual_rc*1e6,
    linewidth=1.2,
    label="RC residual"
)

ax2[0, 1].set_xlim(
    transition-0.025,
    transition+0.06
)

ax2[0, 1].set_title(
    "(b) Residual probe voltage"
)

ax2[0, 1].set_xlabel("Time (s)")
ax2[0, 1].set_ylabel("Residual (µV)")
ax2[0, 1].legend(fontsize=8)

# ----------------------------------------------------------
# C. Estimated charge transfer resistance
# ----------------------------------------------------------

t_blocks = (
    np.arange(1, n_blocks+1)
    * T_block
)

ax2[1, 0].axhline(
    Rct/1e3,
    color="black",
    linestyle="--",
    label="True Rct"
)

ax2[1, 0].plot(
    t_blocks,
    recovery_A["R_est"]/1e3,
    marker="o",
    markersize=3,
    label="Probe only"
)

ax2[1, 0].plot(
    t_blocks,
    recovery_B["R_est"]/1e3,
    marker="s",
    markersize=3,
    label="Full contamination"
)

ax2[1, 0].set_title(
    "(c) Estimated charge transfer resistance"
)

ax2[1, 0].set_xlabel("Time (s)")
ax2[1, 0].set_ylabel("Rct (kΩ)")
ax2[1, 0].legend(fontsize=8)

# ----------------------------------------------------------
# D. Estimated double-layer capacitance
# ----------------------------------------------------------

ax2[1, 1].axhline(
    Cdl*1e9,
    color="black",
    linestyle="--",
    label="True Cdl"
)

ax2[1, 1].plot(
    t_blocks,
    recovery_A["C_est"]*1e9,
    marker="o",
    markersize=3,
    label="Probe only"
)

ax2[1, 1].plot(
    t_blocks,
    recovery_B["C_est"]*1e9,
    marker="s",
    markersize=3,
    label="Full contamination"
)

ax2[1, 1].set_title(
    "(d) Estimated double-layer capacitance"
)

ax2[1, 1].set_xlabel("Time (s)")
ax2[1, 1].set_ylabel("Cdl (nF)")
ax2[1, 1].legend(fontsize=8)

for axis in ax2.flat:

    axis.grid(alpha=0.25)

plt.tight_layout()

plt.savefig(
    "EXP08_Physical_Model_Validation.pdf",
    bbox_inches="tight"
)

plt.savefig(
    "EXP08_Physical_Model_Validation.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()


# %% EXP09: Balanced phase-code optimisation

# ==========================================================
# EXP09: BALANCED PHASE-CODE OPTIMISATION
# Ear-EEG Electrode-Tissue Impedance Estimation
# ==========================================================

import numpy as np
import matplotlib.pyplot as plt

from itertools import combinations

# ----------------------------------------------------------
# 1. SIMULATION PARAMETERS
# ----------------------------------------------------------

Rs = 10e3
Rct = 200e3
Cdl = 20e-9

f0 = 37.0
w0 = 2*np.pi*f0

Ip = 1e-9

fs9 = 3700

samples_per_cycle = 100

block_cycles = 40

block_samples = (
    block_cycles*samples_per_cycle
)

T_block = block_samples/fs9

n_blocks = 20

N9 = n_blocks*block_samples

t9 = np.arange(N9)/fs9

t_block = np.arange(block_samples)/fs9

carrier9 = np.exp(1j*w0*t9)

carrier_block = np.exp(1j*w0*t_block)

Zp = Rct/(1 + 1j*w0*Rct*Cdl)

Z_true = Rs + Zp

tau_eti = Rct*Cdl

interference_amplitude = 20e-6

# Frequency sweep for analytical code comparison

freq_sweep = np.unique(
    np.concatenate([
        np.linspace(1, 100, 991),
        [37.0]
    ])
)

# Physiological EEG band used for optimisation

eeg_band = (
    (freq_sweep >= 1)
    & (freq_sweep <= 45)
)

baseline_pattern = np.array(
    [1, -1, 1, -1]
)

# ----------------------------------------------------------
# 2. GENERATE ALL BALANCED BINARY CODES
# ----------------------------------------------------------

def generate_balanced_codes(length):

    if length % 2 != 0:

        raise ValueError(
            "Code length must be even."
        )

    patterns = []

    for positive_positions in combinations(
        range(length),
        length//2
    ):

        code = -np.ones(
            length,
            dtype=int
        )

        code[
            list(positive_positions)
        ] = 1

        patterns.append(code)

    return patterns


codes4 = generate_balanced_codes(4)

codes8 = generate_balanced_codes(8)

all_codes = codes4 + codes8


def code_string(pattern):

    return "".join(
        "+" if value == 1 else "-"
        for value in pattern
    )


def reversal_count(pattern):

    # Include the boundary between successive blocks.

    return int(
        np.sum(
            pattern != np.roll(pattern, 1)
        )
    )


# ----------------------------------------------------------
# 3. CONSTRUCT CODE AND GUARD MASK
# ----------------------------------------------------------

def build_code(pattern, blocks=1):

    length = len(pattern)

    if block_samples % length != 0:

        raise ValueError(
            "Code length must divide block_samples."
        )

    chip_samples = block_samples//length

    # Identical 10% discarded fraction for all codes.
    #
    # Four-chip codes: 100 guard samples per chip.
    # Eight-chip codes: 50 guard samples per chip.

    guard_samples = chip_samples//10

    code_block = np.repeat(
        pattern,
        chip_samples
    )

    valid_block = (
        np.arange(block_samples)
        % chip_samples
        >= guard_samples
    )

    code = np.tile(
        code_block,
        blocks
    )

    valid = np.tile(
        valid_block,
        blocks
    )

    return (
        code,
        valid,
        chip_samples,
        guard_samples
    )


# ----------------------------------------------------------
# 4. EXACT PHYSICAL RC RESPONSE
# ----------------------------------------------------------

def physical_response(
    code,
    R_series=Rs,
    R_transfer=Rct,
    C_double=Cdl,
    initial_voltage=None
):

    N = len(code)

    time = np.arange(N)/fs9

    carrier = np.exp(1j*w0*time)

    current = (
        Ip*code*np.real(carrier)
    )

    R_array = np.broadcast_to(
        R_transfer, (N,)
    )

    C_array = np.broadcast_to(
        C_double, (N,)
    )

    v_cap = np.zeros(N)

    Zp_initial = (
        R_array[0]
        / (
            1
            + 1j*w0
            * R_array[0]
            * C_array[0]
        )
    )

    if initial_voltage is None:

        v_cap[0] = (
            Ip*code[0]
            * np.real(Zp_initial)
        )

    else:

        v_cap[0] = initial_voltage

    boundaries = np.flatnonzero(
        (np.diff(code) != 0)
        | (np.diff(R_array) != 0)
        | (np.diff(C_array) != 0)
    ) + 1

    boundaries = np.concatenate(
        ([0], boundaries, [N])
    )

    for start, end in zip(
        boundaries[:-1],
        boundaries[1:]
    ):

        idx = np.arange(start, end)

        c = code[start]

        R_local = R_array[start]

        C_local = C_array[start]

        tau_local = R_local*C_local

        Zp_local = (
            R_local
            / (1 + 1j*w0*tau_local)
        )

        elapsed = (idx-start)/fs9

        particular = (
            Ip*c*np.real(
                Zp_local*carrier[idx]
            )
        )

        initial_error = (
            v_cap[start] - particular[0]
        )

        v_cap[idx] = (
            particular
            + initial_error*np.exp(
                -elapsed/tau_local
            )
        )

        # Preserve capacitor voltage continuity.

        if end < N:

            next_particular = (
                Ip*c*np.real(
                    Zp_local*carrier[end]
                )
            )

            v_cap[end] = (
                next_particular
                + initial_error*np.exp(
                    -(end-start)
                    / (fs9*tau_local)
                )
            )

    return (
        R_series*current + v_cap
    )


# ----------------------------------------------------------
# 5. COHERENT COMPLEX IMPEDANCE ESTIMATION
# ----------------------------------------------------------

def block_estimate(signal, code, valid):

    N = len(signal)

    blocks = N//block_samples

    time = np.arange(N)/fs9

    reference = (
        code*np.exp(-1j*w0*time)
    )

    product = (
        signal*reference*valid
    ).reshape(
        blocks,
        block_samples
    )

    counts = valid.reshape(
        blocks,
        block_samples
    ).sum(axis=1)

    return (
        2*np.sum(product, axis=1)
        / (Ip*counts)
    )


def complex_nrmse(estimates, reference=Z_true):

    return (
        100*np.sqrt(
            np.mean(
                abs(estimates-reference)**2
            )
        )/abs(reference)
    )


# ----------------------------------------------------------
# 6. ANALYTICAL INTERFERENCE SENSITIVITY
# ----------------------------------------------------------

# A real sinusoidal interferer contains positive and
# negative frequency components.
#
# Both components are included in the analysis.
#
# The worst-phase sensitivity is calculated exactly
# from the two complex frequency-response terms.
#
# This avoids optimising for a single arbitrary
# interference phase.

E_positive = np.exp(
    2j*np.pi
    * freq_sweep[:, None]
    * t_block[None, :]
)

E_negative = np.conj(E_positive)


def interference_sensitivity(
    code_block,
    valid_block
):

    reference = (
        code_block
        * np.conj(carrier_block)
        * valid_block
    )

    Nv = np.sum(valid_block)

    H_positive = (
        E_positive @ reference
    )/Nv

    H_negative = (
        E_negative @ reference
    )/Nv

    scale = (
        100*interference_amplitude
        / (Ip*abs(Z_true))
    )

    # Exact maximum over interference phase.

    worst_phase_error = scale*(
        abs(H_positive)
        + abs(H_negative)
    )

    # RMS over uniformly distributed phase.

    rms_phase_error = scale*np.sqrt(
        abs(H_positive)**2
        + abs(H_negative)**2
    )

    return (
        worst_phase_error,
        rms_phase_error
    )


# Conventional unmodulated reference.
# Use the same guard mask as the EXP06 baseline.

_, conventional_valid, _, _ = build_code(
    baseline_pattern
)

conventional_worst, conventional_rms = (
    interference_sensitivity(
        np.ones(block_samples),
        conventional_valid
    )
)


# ----------------------------------------------------------
# 7. PHYSICAL TRANSIENT METRICS
# ----------------------------------------------------------

def physical_metrics(pattern):

    # Simulate multiple blocks and exclude startup.

    code, valid, chip, guard = build_code(
        pattern,
        blocks=4
    )

    N = len(code)

    time = np.arange(N)/fs9

    v_physical = physical_response(code)

    v_ideal = (
        Ip*code*np.real(
            Z_true*np.exp(1j*w0*time)
        )
    )

    clean_Z = block_estimate(
        v_physical,
        code,
        valid
    )

    clean_error = complex_nrmse(
        clean_Z[1:]
    )

    evaluation = (
        np.arange(N) >= block_samples
    )

    transient_error = (
        v_physical-v_ideal
    )[evaluation]

    transient_rms = (
        np.sqrt(
            np.mean(transient_error**2)
        )*1e6
    )

    return (
        clean_error,
        transient_rms
    )


# ----------------------------------------------------------
# 8. EVALUATE EVERY CANDIDATE CODE
# ----------------------------------------------------------

idx37 = np.argmin(
    abs(freq_sweep-f0)
)

results = []

for pattern in all_codes:

    code_block, valid_block, chip, guard = (
        build_code(pattern)
    )

    worst_curve, rms_curve = (
        interference_sensitivity(
            code_block,
            valid_block
        )
    )

    clean_error, transient_rms = (
        physical_metrics(pattern)
    )

    # Worst-case sensitivity over the entire
    # physiological EEG band.

    worst_band = np.max(
        worst_curve[eeg_band]
    )

    # Frequency-averaged RMS sensitivity.

    mean_band = np.sqrt(
        np.mean(
            rms_curve[eeg_band]**2
        )
    )

    peak_index = np.argmax(
        worst_curve[eeg_band]
    )

    peak_frequency = (
        freq_sweep[eeg_band][peak_index]
    )

    results.append({

        "Pattern": pattern.copy(),

        "Code": code_string(pattern),

        "Length": len(pattern),

        "Reversals": reversal_count(pattern),

        "Chip_ms": 1000*chip/fs9,

        "Guard_ms": 1000*guard/fs9,

        "Retained": 100*np.mean(valid_block),

        "Cofrequency": worst_curve[idx37],

        "Worst_band": worst_band,

        "Mean_band": mean_band,

        "Peak_frequency": peak_frequency,

        "Clean_NRMSE": clean_error,

        "Transient_RMS": transient_rms,

        "Worst_curve": worst_curve,

        "RMS_curve": rms_curve

    })


baseline = next(
    r for r in results
    if np.array_equal(
        r["Pattern"],
        baseline_pattern
    )
)


# ----------------------------------------------------------
# 9. MULTI-OBJECTIVE CODE OPTIMISATION
# ----------------------------------------------------------

# Design constraints:
#
# 1. Preserve co-frequency cancellation.
# 2. Limit clean impedance estimation bias.
# 3. Maintain equal integration duration.
# 4. Maintain equal retained sample fraction.
#
# The clean NRMSE limit is a preliminary
# engineering design requirement.

clean_limit = 0.5

cofrequency_limit = 1e-8

# Optimisation weights.
#
# These are engineering preferences, not
# experimentally established clinical requirements.

weight_worst = 0.45

weight_average = 0.25

weight_transient = 0.20

weight_clean = 0.10


for r in results:

    r["Feasible"] = (

        r["Cofrequency"]
        <= cofrequency_limit

        and

        r["Clean_NRMSE"]
        <= clean_limit

    )

    worst_ratio = (
        r["Worst_band"]
        / baseline["Worst_band"]
    )

    average_ratio = (
        r["Mean_band"]
        / baseline["Mean_band"]
    )

    transient_ratio = (
        r["Transient_RMS"]
        / baseline["Transient_RMS"]
    )

    clean_ratio = (
        r["Clean_NRMSE"]
        / max(
            baseline["Clean_NRMSE"],
            1e-12
        )
    )

    r["Score"] = (

        weight_worst*worst_ratio

        + weight_average*average_ratio

        + weight_transient*transient_ratio

        + weight_clean*clean_ratio

    )


feasible = [
    r for r in results
    if r["Feasible"]
]

if len(feasible) == 0:

    raise RuntimeError(
        "No candidate satisfies design constraints."
    )

ranked = sorted(
    feasible,
    key=lambda r: (
        r["Score"],
        r["Reversals"],
        r["Code"]
    )
)

best = ranked[0]

best4 = min(
    [
        r for r in feasible
        if r["Length"] == 4
    ],
    key=lambda r: r["Score"]
)

feasible8 = [
    r for r in feasible
    if r["Length"] == 8
]

best8 = (
    min(
        feasible8,
        key=lambda r: r["Score"]
    )
    if feasible8
    else None
)


# ----------------------------------------------------------
# 10. PARETO FRONT ANALYSIS
# ----------------------------------------------------------

# A candidate is Pareto-optimal if no other
# feasible candidate is at least as good in
# every objective and strictly better in one.

objectives = [
    "Worst_band",
    "Mean_band",
    "Transient_RMS",
    "Clean_NRMSE"
]

pareto = []

for candidate in feasible:

    x = np.array([
        candidate[key]
        for key in objectives
    ])

    dominated = False

    for other in feasible:

        if other is candidate:
            continue

        y = np.array([
            other[key]
            for key in objectives
        ])

        tolerance = (
            1e-8*np.maximum(
                np.maximum(abs(x), abs(y)),
                1e-12
            )
        )

        if (
            np.all(y <= x+tolerance)
            and np.any(y < x-tolerance)
        ):

            dominated = True
            break

    if not dominated:

        pareto.append(candidate)


# ----------------------------------------------------------
# 11. PRINT ANALYTICAL OPTIMISATION RESULTS
# ----------------------------------------------------------

print("\nEXP09: BALANCED PHASE-CODE OPTIMISATION")
print("="*85)

print(
    f"Probe frequency: {f0:.2f} Hz"
)

print(
    f"Reference impedance: "
    f"{abs(Z_true)/1e3:.4f} kOhm"
)

print(
    f"Reference phase: "
    f"{np.angle(Z_true, deg=True):.4f} deg"
)

print(
    f"Integration window: {T_block:.6f} s"
)

print(
    f"Samples per block: {block_samples}"
)

print(
    f"Four-chip candidates: {len(codes4)}"
)

print(
    f"Eight-chip candidates: {len(codes8)}"
)

print(
    f"Total candidates: {len(results)}"
)

print(
    f"Feasible candidates: {len(feasible)}"
)

print(
    f"Pareto-optimal candidates: {len(pareto)}"
)

print(
    f"Clean NRMSE constraint: {clean_limit:.2f}%"
)

print(
    f"Co-frequency constraint: "
    f"{cofrequency_limit:.1e}%"
)

print(
    f"Frequency sweep: "
    f"{freq_sweep[0]:.1f}-"
    f"{freq_sweep[-1]:.1f} Hz"
)

print(
    "Optimisation band: 1-45 Hz"
)

print("\nTOP 15 FEASIBLE CODES")
print("="*110)

print(
    f"{'Code':<12}"
    f"{'Length':>8}"
    f"{'Switches':>10}"
    f"{'Worst(%)':>12}"
    f"{'Mean(%)':>12}"
    f"{'Clean(%)':>13}"
    f"{'Transient(uV)':>16}"
    f"{'Score':>12}"
)

for r in ranked[:15]:

    print(
        f"{r['Code']:<12}"
        f"{r['Length']:>8}"
        f"{r['Reversals']:>10}"
        f"{r['Worst_band']:>12.4f}"
        f"{r['Mean_band']:>12.4f}"
        f"{r['Clean_NRMSE']:>13.6f}"
        f"{r['Transient_RMS']:>16.4f}"
        f"{r['Score']:>12.6f}"
    )


def print_code_details(title, r):

    print(f"\n{title}")
    print("-"*65)

    print(
        f"Code pattern: {r['Code']}"
    )

    print(
        f"Code length: {r['Length']}"
    )

    print(
        f"Reversals per block: {r['Reversals']}"
    )

    print(
        f"Chip duration: {r['Chip_ms']:.4f} ms"
    )

    print(
        f"Guard duration: {r['Guard_ms']:.4f} ms"
    )

    print(
        f"Retained samples: {r['Retained']:.2f}%"
    )

    print(
        f"Co-frequency error: "
        f"{r['Cofrequency']:.10f}%"
    )

    print(
        f"Worst-case band sensitivity: "
        f"{r['Worst_band']:.4f}%"
    )

    print(
        f"Frequency-averaged RMS sensitivity: "
        f"{r['Mean_band']:.4f}%"
    )

    print(
        f"Peak sensitivity frequency: "
        f"{r['Peak_frequency']:.4f} Hz"
    )

    print(
        f"Clean complex NRMSE: "
        f"{r['Clean_NRMSE']:.6f}%"
    )

    print(
        f"Physical switching transient RMS: "
        f"{r['Transient_RMS']:.4f} uV"
    )

    print(
        f"Normalised optimisation score: "
        f"{r['Score']:.6f}"
    )


print_code_details(
    "EXP06 BASELINE",
    baseline
)

print_code_details(
    "BEST FOUR-CHIP CODE",
    best4
)

if best8 is not None:

    print_code_details(
        "BEST FEASIBLE EIGHT-CHIP CODE",
        best8
    )

print_code_details(
    "SELECTED OPTIMISED CODE",
    best
)


# ----------------------------------------------------------
# 12. COMPARATIVE ANALYTICAL PERFORMANCE
# ----------------------------------------------------------

def reduction(new, old):

    return 100*(1-new/old)


print("\nANALYTICAL PERFORMANCE IMPROVEMENT")
print("="*65)

print(
    f"Worst-case sensitivity reduction: "
    f"{reduction(best['Worst_band'], baseline['Worst_band']):.2f}%"
)

print(
    f"Average sensitivity reduction: "
    f"{reduction(best['Mean_band'], baseline['Mean_band']):.2f}%"
)

print(
    f"Switching transient RMS reduction: "
    f"{reduction(best['Transient_RMS'], baseline['Transient_RMS']):.2f}%"
)

print(
    f"Phase reversal reduction: "
    f"{reduction(best['Reversals'], baseline['Reversals']):.2f}%"
)

print(
    f"Optimisation score reduction: "
    f"{100*(1-best['Score']):.2f}%"
)

print(
    f"Integration duration change: 0.00%"
)


# ----------------------------------------------------------
# 13. PREPARE INDEPENDENT MONTE CARLO VALIDATION
# ----------------------------------------------------------

# The candidate code is selected using analytical
# sensitivity and physical transient metrics.
#
# Randomised EEG and interference realisations
# below are NOT used for candidate selection.

rng_validation = np.random.default_rng(9091)

n_trials = 100

validation_patterns = {
    "Baseline": baseline["Pattern"],
    "Optimised": best["Pattern"]
}

if best8 is not None:

    validation_patterns["Best 8-chip"] = (
        best8["Pattern"]
    )

prepared = {}

for name, pattern in validation_patterns.items():

    code, valid, chip, guard = build_code(
        pattern,
        blocks=n_blocks
    )

    v_true = physical_response(code)

    prepared[name] = {

        "Code": code,

        "Valid": valid,

        "Probe": v_true,

        "Clean_Z": block_estimate(
            v_true,
            code,
            valid
        )

    }


# ----------------------------------------------------------
# 14. CAUSAL RC PROBE SUBTRACTION
# ----------------------------------------------------------

# Same reconstruction principle as EXP08.
#
# Each block uses parameters estimated from
# the previous completed block.
#
# Startup samples are excluded from evaluation.

evaluation_mask = (
    np.arange(N9)
    >= 2*block_samples
)


def rc_reconstruction(
    measured,
    code,
    valid
):

    Z_est = block_estimate(
        measured,
        code,
        valid
    )

    R_est = np.full(
        n_blocks,
        np.nan
    )

    C_est = np.full(
        n_blocks,
        np.nan
    )

    accepted = np.zeros(
        n_blocks,
        dtype=bool
    )

    last_R = np.nan

    last_C = np.nan

    for k, z in enumerate(Z_est):

        a = z.real-Rs

        b = z.imag

        denominator = a*a+b*b

        if (
            a > 0
            and b < 0
            and denominator > 0
        ):

            R_candidate = (
                denominator/a
            )

            C_candidate = (
                -b/(w0*denominator)
            )

            if (
                1e3 <= R_candidate <= 10e6

                and

                0.1e-9 <= C_candidate <= 1e-6
            ):

                last_R = R_candidate

                last_C = C_candidate

                accepted[k] = True

        R_est[k] = last_R

        C_est[k] = last_C

    # Require a valid initial completed block.
    # Otherwise report a reconstruction failure.

    if not accepted[0]:

        return None, Z_est, accepted

    R_used = np.concatenate(
        ([R_est[0]], R_est[:-1])
    )

    C_used = np.concatenate(
        ([C_est[0]], C_est[:-1])
    )

    R_samples = np.repeat(
        R_used,
        block_samples
    )

    C_samples = np.repeat(
        C_used,
        block_samples
    )

    reconstructed = physical_response(
        code,
        R_transfer=R_samples,
        C_double=C_samples
    )

    return (
        reconstructed,
        Z_est,
        accepted
    )


# ----------------------------------------------------------
# 15. RANDOMISED INTERFERENCE GENERATION
# ----------------------------------------------------------

def generate_background(rng):

    # Synthetic EEG with randomised amplitudes
    # and phases.

    eeg_frequencies = [
        2, 6, 10, 22, 37, 40
    ]

    nominal_amplitudes = np.array([
        15, 10, 20, 8, 20, 5
    ])*1e-6

    eeg = np.zeros(N9)

    for f, amplitude in zip(
        eeg_frequencies,
        nominal_amplitudes
    ):

        amplitude = (
            amplitude
            * rng.uniform(0.5, 1.5)
        )

        phase = rng.uniform(
            0, 2*np.pi
        )

        eeg += amplitude*np.cos(
            2*np.pi*f*t9+phase
        )

    # Randomised 50 Hz mains interference.

    mains = rng.uniform(
        25e-6, 75e-6
    )*np.cos(
        2*np.pi*50*t9
        + rng.uniform(0, 2*np.pi)
    )

    # Randomised measurement noise.

    noise = rng.normal(
        0,
        rng.uniform(3e-6, 10e-6),
        N9
    )

    # Additional off-frequency interferer.
    # Its frequency and phase are independently
    # randomised in every trial.

    f_interference = rng.uniform(
        25, 50
    )

    additional = rng.uniform(
        10e-6, 30e-6
    )*np.cos(
        2*np.pi*f_interference*t9
        + rng.uniform(0, 2*np.pi)
    )

    return (
        eeg+mains+noise+additional,
        f_interference
    )


# ----------------------------------------------------------
# 16. MONTE CARLO VALIDATION
# ----------------------------------------------------------

validation = {

    name: {

        "Impedance_NRMSE": [],

        "Residual_RMS": [],

        "Suppression_dB": [],

        "Accepted_fraction": [],

        "Failures": 0

    }

    for name in prepared
}

trial_frequencies = []

print("\nINDEPENDENT MONTE CARLO VALIDATION")
print("="*65)

for trial in range(n_trials):

    # Identical background for all candidate codes.

    background, f_interference = (
        generate_background(
            rng_validation
        )
    )

    trial_frequencies.append(
        f_interference
    )

    for name, data in prepared.items():

        code = data["Code"]

        valid = data["Valid"]

        v_true = data["Probe"]

        measured = (
            v_true+background
        )

        reconstructed, Z_est, accepted = (
            rc_reconstruction(
                measured,
                code,
                valid
            )
        )

        impedance_error = complex_nrmse(
            Z_est[2:]
        )

        validation[name][
            "Impedance_NRMSE"
        ].append(
            impedance_error
        )

        validation[name][
            "Accepted_fraction"
        ].append(
            100*np.mean(accepted)
        )

        if reconstructed is None:

            validation[name]["Failures"] += 1

            validation[name][
                "Residual_RMS"
            ].append(np.nan)

            validation[name][
                "Suppression_dB"
            ].append(np.nan)

            continue

        residual = (
            v_true-reconstructed
        )[evaluation_mask]

        probe_reference = (
            v_true[evaluation_mask]
        )

        residual_rms = (
            np.sqrt(
                np.mean(residual**2)
            )*1e6
        )

        suppression = (
            10*np.log10(
                np.sum(probe_reference**2)
                / max(
                    np.sum(residual**2),
                    1e-30
                )
            )
        )

        validation[name][
            "Residual_RMS"
        ].append(
            residual_rms
        )

        validation[name][
            "Suppression_dB"
        ].append(
            suppression
        )

    if (trial+1) % 20 == 0:

        print(
            f"Completed {trial+1}/{n_trials} trials"
        )


# ----------------------------------------------------------
# 17. SUMMARISE VALIDATION RESULTS
# ----------------------------------------------------------

def finite_values(values):

    values = np.asarray(
        values,
        dtype=float
    )

    return values[
        np.isfinite(values)
    ]


def summarise(values):

    values = finite_values(values)

    if len(values) == 0:

        return {
            "Mean": np.nan,
            "Median": np.nan,
            "Std": np.nan,
            "P95": np.nan,
            "Worst": np.nan
        }

    return {

        "Mean": np.mean(values),

        "Median": np.median(values),

        "Std": np.std(
            values,
            ddof=1
        ) if len(values) > 1 else 0.0,

        "P95": np.percentile(
            values, 95
        ),

        "Worst": np.max(values)

    }


validation_summary = {}

for name, data in validation.items():

    impedance_stats = summarise(
        data["Impedance_NRMSE"]
    )

    residual_stats = summarise(
        data["Residual_RMS"]
    )

    suppression_stats = summarise(
        data["Suppression_dB"]
    )

    validation_summary[name] = {

        "Impedance": impedance_stats,

        "Residual": residual_stats,

        "Suppression": suppression_stats

    }

    print(f"\n{name.upper()}")
    print("-"*65)

    print(
        f"Mean impedance NRMSE: "
        f"{impedance_stats['Mean']:.4f}%"
    )

    print(
        f"Median impedance NRMSE: "
        f"{impedance_stats['Median']:.4f}%"
    )

    print(
        f"Impedance NRMSE standard deviation: "
        f"{impedance_stats['Std']:.4f}%"
    )

    print(
        f"95th-percentile impedance NRMSE: "
        f"{impedance_stats['P95']:.4f}%"
    )

    print(
        f"Worst observed impedance NRMSE: "
        f"{impedance_stats['Worst']:.4f}%"
    )

    print(
        f"Mean residual probe RMS: "
        f"{residual_stats['Mean']:.4f} uV"
    )

    print(
        f"95th-percentile residual probe RMS: "
        f"{residual_stats['P95']:.4f} uV"
    )

    print(
        f"Mean probe suppression: "
        f"{suppression_stats['Mean']:.4f} dB"
    )

    print(
        f"Mean accepted parameter estimates: "
        f"{np.mean(data['Accepted_fraction']):.2f}%"
    )

    print(
        f"Reconstruction failures: "
        f"{data['Failures']}/{n_trials}"
    )


# ----------------------------------------------------------
# 18. PAIRED VALIDATION COMPARISON
# ----------------------------------------------------------

base_errors = np.asarray(
    validation["Baseline"][
        "Impedance_NRMSE"
    ]
)

opt_errors = np.asarray(
    validation["Optimised"][
        "Impedance_NRMSE"
    ]
)

base_residual = np.asarray(
    validation["Baseline"][
        "Residual_RMS"
    ]
)

opt_residual = np.asarray(
    validation["Optimised"][
        "Residual_RMS"
    ]
)

paired_valid = (
    np.isfinite(base_residual)
    & np.isfinite(opt_residual)
)

print("\nPAIRED VALIDATION PERFORMANCE")
print("="*65)

print(
    f"Mean impedance NRMSE reduction: "
    f"{reduction(np.mean(opt_errors), np.mean(base_errors)):.2f}%"
)

print(
    f"95th-percentile impedance NRMSE reduction: "
    f"{reduction(np.percentile(opt_errors,95), np.percentile(base_errors,95)):.2f}%"
)

print(
    f"Trials with lower impedance NRMSE: "
    f"{100*np.mean(opt_errors < base_errors):.2f}%"
)

if np.any(paired_valid):

    print(
        f"Mean residual probe RMS reduction: "
        f"{reduction(np.mean(opt_residual[paired_valid]), np.mean(base_residual[paired_valid])):.2f}%"
    )

    print(
        f"Trials with lower residual probe RMS: "
        f"{100*np.mean(opt_residual[paired_valid] < base_residual[paired_valid]):.2f}%"
    )

    print(
        f"Valid paired reconstruction trials: "
        f"{np.sum(paired_valid)}/{n_trials}"
    )


# Paired bootstrap confidence interval for
# the mean impedance NRMSE improvement.

rng_bootstrap = np.random.default_rng(9092)

paired_difference = (
    base_errors-opt_errors
)

bootstrap_indices = rng_bootstrap.integers(
    0,
    n_trials,
    size=(2000, n_trials)
)

bootstrap_means = np.mean(
    paired_difference[bootstrap_indices],
    axis=1
)

ci_low, ci_high = np.percentile(
    bootstrap_means,
    [2.5, 97.5]
)

print(
    f"Mean paired NRMSE improvement: "
    f"{np.mean(paired_difference):.4f} percentage points"
)

print(
    f"95% bootstrap confidence interval: "
    f"[{ci_low:.4f}, {ci_high:.4f}] percentage points"
)


# ----------------------------------------------------------
# 19. OPTIMISATION WEIGHT SENSITIVITY
# ----------------------------------------------------------

# Check whether the selected code depends
# strongly on the chosen objective weights.

weight_sets = {

    "Balanced": [0.45, 0.25, 0.20, 0.10],

    "Spectral priority": [0.65, 0.25, 0.05, 0.05],

    "Transient priority": [0.25, 0.15, 0.50, 0.10],

    "Clean accuracy priority": [0.25, 0.15, 0.10, 0.50]

}

print("\nOBJECTIVE WEIGHT SENSITIVITY")
print("="*65)

for label, weights in weight_sets.items():

    def alternative_score(r):

        ratios = np.array([

            r["Worst_band"]
            / baseline["Worst_band"],

            r["Mean_band"]
            / baseline["Mean_band"],

            r["Transient_RMS"]
            / baseline["Transient_RMS"],

            r["Clean_NRMSE"]
            / max(
                baseline["Clean_NRMSE"],
                1e-12
            )

        ])

        return np.dot(
            weights,
            ratios
        )

    selected = min(
        feasible,
        key=alternative_score
    )

    print(
        f"{label:<26}"
        f"Code: {selected['Code']:<10}"
        f"Score: {alternative_score(selected):.6f}"
    )


# ==========================================================
# 20. CONSOLIDATED OPTIMISATION FIGURE
# ==========================================================

fig, ax = plt.subplots(
    2, 3,
    figsize=(16, 9)
)

# ----------------------------------------------------------
# A. Baseline and optimised phase codes
# ----------------------------------------------------------

base_code, _, _, _ = build_code(
    baseline["Pattern"]
)

opt_code, _, _, _ = build_code(
    best["Pattern"]
)

ax[0, 0].step(
    t_block,
    base_code+1.4,
    where="post",
    label=f"Baseline {baseline['Code']}"
)

ax[0, 0].step(
    t_block,
    opt_code-1.4,
    where="post",
    label=f"Optimised {best['Code']}"
)

ax[0, 0].set_yticks(
    [-2.4, -0.4, 0.4, 2.4],
    ["-1", "+1", "-1", "+1"]
)

ax[0, 0].set_title(
    "(a) Balanced phase sequences"
)

ax[0, 0].set_xlabel("Time (s)")
ax[0, 0].set_ylabel("Code level")
ax[0, 0].legend(fontsize=8)

# ----------------------------------------------------------
# B. Worst-phase interference sensitivity
# ----------------------------------------------------------

ax[0, 1].plot(
    freq_sweep,
    conventional_worst,
    label="Conventional",
    alpha=0.7
)

ax[0, 1].plot(
    freq_sweep,
    baseline["Worst_curve"],
    label="EXP06 baseline"
)

ax[0, 1].plot(
    freq_sweep,
    best["Worst_curve"],
    label="Optimised",
    linewidth=1.5
)

ax[0, 1].axvline(
    f0,
    linestyle="--",
    alpha=0.5
)

ax[0, 1].set_xlim(25, 50)

ax[0, 1].set_title(
    "(b) Near-carrier sensitivity"
)

ax[0, 1].set_xlabel(
    "Interference frequency (Hz)"
)

ax[0, 1].set_ylabel(
    "Worst-phase complex error (%)"
)

ax[0, 1].legend(fontsize=8)

# ----------------------------------------------------------
# C. Full-band sensitivity
# ----------------------------------------------------------

ax[0, 2].plot(
    freq_sweep,
    baseline["RMS_curve"],
    label="Baseline"
)

ax[0, 2].plot(
    freq_sweep,
    best["RMS_curve"],
    label="Optimised"
)

ax[0, 2].axvspan(
    1, 45,
    alpha=0.1,
    label="Optimisation band"
)

ax[0, 2].set_title(
    "(c) Full-band RMS sensitivity"
)

ax[0, 2].set_xlabel(
    "Interference frequency (Hz)"
)

ax[0, 2].set_ylabel(
    "Phase-averaged RMS error (%)"
)

ax[0, 2].legend(fontsize=8)

# ----------------------------------------------------------
# D. Candidate trade-off and Pareto front
# ----------------------------------------------------------

for length, marker in [
    (4, "o"),
    (8, "^")
]:

    group = [
        r for r in feasible
        if r["Length"] == length
    ]

    ax[1, 0].scatter(
        [
            r["Worst_band"]
            for r in group
        ],
        [
            r["Transient_RMS"]
            for r in group
        ],
        marker=marker,
        alpha=0.5,
        label=f"{length}-chip feasible"
    )

ax[1, 0].scatter(
    [
        r["Worst_band"]
        for r in pareto
    ],
    [
        r["Transient_RMS"]
        for r in pareto
    ],
    facecolors="none",
    edgecolors="black",
    s=90,
    label="Pareto-optimal"
)

ax[1, 0].scatter(
    baseline["Worst_band"],
    baseline["Transient_RMS"],
    marker="s",
    s=100,
    label="Baseline"
)

ax[1, 0].scatter(
    best["Worst_band"],
    best["Transient_RMS"],
    marker="*",
    s=220,
    label="Selected"
)

ax[1, 0].set_title(
    "(d) Multi-objective code trade-off"
)

ax[1, 0].set_xlabel(
    "Worst-case sensitivity (%)"
)

ax[1, 0].set_ylabel(
    "Switching transient RMS (µV)"
)

ax[1, 0].legend(fontsize=7)

# ----------------------------------------------------------
# E. Normalised analytical comparison
# ----------------------------------------------------------

metric_labels = [
    "Worst\nsensitivity",
    "Average\nsensitivity",
    "Switching\ntransient",
    "Clean\nNRMSE"
]

metric_keys = [
    "Worst_band",
    "Mean_band",
    "Transient_RMS",
    "Clean_NRMSE"
]

baseline_values = np.ones(4)

optimised_values = [

    best[key]
    / max(baseline[key], 1e-12)

    for key in metric_keys
]

positions = np.arange(4)

ax[1, 1].bar(
    positions-0.18,
    baseline_values,
    0.36,
    label="Baseline"
)

bars = ax[1, 1].bar(
    positions+0.18,
    optimised_values,
    0.36,
    label="Optimised"
)

ax[1, 1].bar_label(
    bars,
    fmt="%.2f",
    padding=3,
    fontsize=8
)

ax[1, 1].set_xticks(
    positions,
    metric_labels
)

ax[1, 1].set_title(
    "(e) Normalised objective comparison"
)

ax[1, 1].set_ylabel(
    "Relative to baseline"
)

ax[1, 1].legend(fontsize=8)

# ----------------------------------------------------------
# F. Top candidate scores
# ----------------------------------------------------------

top = ranked[:10]

ax[1, 2].barh(
    np.arange(len(top)),
    [
        r["Score"]
        for r in top
    ]
)

ax[1, 2].set_yticks(
    np.arange(len(top)),
    [
        r["Code"]
        for r in top
    ]
)

ax[1, 2].invert_yaxis()

ax[1, 2].axvline(
    1,
    linestyle="--",
    label="Baseline score"
)

ax[1, 2].set_title(
    "(f) Top feasible code scores"
)

ax[1, 2].set_xlabel(
    "Normalised score (lower is better)"
)

ax[1, 2].legend(fontsize=8)

for axis in ax.flat:

    axis.grid(alpha=0.25)

plt.tight_layout()

plt.savefig(
    "EXP09_Code_Optimisation.pdf",
    bbox_inches="tight"
)

plt.savefig(
    "EXP09_Code_Optimisation.png",
    dpi=300,
    bbox_inches="tight"
)


# ==========================================================
# 21. MONTE CARLO VALIDATION FIGURE
# ==========================================================

fig2, ax2 = plt.subplots(
    2, 2,
    figsize=(12, 8)
)

names = list(validation.keys())

# ----------------------------------------------------------
# A. Impedance NRMSE distributions
# ----------------------------------------------------------

ax2[0, 0].boxplot(
    [
        validation[name][
            "Impedance_NRMSE"
        ]
        for name in names
    ]
)

ax2[0, 0].set_xticks(
    np.arange(1, len(names)+1),
    names
)

ax2[0, 0].set_title(
    "(a) Impedance estimation robustness"
)

ax2[0, 0].set_ylabel(
    "Complex NRMSE (%)"
)

# ----------------------------------------------------------
# B. Residual probe RMS distributions
# ----------------------------------------------------------

ax2[0, 1].boxplot(
    [
        finite_values(
            validation[name][
                "Residual_RMS"
            ]
        )
        for name in names
    ]
)

ax2[0, 1].set_xticks(
    np.arange(1, len(names)+1),
    names
)

ax2[0, 1].set_title(
    "(b) RC probe reconstruction error"
)

ax2[0, 1].set_ylabel(
    "Residual probe RMS (µV)"
)

# ----------------------------------------------------------
# C. Empirical cumulative error distribution
# ----------------------------------------------------------

for name in names:

    values = np.sort(
        validation[name][
            "Impedance_NRMSE"
        ]
    )

    cumulative = (
        100*np.arange(
            1, len(values)+1
        )/len(values)
    )

    ax2[1, 0].step(
        values,
        cumulative,
        where="post",
        label=name
    )

ax2[1, 0].set_title(
    "(c) Empirical error distribution"
)

ax2[1, 0].set_xlabel(
    "Complex NRMSE (%)"
)

ax2[1, 0].set_ylabel(
    "Cumulative trials (%)"
)

ax2[1, 0].legend(fontsize=8)

# ----------------------------------------------------------
# D. Paired trial comparison
# ----------------------------------------------------------

ax2[1, 1].scatter(
    base_errors,
    opt_errors,
    s=20,
    alpha=0.65
)

limit = 1.05*max(
    np.max(base_errors),
    np.max(opt_errors)
)

ax2[1, 1].plot(
    [0, limit],
    [0, limit],
    "k--",
    label="Equal performance"
)

ax2[1, 1].set_xlim(0, limit)
ax2[1, 1].set_ylim(0, limit)

ax2[1, 1].set_aspect(
    "equal",
    adjustable="box"
)

ax2[1, 1].set_title(
    "(d) Paired Monte Carlo comparison"
)

ax2[1, 1].set_xlabel(
    "Baseline NRMSE (%)"
)

ax2[1, 1].set_ylabel(
    "Optimised NRMSE (%)"
)

ax2[1, 1].legend(fontsize=8)

for axis in ax2.flat:

    axis.grid(alpha=0.25)

plt.tight_layout()

plt.savefig(
    "EXP09_Monte_Carlo_Validation.pdf",
    bbox_inches="tight"
)

plt.savefig(
    "EXP09_Monte_Carlo_Validation.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()
