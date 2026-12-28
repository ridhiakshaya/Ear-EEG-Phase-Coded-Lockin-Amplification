"""# EXP11: Optimised interference-aware phase coding and noise-adaptive tracking

Simulation-only analysis using synthetic EEG and a simplified Randles-type circuit. No patient data or hardware/clinical validation. Original research code provided by Akshaya Ridhi; packaging changes are described in CHANGELOG.md."""


# %% Final EXP11 experiment
# ==============================================================
# EXP11: OPTIMISED INTERFERENCE-AWARE PHASE CODING
#        AND NOISE-ADAPTIVE IMPEDANCE TRACKING
# ==============================================================

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

from scipy.signal import lfilter, welch
from pathlib import Path
from time import perf_counter

START_TIME = perf_counter()

# ==============================================================
# 1. CONFIGURATION
# ==============================================================

SEED = 2026

fs = 3700
f0 = 37.0
w0 = 2 * np.pi * f0
dt = 1 / fs

Ip = 1e-9

Rs = 10e3
Rct = 200e3
Cdl = 20e-9

samples_per_cycle = 100
chip_samples = 1000
guard_samples = 100

fast_samples = 2000
slow_samples = 4000

T_fast = fast_samples / fs
T_slow = slow_samples / fs

N_BLOCKS = 30
N = N_BLOCKS * slow_samples

t = np.arange(N) / fs

carrier = np.exp(1j * w0 * t)
carrier_next = carrier * np.exp(1j * w0 * dt)

cos_carrier = carrier.real

valid = (
    np.arange(N) % chip_samples
    >= guard_samples
)

N_MC = 100
N_BOOTSTRAP = 2000

PCT_HIGH = 0.12
PCT_LOW = 0.06

SIGMA_HIGH = 4.0
SIGMA_LOW = 2.0

MIN_RELATIVE_CHANGE = 0.035

MIN_FAST_HOLD = 2
RETURN_CONFIRM = 2

NOISE_HISTORY = 12
WARMUP = 6

EPS = 1e-15

CODES = {
    "EXP06": np.array([1, -1, 1, -1]),
    "EXP09": np.array([1, -1, -1, 1])
}

SCENARIOS = [
    "S1", "S2", "S3",
    "S4", "S5", "S6"
]

SCENARIO_NAMES = {
    "S1": "Stationary nominal electrode",
    "S2": "Abrupt impedance transitions",
    "S3": "Gradual impedance variation",
    "S4": "Series resistance mismatch",
    "S5": "Additional RC branch",
    "S6": "Dynamic combined mismatch"
}

METHODS = [
    "Fixed",
    "Percentage",
    "Noise-aware"
]

OUT = Path("EXP11_Results")
OUT.mkdir(exist_ok=True)

plt.rcParams.update({
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "legend.fontsize": 8,
    "figure.dpi": 120
})

# ==============================================================
# 2. ELECTRODE IMPEDANCE
# ==============================================================

def impedance(rct, cdl, rs=Rs):

    return rs + rct / (
        1 + 1j*w0*rct*cdl
    )


Z_nominal = impedance(Rct, Cdl)

Z_changed = impedance(
    100e3,
    Cdl
)

print("=" * 75)
print("EXP11: OPTIMISED NOISE-ADAPTIVE LOCK-IN")
print("=" * 75)

print(f"Probe frequency: {f0:.2f} Hz")
print(f"Sampling frequency: {fs} Hz")
print(f"Peak excitation: {Ip*1e9:.2f} nA")

print(
    f"Nominal impedance: "
    f"{abs(Z_nominal)/1e3:.4f} kOhm"
)

print(
    f"Nominal phase: "
    f"{np.angle(Z_nominal, deg=True):.4f} deg"
)

print(
    f"Changed impedance: "
    f"{abs(Z_changed)/1e3:.4f} kOhm"
)

print(f"Fast window: {T_fast:.6f} s")
print(f"Slow window: {T_slow:.6f} s")
print(f"Duration: {N/fs:.4f} s")
print(f"Monte Carlo trials: {N_MC}")

# ==============================================================
# 3. PRECOMPUTED PHASE CODES AND REFERENCES
# ==============================================================

code_signals = {}

references = {}

currents = {}

for name, pattern in CODES.items():

    code = np.tile(
        np.repeat(pattern, chip_samples),
        N_BLOCKS
    )

    code_signals[name] = code

    references[name] = (
        code
        * np.conj(carrier)
        * valid
    )

    currents[name] = (
        Ip * code * cos_carrier
    )

count_fast = valid.reshape(
    -1, fast_samples
).sum(axis=1)

endpoints = (
    np.arange(1, N//fast_samples + 1)
    * fast_samples - 1
)

estimate_times = t[endpoints]

print("\nBALANCED WINDOW VERIFICATION")
print("-" * 65)

for name, code in code_signals.items():

    fast_balance = (
        (code*valid)
        .reshape(-1, fast_samples)
        .sum(axis=1)
    )

    slow_balance = (
        (code*valid)
        .reshape(-1, slow_samples)
        .sum(axis=1)
    )

    print(
        f"{name}: "
        f"Fast imbalance = "
        f"{np.max(abs(fast_balance))}, "
        f"Slow imbalance = "
        f"{np.max(abs(slow_balance))}"
    )

    assert np.all(fast_balance == 0)
    assert np.all(slow_balance == 0)

# ==============================================================
# 4. FAST PHYSICAL RC SIMULATION
# ==============================================================

def rc_segment(
    start,
    end,
    r,
    c,
    code,
    initial_voltage
):
    """
    Exact RC propagation for constant R and C.

    The excitation can change phase within the segment.

    State equation:
        v[n+1] = a*v[n] + b[n]

    SciPy lfilter performs the recursion in compiled code.
    """

    a = np.exp(
        -dt / (r*c)
    )

    zp = r / (
        1 + 1j*w0*r*c
    )

    p_now = (
        Ip
        * code[start:end]
        * np.real(
            zp * carrier[start:end]
        )
    )

    p_next = (
        Ip
        * code[start:end]
        * np.real(
            zp * carrier_next[start:end]
        )
    )

    forcing = (
        p_next - a*p_now
    )

    next_states, _ = lfilter(
        [1.0],
        [1.0, -a],
        forcing,
        zi=[a*initial_voltage]
    )

    voltage = np.empty(end-start)

    voltage[0] = initial_voltage

    voltage[1:] = next_states[:-1]

    final_voltage = next_states[-1]

    return voltage, final_voltage


def rc_piecewise(
    code,
    segments,
    initial_voltage
):

    voltage = np.zeros(N)

    state = initial_voltage

    for start, end, r, c in segments:

        if end <= start:
            continue

        values, state = rc_segment(
            start,
            end,
            r,
            c,
            code,
            state
        )

        voltage[start:end] = values

    return voltage

# ==============================================================
# 5. SCENARIO GENERATION
# ==============================================================

def create_scenario(
    scenario,
    transition1=10.0,
    transition2=20.0
):

    rct = np.full(N, Rct)
    cdl = np.full(N, Cdl)

    rs_actual = Rs

    extra_branch = False

    dynamic = np.zeros(
        N, dtype=bool
    )

    i1 = int(
        np.searchsorted(t, transition1)
    )

    i2 = int(
        np.searchsorted(t, transition2)
    )

    segments = [
        (0, N, Rct, Cdl)
    ]

    if scenario in ["S2", "S6"]:

        rct[i1:i2] = 100e3

        segments = [
            (0, i1, Rct, Cdl),
            (i1, i2, 100e3, Cdl),
            (i2, N, Rct, Cdl)
        ]

        dynamic = (
            (
                (t >= transition1)
                & (t < transition1 + 2)
            )
            |
            (
                (t >= transition2)
                & (t < transition2 + 2)
            )
        )

    elif scenario == "S3":

        # Approximate gradual variation using
        # short 10 ms constant-parameter segments.

        segment_size = int(
            0.01 * fs
        )

        segments = [
            (0, i1, Rct, Cdl)
        ]

        for start in range(
            i1, i2, segment_size
        ):

            end = min(
                start + segment_size,
                i2
            )

            midpoint = (
                start + end - 1
            ) / (2*fs)

            fraction = np.clip(
                (midpoint-transition1)
                / (transition2-transition1),
                0,
                1
            )

            resistance = (
                Rct - 100e3*fraction
            )

            rct[start:end] = resistance

            segments.append(
                (
                    start,
                    end,
                    resistance,
                    Cdl
                )
            )

        rct[i2:] = 100e3

        segments.append(
            (i2, N, 100e3, Cdl)
        )

        dynamic = (
            (t >= transition1)
            & (t < transition2)
        )

    if scenario in ["S4", "S6"]:

        rs_actual = 25e3

    if scenario in ["S5", "S6"]:

        extra_branch = True

    return {
        "rct": rct,
        "cdl": cdl,
        "Rs": rs_actual,
        "Extra": extra_branch,
        "Dynamic": dynamic,
        "Segments": segments
    }

# ==============================================================
# 6. PHYSICAL ELECTRODE RESPONSE
# ==============================================================

def physical_response(
    code_name,
    scenario_data
):

    code = code_signals[code_name]

    current = currents[code_name]

    rct = scenario_data["rct"]

    cdl = scenario_data["cdl"]

    rs_actual = scenario_data["Rs"]

    segments = scenario_data["Segments"]

    zp0 = rct[0] / (
        1 + 1j*w0*rct[0]*cdl[0]
    )

    initial_voltage = (
        Ip*code[0]*np.real(zp0)
    )

    v_cap = rc_piecewise(
        code,
        segments,
        initial_voltage
    )

    voltage = (
        rs_actual*current + v_cap
    )

    Z_true = impedance(
        rct,
        cdl,
        rs_actual
    )

    if scenario_data["Extra"]:

        R_extra = 15e3
        C_extra = 50e-9

        Z_extra = R_extra / (
            1 + 1j*w0*R_extra*C_extra
        )

        extra_voltage = rc_piecewise(
            code,
            [
                (
                    0,
                    N,
                    R_extra,
                    C_extra
                )
            ],
            Ip*code[0]*np.real(Z_extra)
        )

        voltage += extra_voltage

        Z_true += Z_extra

    return voltage, Z_true

# ==============================================================
# 7. EEG AND INTERFERENCE GENERATION
# ==============================================================

def create_background(
    rng,
    randomise=False,
    nonstationary=False
):

    if randomise:

        phases = rng.uniform(
            0, 2*np.pi, 5
        )

    else:

        phases = np.array([
            0, 0.4, 0.8, 1.2, 0.6
        ])

    eeg = (
        15e-6*np.sin(
            2*np.pi*2*t + phases[0]
        )
        + 10e-6*np.sin(
            2*np.pi*6*t + phases[1]
        )
        + 20e-6*np.sin(
            2*np.pi*10*t + phases[2]
        )
        + 8e-6*np.sin(
            2*np.pi*22*t + phases[3]
        )
        + 5e-6*np.sin(
            2*np.pi*40*t + phases[4]
        )
    )

    if nonstationary:

        envelope = (
            8e-6
            + 12e-6*np.exp(
                -0.5*((t-8)/0.65)**2
            )
            + 20e-6*np.exp(
                -0.5*((t-17)/0.9)**2
            )
            + 10e-6*np.exp(
                -0.5*((t-25)/0.4)**2
            )
        )

        phase_modulation = (
            0.35*np.sin(
                2*np.pi*0.4*t
            )
        )

        physiological = (
            envelope*np.cos(
                w0*t
                + 0.4
                + phase_modulation
            )
        )

    else:

        physiological = (
            20e-6*np.cos(
                w0*t + 0.4
            )
        )

    if randomise:

        mains_phase = rng.uniform(
            0, 2*np.pi
        )

        near_frequency = rng.uniform(
            32, 42
        )

        near_amplitude = rng.uniform(
            5e-6, 30e-6
        )

        near_phase = rng.uniform(
            0, 2*np.pi
        )

        noise_std = rng.uniform(
            3e-6, 8e-6
        )

    else:

        mains_phase = 0.3

        near_frequency = 35.8

        near_amplitude = 20e-6

        near_phase = 0.7

        noise_std = 5e-6

    mains = (
        50e-6*np.sin(
            2*np.pi*50*t
            + mains_phase
        )
    )

    nearby = (
        near_amplitude*np.cos(
            2*np.pi*near_frequency*t
            + near_phase
        )
    )

    noise = rng.normal(
        0, noise_std, N
    )

    background = (
        eeg
        + physiological
        + mains
        + nearby
        + noise
    )

    return {
        "EEG": eeg + physiological,
        "Physiological": physiological,
        "Background": background,
        "Near_frequency": near_frequency,
        "Near_amplitude": near_amplitude
    }

# ==============================================================
# 8. FAST AND SLOW I/Q ESTIMATION
# ==============================================================

def estimate_windows(
    recording,
    code_name
):

    product = (
        recording
        * references[code_name]
    )

    Z_fast = (
        2*product.reshape(
            -1, fast_samples
        ).sum(axis=1)
        / (Ip*count_fast)
    )

    Z_slow = Z_fast.copy()

    Z_slow[1:] = (
        Z_fast[1:]*count_fast[1:]
        + Z_fast[:-1]*count_fast[:-1]
    ) / (
        count_fast[1:]
        + count_fast[:-1]
    )

    return Z_fast, Z_slow

# ==============================================================
# 9. PERCENTAGE-BASED ADAPTATION
# ==============================================================

def percentage_adaptive(zf, zs):

    za = zs.copy()

    mode = np.zeros(
        len(zf), dtype=bool
    )

    indicator = np.zeros(
        len(zf)
    )

    fast_mode = False

    hold = 0

    return_count = 0

    for k in range(1, len(zf)):

        innovation = (
            zf[k] - zs[k-1]
        )

        d = abs(innovation) / max(
            abs(zs[k-1]),
            EPS
        )

        indicator[k] = d

        if not fast_mode:

            if d > PCT_HIGH:

                fast_mode = True

                hold = MIN_FAST_HOLD

                return_count = 0

        else:

            hold = max(0, hold-1)

            if d < PCT_LOW:

                return_count += 1

            else:

                return_count = 0

            if (
                hold == 0
                and return_count
                >= RETURN_CONFIRM
            ):

                fast_mode = False

        mode[k] = fast_mode

        za[k] = (
            zf[k]
            if fast_mode
            else zs[k]
        )

    return za, mode, indicator

# ==============================================================
# 10. ROBUST NOISE ESTIMATION
# ==============================================================

def robust_complex_scale(values):

    values = np.asarray(values)

    if len(values) < 3:

        return 0.0

    real_centre = np.median(
        values.real
    )

    imag_centre = np.median(
        values.imag
    )

    mad_real = np.median(
        abs(values.real-real_centre)
    )

    mad_imag = np.median(
        abs(values.imag-imag_centre)
    )

    return (
        1.4826
        * np.sqrt(
            mad_real**2
            + mad_imag**2
        )
    )

# ==============================================================
# 11. NOISE-AWARE ADAPTIVE ESTIMATOR
# ==============================================================

def noise_adaptive(zf, zs):

    za = zs.copy()

    mode = np.zeros(
        len(zf), dtype=bool
    )

    indicator = np.zeros(
        len(zf)
    )

    uncertainty = np.zeros(
        len(zf)
    )

    innovations = []

    fast_mode = False

    hold = 0

    return_count = 0

    sigma_floor = (
        0.01*abs(Z_nominal)
    )

    uncertainty[0] = sigma_floor

    for k in range(1, len(zf)):

        innovation = (
            zf[k] - zs[k-1]
        )

        magnitude = abs(
            innovation
        )

        relative_change = (
            magnitude
            / max(abs(zs[k-1]), EPS)
        )

        history = innovations[
            -NOISE_HISTORY:
        ]

        sigma = max(
            robust_complex_scale(
                history
            ),
            sigma_floor
        )

        uncertainty[k] = sigma

        score = magnitude/sigma

        indicator[k] = score

        if k < WARMUP:

            innovations.append(
                innovation
            )

            za[k] = zs[k]

            continue

        if not fast_mode:

            if (
                score > SIGMA_HIGH
                and relative_change
                > MIN_RELATIVE_CHANGE
            ):

                fast_mode = True

                hold = MIN_FAST_HOLD

                return_count = 0

        else:

            hold = max(0, hold-1)

            settling_score = (
                abs(zf[k]-zf[k-1])
                / max(
                    np.sqrt(2)*sigma,
                    EPS
                )
            )

            if settling_score < SIGMA_LOW:

                return_count += 1

            else:

                return_count = 0

            if (
                hold == 0
                and return_count
                >= RETURN_CONFIRM
            ):

                fast_mode = False

        # Bound large innovations so that
        # impedance transitions do not excessively
        # inflate the estimated noise scale.

        limit = SIGMA_HIGH*sigma

        clipped = innovation*min(
            1.0,
            limit/max(magnitude, EPS)
        )

        innovations.append(
            clipped
        )

        mode[k] = fast_mode

        za[k] = (
            zf[k]
            if fast_mode
            else zs[k]
        )

    return (
        za,
        mode,
        indicator,
        uncertainty
    )

# ==============================================================
# 12. PHYSICAL PARAMETER ESTIMATION
# ==============================================================

def estimate_parameters(
    z_est,
    rs_assumed=Rs
):

    zp = z_est-rs_assumed

    if (
        not np.isfinite(zp)
        or abs(zp) < EPS
    ):

        return None

    admittance = 1/zp

    conductance = admittance.real

    capacitance = (
        admittance.imag/w0
    )

    if conductance <= 0:

        return None

    resistance = 1/conductance

    if not (
        10e3 <= resistance <= 2e6
        and 1e-9 <= capacitance <= 200e-9
    ):

        return None

    return resistance, capacitance

# ==============================================================
# 13. OPTIMISED CAUSAL PROBE RECONSTRUCTION
# ==============================================================

def reconstruct_probe(
    z_est,
    code_name,
    rs_assumed=Rs
):

    code = code_signals[
        code_name
    ]

    current = currents[
        code_name
    ]

    r_est = Rct
    c_est = Cdl

    segments = []

    accepted = 0

    attempted = 0

    start = 0

    for k, endpoint in enumerate(
        endpoints
    ):

        # Parameter updates occur only AFTER
        # the corresponding integration window.

        update_sample = int(
            endpoint + 1
        )

        if update_sample >= N:

            break

        segments.append(
            (
                start,
                update_sample,
                r_est,
                c_est
            )
        )

        params = estimate_parameters(
            z_est[k],
            rs_assumed
        )

        attempted += 1

        if params is not None:

            r_est, c_est = params

            accepted += 1

        start = update_sample

    if start < N:

        segments.append(
            (
                start,
                N,
                r_est,
                c_est
            )
        )

    v_cap = rc_piecewise(
        code,
        segments,
        initial_voltage=0.0
    )

    reconstructed = (
        rs_assumed*current
        + v_cap
    )

    acceptance = (
        100*accepted
        / max(attempted, 1)
    )

    return reconstructed, acceptance

# ==============================================================
# 14. PERFORMANCE METRICS
# ==============================================================

def rms(x):

    return np.sqrt(
        np.mean(abs(x)**2)
    )


def complex_nrmse(
    estimate,
    truth,
    mask
):

    if not np.any(mask):

        return np.nan

    numerator = np.mean(
        abs(
            estimate[mask]
            - truth[mask]
        )**2
    )

    denominator = np.mean(
        abs(truth[mask])**2
    )

    return (
        100*np.sqrt(
            numerator
            / max(denominator, EPS)
        )
    )


def tracking_latency(
    estimate,
    truth,
    transition,
    next_transition
):

    relative_error = (
        abs(estimate-truth)
        / np.maximum(
            abs(truth), EPS
        )
    )

    indices = np.where(
        (
            estimate_times
            >= transition
        )
        &
        (
            estimate_times
            < next_transition
        )
    )[0]

    for k in indices:

        if k+1 >= len(estimate):

            break

        if (
            estimate_times[k+1]
            >= next_transition
        ):

            break

        if (
            relative_error[k] <= 0.10
            and relative_error[k+1] <= 0.10
        ):

            return (
                estimate_times[k+1]
                - transition
            )*1000

    return np.nan


def evaluate(
    estimate,
    mode,
    Z_true,
    dynamic,
    probe,
    reconstructed,
    background,
    eeg,
    acceptance
):

    reference = Z_true[
        endpoints
    ]

    eval_start = (
        WARMUP*T_fast
    )

    eval_mask = (
        estimate_times >= eval_start
    )

    dynamic_mask = (
        dynamic[endpoints]
        & eval_mask
    )

    stationary_mask = (
        ~dynamic[endpoints]
        & eval_mask
    )

    sample_mask = (
        t >= eval_start
    )

    residual = (
        probe-reconstructed
    )[sample_mask]

    recovered = (
        probe
        + background
        - reconstructed
    )

    eeg_error = (
        recovered-eeg
    )[sample_mask]

    probe_rms = rms(
        probe[sample_mask]
    )

    residual_rms = rms(
        residual
    )

    magnitude_rmse = rms(
        abs(estimate[eval_mask])
        - abs(reference[eval_mask])
    )/1e3

    phase_rmse = rms(
        np.angle(
            estimate[eval_mask]
            / reference[eval_mask],
            deg=True
        )
    )

    return {
        "NRMSE": complex_nrmse(
            estimate,
            reference,
            eval_mask
        ),

        "Stationary": complex_nrmse(
            estimate,
            reference,
            stationary_mask
        ),

        "Dynamic": complex_nrmse(
            estimate,
            reference,
            dynamic_mask
        ),

        "Magnitude_RMSE_kOhm":
            magnitude_rmse,

        "Phase_RMSE_deg":
            phase_rmse,

        "Residual_uV":
            residual_rms*1e6,

        "Suppression_dB":
            20*np.log10(
                max(probe_rms, EPS)
                / max(residual_rms, EPS)
            ),

        "EEG_RMSE_uV":
            rms(eeg_error)*1e6,

        "Fast_usage":
            100*np.mean(
                mode[eval_mask]
            ),

        "Stationary_fast":
            100*np.mean(
                mode[stationary_mask]
            )
            if np.any(stationary_mask)
            else np.nan,

        "Dynamic_fast":
            100*np.mean(
                mode[dynamic_mask]
            )
            if np.any(dynamic_mask)
            else np.nan,

        "Acceptance":
            acceptance
    }

# ==============================================================
# 15. SINGLE SCENARIO EXECUTION
# ==============================================================

def run_scenario(
    scenario,
    rng,
    randomise=False,
    nonstationary=False,
    transition1=10.0,
    transition2=20.0,
    keep_waveforms=False
):

    scenario_data = create_scenario(
        scenario,
        transition1,
        transition2
    )

    bg = create_background(
        rng,
        randomise,
        nonstationary
    )

    rows = []

    traces = {}

    for code_name in CODES:

        probe, Z_true = physical_response(
            code_name,
            scenario_data
        )

        recording = (
            probe + bg["Background"]
        )

        zf, zs = estimate_windows(
            recording,
            code_name
        )

        zpct, mpct, dpct = (
            percentage_adaptive(
                zf, zs
            )
        )

        zn, mn, dn, sigma = (
            noise_adaptive(
                zf, zs
            )
        )

        estimators = {
            "Fixed": (
                zs,
                np.zeros(
                    len(zs),
                    dtype=bool
                )
            ),

            "Percentage": (
                zpct,
                mpct
            ),

            "Noise-aware": (
                zn,
                mn
            )
        }

        for method, (
            estimate, mode
        ) in estimators.items():

            reconstructed, acceptance = (
                reconstruct_probe(
                    estimate,
                    code_name
                )
            )

            result = evaluate(
                estimate,
                mode,
                Z_true,
                scenario_data["Dynamic"],
                probe,
                reconstructed,
                bg["Background"],
                bg["EEG"],
                acceptance
            )

            if scenario in ["S2", "S6"]:

                result["Down_latency_ms"] = (
                    tracking_latency(
                        estimate,
                        Z_true[endpoints],
                        transition1,
                        transition2
                    )
                )

                result["Up_latency_ms"] = (
                    tracking_latency(
                        estimate,
                        Z_true[endpoints],
                        transition2,
                        N/fs
                    )
                )

            else:

                result["Down_latency_ms"] = (
                    np.nan
                )

                result["Up_latency_ms"] = (
                    np.nan
                )

            result.update({
                "Scenario": scenario,
                "Code": code_name,
                "Method": method,
                "Near_frequency":
                    bg["Near_frequency"]
            })

            rows.append(result)

            if keep_waveforms:

                traces[
                    (code_name, method)
                ] = {
                    "Estimate": estimate,
                    "Mode": mode,
                    "Truth":
                        Z_true[endpoints],
                    "Probe": probe,
                    "Reconstructed":
                        reconstructed,
                    "Recovered":
                        recording-reconstructed,
                    "Background":
                        bg["Background"],
                    "EEG": bg["EEG"],
                    "Indicator": dn,
                    "Uncertainty": sigma
                }

    return rows, traces

# ==============================================================
# 16. NUMERICAL SANITY CHECKS
# ==============================================================

print("\n" + "="*75)
print("NUMERICAL SANITY CHECKS")
print("="*75)

# Compare compiled RC recurrence against
# an explicit sample-by-sample recurrence.

test_length = 4000

test_code = code_signals[
    "EXP06"
]

test_initial = 0.0

v_compiled, _ = rc_segment(
    0,
    test_length,
    Rct,
    Cdl,
    test_code,
    test_initial
)

v_direct = np.zeros(
    test_length
)

state = test_initial

a = np.exp(
    -dt/(Rct*Cdl)
)

zp = Rct / (
    1+1j*w0*Rct*Cdl
)

for n in range(test_length):

    v_direct[n] = state

    p_now = (
        Ip*test_code[n]
        * np.real(zp*carrier[n])
    )

    p_next = (
        Ip*test_code[n]
        * np.real(zp*carrier_next[n])
    )

    state = (
        p_next
        + a*(state-p_now)
    )

solver_error = np.max(
    abs(v_compiled-v_direct)
)

print(
    "Maximum compiled RC solver error: "
    f"{solver_error:.3e} V"
)

assert solver_error < 1e-12

# Verify isolated co-frequency rejection.

cofrequency = (
    20e-6*np.cos(
        w0*t + 0.4
    )
)

for code_name in CODES:

    zf, zs = estimate_windows(
        cofrequency,
        code_name
    )

    fast_error = (
        100*rms(zf)
        / abs(Z_nominal)
    )

    slow_error = (
        100*rms(zs)
        / abs(Z_nominal)
    )

    print(
        f"{code_name}: "
        f"Fast co-frequency error = "
        f"{fast_error:.10f}% | "
        f"Slow error = "
        f"{slow_error:.10f}%"
    )

    assert fast_error < 1e-8
    assert slow_error < 1e-8

# Clean stationary electrode control.

for code_name in CODES:

    clean_probe, clean_truth = (
        physical_response(
            code_name,
            create_scenario("S1")
        )
    )

    zf, zs = estimate_windows(
        clean_probe,
        code_name
    )

    mask = (
        estimate_times
        >= WARMUP*T_fast
    )

    clean_error = complex_nrmse(
        zs,
        clean_truth[endpoints],
        mask
    )

    print(
        f"{code_name}: "
        f"Clean stationary NRMSE = "
        f"{clean_error:.6f}%"
    )

print("Numerical sanity checks passed.")

# ==============================================================
# 17. DETERMINISTIC ROBUSTNESS VALIDATION
# ==============================================================

print("\n" + "="*75)
print("DETERMINISTIC ROBUSTNESS VALIDATION")
print("="*75)

all_rows = []

all_traces = {}

for scenario in SCENARIOS:

    rng = np.random.default_rng(
        SEED
    )

    rows, traces = run_scenario(
        scenario,
        rng,
        keep_waveforms=True
    )

    all_rows.extend(rows)

    all_traces[scenario] = traces

    print(
        f"\n{scenario}: "
        f"{SCENARIO_NAMES[scenario]}"
    )

    print("-"*75)

    for row in rows:

        print(
            f"{row['Code']:6s} | "
            f"{row['Method']:12s} | "
            f"NRMSE: "
            f"{row['NRMSE']:7.3f}% | "
            f"Residual: "
            f"{row['Residual_uV']:7.3f} uV | "
            f"Fast: "
            f"{row['Fast_usage']:6.2f}%"
        )

df = pd.DataFrame(
    all_rows
)

df.to_csv(
    OUT/"EXP11_Deterministic_Results.csv",
    index=False
)

# ==============================================================
# 18. OPTIMISED FREQUENCY SENSITIVITY
# ==============================================================

print("\n" + "="*75)
print("FREQUENCY SENSITIVITY ANALYSIS")
print("="*75)

frequency_sweep = np.linspace(
    25, 50, 251
)

response_results = {}

# A shorter recording is sufficient for
# the deterministic window sensitivity test.

N_freq = 12*slow_samples

t_freq = t[:N_freq]

counts_freq = count_fast[
    :N_freq//fast_samples
]


def frequency_estimate(
    signal,
    reference
):

    product = signal*reference

    zf = (
        2*product.reshape(
            -1, fast_samples
        ).sum(axis=1)
        / (Ip*counts_freq)
    )

    zs = (
        zf[1:]
        + zf[:-1]
    )/2

    return zf, zs


def worst_phase(a, b):

    gram = np.array([
        [
            np.mean(abs(a)**2),
            np.mean(
                np.real(
                    a*np.conj(b)
                )
            )
        ],
        [
            np.mean(
                np.real(
                    a*np.conj(b)
                )
            ),
            np.mean(abs(b)**2)
        ]
    ])

    maximum = np.max(
        np.linalg.eigvalsh(gram)
    )

    return (
        100*np.sqrt(
            max(maximum, 0)
        )
        / abs(Z_nominal)
    )


for code_name in CODES:

    reference = references[
        code_name
    ][:N_freq]

    fast_errors = []

    slow_errors = []

    for frequency in frequency_sweep:

        phase = (
            2*np.pi*frequency*t_freq
        )

        zfc, zsc = frequency_estimate(
            20e-6*np.cos(phase),
            reference
        )

        zfs, zss = frequency_estimate(
            20e-6*np.sin(phase),
            reference
        )

        fast_errors.append(
            worst_phase(zfc, zfs)
        )

        slow_errors.append(
            worst_phase(zsc, zss)
        )

    response_results[code_name] = {
        "Fast": np.array(
            fast_errors
        ),
        "Slow": np.array(
            slow_errors
        )
    }

    idx37 = np.argmin(
        abs(frequency_sweep-f0)
    )

    print(f"\n{code_name}")

    print(
        f"Fast worst-case sensitivity: "
        f"{max(fast_errors):.4f}%"
    )

    print(
        f"Slow worst-case sensitivity: "
        f"{max(slow_errors):.4f}%"
    )

    print(
        f"Fast 37 Hz error: "
        f"{fast_errors[idx37]:.10f}%"
    )

    print(
        f"Slow 37 Hz error: "
        f"{slow_errors[idx37]:.10f}%"
    )

# Export frequency data.

frequency_df = pd.DataFrame({
    "Frequency_Hz": frequency_sweep,

    "EXP06_Fast":
        response_results["EXP06"]["Fast"],

    "EXP06_Slow":
        response_results["EXP06"]["Slow"],

    "EXP09_Fast":
        response_results["EXP09"]["Fast"],

    "EXP09_Slow":
        response_results["EXP09"]["Slow"]
})

frequency_df.to_csv(
    OUT/"EXP11_Frequency_Sensitivity.csv",
    index=False
)

# ==============================================================
# 19. NONSTATIONARY PHYSIOLOGICAL PRESERVATION
# ==============================================================

print("\n" + "="*75)
print("NONSTATIONARY PHYSIOLOGICAL PRESERVATION")
print("="*75)

rng = np.random.default_rng(
    SEED+500
)

bg = create_background(
    rng,
    nonstationary=True
)

phys = bg["Physiological"]

preservation_rows = []

preservation_traces = {}

for code_name in CODES:

    probe, _ = physical_response(
        code_name,
        create_scenario("S1")
    )

    x_with = (
        probe + bg["Background"]
    )

    x_without = (
        x_with-phys
    )

    zf1, zs1 = estimate_windows(
        x_with,
        code_name
    )

    zf0, zs0 = estimate_windows(
        x_without,
        code_name
    )

    zp1, _, _ = percentage_adaptive(
        zf1, zs1
    )

    zp0, _, _ = percentage_adaptive(
        zf0, zs0
    )

    zn1, _, _, _ = noise_adaptive(
        zf1, zs1
    )

    zn0, _, _, _ = noise_adaptive(
        zf0, zs0
    )

    methods = {
        "Fixed": (zs1, zs0),
        "Percentage": (zp1, zp0),
        "Noise-aware": (zn1, zn0)
    }

    for method, (
        z1, z0
    ) in methods.items():

        rec1, _ = reconstruct_probe(
            z1,
            code_name
        )

        rec0, _ = reconstruct_probe(
            z0,
            code_name
        )

        # Paired physiological contribution.

        recovered_phys = (
            (x_with-rec1)
            - (x_without-rec0)
        )

        mask = (
            t >= WARMUP*T_fast
        )

        p = phys[mask]

        q = recovered_phys[mask]

        retention = (
            100*rms(q)
            / max(rms(p), EPS)
        )

        waveform_nrmse = (
            100*rms(q-p)
            / max(rms(p), EPS)
        )

        correlation = np.corrcoef(
            p, q
        )[0, 1]

        preservation_rows.append({
            "Code": code_name,

            "Method": method,

            "RMS_retention_percent":
                retention,

            "Waveform_NRMSE_percent":
                waveform_nrmse,

            "Correlation":
                correlation
        })

        preservation_traces[
            (code_name, method)
        ] = recovered_phys

        print(
            f"{code_name:6s} | "
            f"{method:12s} | "
            f"Retention: "
            f"{retention:8.3f}% | "
            f"Waveform error: "
            f"{waveform_nrmse:7.3f}% | "
            f"Correlation: "
            f"{correlation:.6f}"
        )

df_preservation = pd.DataFrame(
    preservation_rows
)

df_preservation.to_csv(
    OUT/"EXP11_Physiological_Preservation.csv",
    index=False
)

# ==============================================================
# 20. INDEPENDENT MONTE CARLO VALIDATION
# ==============================================================

print("\n" + "="*75)
print("INDEPENDENT PAIRED MONTE CARLO VALIDATION")
print("="*75)

rng_mc = np.random.default_rng(
    SEED+10000
)

mc_rows = []

mc_start = perf_counter()

for trial in range(N_MC):

    trial_seed = int(
        rng_mc.integers(
            0, 2**32-1
        )
    )

    transition1 = rng_mc.uniform(
        7.0, 12.0
    )

    transition2 = rng_mc.uniform(
        18.0, 23.0
    )

    for scenario in ["S2", "S6"]:

        trial_rng = (
            np.random.default_rng(
                trial_seed
            )
        )

        rows, _ = run_scenario(
            scenario,
            trial_rng,
            randomise=True,
            nonstationary=True,
            transition1=transition1,
            transition2=transition2,
            keep_waveforms=False
        )

        for row in rows:

            row["Trial"] = trial

            row["Transition1"] = (
                transition1
            )

            row["Transition2"] = (
                transition2
            )

            mc_rows.append(row)

    if (
        trial == 0
        or (trial+1)%5 == 0
        or trial+1 == N_MC
    ):

        elapsed = (
            perf_counter()-mc_start
        )

        estimated_remaining = (
            elapsed/(trial+1)
            * (N_MC-trial-1)
        )

        print(
            f"Completed "
            f"{trial+1}/{N_MC} trials | "
            f"Elapsed: "
            f"{elapsed:.1f} s | "
            f"Estimated remaining: "
            f"{estimated_remaining:.1f} s",
            flush=True
        )

    # Save intermediate results in case
    # execution is interrupted.

    if (trial+1)%10 == 0:

        pd.DataFrame(
            mc_rows
        ).to_csv(
            OUT/"EXP11_MC_Checkpoint.csv",
            index=False
        )

df_mc = pd.DataFrame(
    mc_rows
)

df_mc.to_csv(
    OUT/"EXP11_Monte_Carlo_Results.csv",
    index=False
)

# ==============================================================
# 21. PAIRED BOOTSTRAP STATISTICS
# ==============================================================

rng_boot = np.random.default_rng(
    SEED+20000
)


def paired_statistics(
    baseline,
    proposed
):

    baseline = np.asarray(
        baseline
    )

    proposed = np.asarray(
        proposed
    )

    mask = (
        np.isfinite(baseline)
        & np.isfinite(proposed)
    )

    baseline = baseline[mask]

    proposed = proposed[mask]

    difference = (
        baseline-proposed
    )

    if len(difference) == 0:

        return None

    indices = rng_boot.integers(
        0,
        len(difference),
        size=(
            N_BOOTSTRAP,
            len(difference)
        )
    )

    bootstrap_means = (
        difference[indices]
        .mean(axis=1)
    )

    ci = np.percentile(
        bootstrap_means,
        [2.5, 97.5]
    )

    baseline_mean = np.mean(
        baseline
    )

    proposed_mean = np.mean(
        proposed
    )

    reduction = (
        100*(
            1-proposed_mean/baseline_mean
        )
        if abs(baseline_mean) > EPS
        else np.nan
    )

    return {
        "Valid_trials":
            len(difference),

        "Baseline_mean":
            baseline_mean,

        "Proposed_mean":
            proposed_mean,

        "Mean_improvement":
            np.mean(difference),

        "Reduction_percent":
            reduction,

        "Trials_favouring_proposed":
            100*np.mean(difference > 0),

        "CI_lower":
            ci[0],

        "CI_upper":
            ci[1]
    }

# ==============================================================
# 22. ADAPTIVE ESTIMATOR COMPARISON
# ==============================================================

print("\n" + "="*75)
print("PAIRED STATISTICAL COMPARISON")
print("="*75)

summary_rows = []

for scenario in ["S2", "S6"]:

    for code_name in CODES:

        subset = df_mc[
            (
                df_mc["Scenario"]
                == scenario
            )
            &
            (
                df_mc["Code"]
                == code_name
            )
        ]

        proposed = subset[
            subset["Method"]
            == "Noise-aware"
        ].set_index("Trial")

        for baseline_method in [
            "Fixed",
            "Percentage"
        ]:

            baseline = subset[
                subset["Method"]
                == baseline_method
            ].set_index("Trial")

            paired = baseline.join(
                proposed,
                lsuffix="_base",
                rsuffix="_new",
                how="inner"
            )

            print(
                f"\n{scenario} | "
                f"{code_name} | "
                f"{baseline_method} "
                f"vs Noise-aware"
            )

            print("-"*65)

            for metric in [
                "NRMSE",
                "Stationary",
                "Dynamic",
                "Residual_uV",
                "Stationary_fast"
            ]:

                stats = paired_statistics(
                    paired[
                        metric+"_base"
                    ],
                    paired[
                        metric+"_new"
                    ]
                )

                if stats is None:

                    continue

                stats.update({
                    "Scenario":
                        scenario,

                    "Code":
                        code_name,

                    "Baseline":
                        baseline_method,

                    "Metric":
                        metric
                })

                summary_rows.append(
                    stats
                )

                print(
                    f"{metric:17s} | "
                    f"Base: "
                    f"{stats['Baseline_mean']:8.4f} | "
                    f"New: "
                    f"{stats['Proposed_mean']:8.4f} | "
                    f"Reduction: "
                    f"{stats['Reduction_percent']:7.2f}%"
                )

                print(
                    "  95% paired CI: "
                    f"[{stats['CI_lower']:.4f}, "
                    f"{stats['CI_upper']:.4f}]"
                )

                print(
                    "  Trials favouring proposed: "
                    f"{stats['Trials_favouring_proposed']:.2f}%"
                )

df_summary = pd.DataFrame(
    summary_rows
)

df_summary.to_csv(
    OUT/"EXP11_Statistical_Summary.csv",
    index=False
)

# ==============================================================
# 23. CROSS-CODE COMPARISON
# ==============================================================

print("\n" + "="*75)
print("EXP06 VS EXP09 CODE COMPARISON")
print("="*75)

cross_rows = []

for scenario in ["S2", "S6"]:

    for method in METHODS:

        subset = df_mc[
            (
                df_mc["Scenario"]
                == scenario
            )
            &
            (
                df_mc["Method"]
                == method
            )
        ]

        a = subset[
            subset["Code"]
            == "EXP06"
        ].set_index("Trial")

        b = subset[
            subset["Code"]
            == "EXP09"
        ].set_index("Trial")

        paired = a.join(
            b,
            lsuffix="_06",
            rsuffix="_09",
            how="inner"
        )

        for metric in [
            "NRMSE",
            "Dynamic",
            "Residual_uV"
        ]:

            stats = paired_statistics(
                paired[
                    metric+"_06"
                ],
                paired[
                    metric+"_09"
                ]
            )

            if stats is None:

                continue

            stats.update({
                "Scenario":
                    scenario,

                "Method":
                    method,

                "Metric":
                    metric
            })

            cross_rows.append(
                stats
            )

            print(
                f"{scenario} | "
                f"{method:12s} | "
                f"{metric:12s} | "
                f"EXP06: "
                f"{stats['Baseline_mean']:.4f} | "
                f"EXP09: "
                f"{stats['Proposed_mean']:.4f}"
            )

df_cross = pd.DataFrame(
    cross_rows
)

df_cross.to_csv(
    OUT/"EXP11_Cross_Code_Comparison.csv",
    index=False
)

# ==============================================================
# 24. TRACKING LATENCY AND SUCCESS RATE
# ==============================================================

print("\n" + "="*75)
print("TRACKING LATENCY AND SUCCESS RATE")
print("="*75)

latency_rows = []

for scenario in ["S2", "S6"]:

    for code_name in CODES:

        for method in METHODS:

            subset = df_mc[
                (
                    df_mc["Scenario"]
                    == scenario
                )
                &
                (
                    df_mc["Code"]
                    == code_name
                )
                &
                (
                    df_mc["Method"]
                    == method
                )
            ]

            down = subset[
                "Down_latency_ms"
            ].to_numpy()

            up = subset[
                "Up_latency_ms"
            ].to_numpy()

            valid_down = down[
                np.isfinite(down)
            ]

            valid_up = up[
                np.isfinite(up)
            ]

            down_success = (
                100*len(valid_down)
                / len(down)
            )

            up_success = (
                100*len(valid_up)
                / len(up)
            )

            down_median = (
                np.median(valid_down)
                if len(valid_down)
                else np.nan
            )

            up_median = (
                np.median(valid_up)
                if len(valid_up)
                else np.nan
            )

            latency_rows.append({
                "Scenario":
                    scenario,

                "Code":
                    code_name,

                "Method":
                    method,

                "Down_success_percent":
                    down_success,

                "Up_success_percent":
                    up_success,

                "Down_median_ms":
                    down_median,

                "Up_median_ms":
                    up_median
            })

            print(
                f"{scenario} | "
                f"{code_name} | "
                f"{method:12s} | "
                f"Down: "
                f"{down_median:.1f} ms "
                f"({down_success:.1f}%) | "
                f"Up: "
                f"{up_median:.1f} ms "
                f"({up_success:.1f}%)"
            )

df_latency = pd.DataFrame(
    latency_rows
)

df_latency.to_csv(
    OUT/"EXP11_Tracking_Latency.csv",
    index=False
)

# ==============================================================
# 25. FIGURE EXPORT FUNCTION
# ==============================================================

def save_figure(
    fig,
    filename
):

    fig.tight_layout()

    fig.savefig(
        OUT/f"{filename}.pdf",
        bbox_inches="tight"
    )

    fig.savefig(
        OUT/f"{filename}.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.show()

    plt.close(fig)


architectures = [
    (code_name, method)
    for code_name in CODES
    for method in METHODS
]

labels = [
    "06 Fixed",
    "06 Pct",
    "06 Noise",
    "09 Fixed",
    "09 Pct",
    "09 Noise"
]

# ==============================================================
# 26. FIGURE 1: FREQUENCY SENSITIVITY
# ==============================================================

fig, ax = plt.subplots(
    1, 2,
    figsize=(12, 4.5)
)

for code_name in CODES:

    ax[0].plot(
        frequency_sweep,
        response_results[
            code_name
        ]["Fast"],
        label=code_name
    )

    ax[1].plot(
        frequency_sweep,
        response_results[
            code_name
        ]["Slow"],
        label=code_name
    )

ax[0].set_title(
    "(a) Fast-window interference sensitivity"
)

ax[1].set_title(
    "(b) Slow-window interference sensitivity"
)

for axis in ax:

    axis.axvline(
        37,
        linestyle="--",
        alpha=0.6,
        label="Probe frequency"
    )

    axis.axvline(
        35.8,
        linestyle=":",
        alpha=0.7,
        label="Nearby interference"
    )

    axis.set_xlabel(
        "Interference frequency (Hz)"
    )

    axis.set_ylabel(
        "Worst-phase complex error (%)"
    )

    axis.grid(alpha=0.25)

    axis.legend()

save_figure(
    fig,
    "EXP11_Frequency_Sensitivity"
)

# ==============================================================
# 27. FIGURE 2: DETERMINISTIC ROBUSTNESS
# ==============================================================

fig, ax = plt.subplots(
    2, 3,
    figsize=(15, 8)
)

metrics = [
    (
        "NRMSE",
        "Complex NRMSE (%)",
        "(a) Impedance estimation"
    ),
    (
        "Residual_uV",
        "Residual probe RMS (uV)",
        "(b) Residual contamination"
    ),
    (
        "Suppression_dB",
        "Suppression (dB)",
        "(c) Probe suppression"
    ),
    (
        "Stationary_fast",
        "Fast-mode usage (%)",
        "(d) Stationary fast-mode usage"
    ),
    (
        "Dynamic",
        "Dynamic NRMSE (%)",
        "(e) Dynamic tracking"
    ),
    (
        "EEG_RMSE_uV",
        "EEG RMSE (uV)",
        "(f) EEG reconstruction error"
    )
]

xpos = np.arange(
    len(SCENARIOS)
)

width = 0.13

for axis, (
    metric,
    ylabel,
    title
) in zip(
    ax.flat,
    metrics
):

    for i, (
        code_name,
        method
    ) in enumerate(
        architectures
    ):

        values = df[
            (
                df["Code"]
                == code_name
            )
            &
            (
                df["Method"]
                == method
            )
        ].set_index(
            "Scenario"
        ).reindex(
            SCENARIOS
        )[metric]

        axis.bar(
            xpos+(i-2.5)*width,
            values,
            width,
            label=labels[i]
        )

    axis.set_xticks(xpos)

    axis.set_xticklabels(
        SCENARIOS
    )

    axis.set_ylabel(ylabel)

    axis.set_title(title)

    axis.grid(
        axis="y",
        alpha=0.25
    )

ax[0, 0].legend(
    fontsize=7
)

save_figure(
    fig,
    "EXP11_Deterministic_Robustness"
)

# ==============================================================
# 28. FIGURE 3: DYNAMIC TRACKING
# ==============================================================

fig, ax = plt.subplots(
    2, 2,
    figsize=(13, 8)
)

for col, code_name in enumerate(
    CODES
):

    traces = all_traces["S2"]

    reference = traces[
        (code_name, "Fixed")
    ]

    truth = reference["Truth"]

    ax[0, col].step(
        estimate_times,
        abs(truth)/1e3,
        where="post",
        linestyle="--",
        color="black",
        label="Ground truth"
    )

    ax[1, col].step(
        estimate_times,
        np.angle(
            truth,
            deg=True
        ),
        where="post",
        linestyle="--",
        color="black",
        label="Ground truth"
    )

    for method in METHODS:

        trace = traces[
            (code_name, method)
        ]

        estimate = trace[
            "Estimate"
        ]

        ax[0, col].step(
            estimate_times,
            abs(estimate)/1e3,
            where="post",
            label=method
        )

        ax[1, col].step(
            estimate_times,
            np.angle(
                estimate,
                deg=True
            ),
            where="post",
            label=method
        )

    ax[0, col].set_title(
        f"{code_name}: Impedance magnitude"
    )

    ax[1, col].set_title(
        f"{code_name}: Impedance phase"
    )

    ax[0, col].set_ylabel(
        "Magnitude (kOhm)"
    )

    ax[1, col].set_ylabel(
        "Phase (degrees)"
    )

for axis in ax.flat:

    axis.axvline(
        10,
        linestyle=":",
        alpha=0.6
    )

    axis.axvline(
        20,
        linestyle=":",
        alpha=0.6
    )

    axis.set_xlim(5, 28)

    axis.set_xlabel("Time (s)")

    axis.grid(alpha=0.25)

    axis.legend()

save_figure(
    fig,
    "EXP11_Dynamic_Tracking"
)

# ==============================================================
# 29. FIGURE 4: NOISE-AWARE SWITCHING
# ==============================================================

fig, ax = plt.subplots(
    2, 2,
    figsize=(13, 7)
)

for col, code_name in enumerate(
    CODES
):

    trace = all_traces["S2"][
        (code_name, "Noise-aware")
    ]

    score = trace[
        "Indicator"
    ]

    sigma = trace[
        "Uncertainty"
    ]

    mode = trace[
        "Mode"
    ]

    ax[0, col].plot(
        estimate_times,
        score,
        label="Normalised innovation"
    )

    ax[0, col].axhline(
        SIGMA_HIGH,
        linestyle="--",
        label="Entry threshold"
    )

    ax[0, col].fill_between(
        estimate_times,
        0,
        np.maximum(
            score,
            SIGMA_HIGH
        ),
        where=mode,
        step="post",
        alpha=0.15,
        label="Fast mode"
    )

    ax[0, col].set_title(
        f"{code_name}: Change detection"
    )

    ax[0, col].set_ylabel(
        "Normalised innovation"
    )

    ax[1, col].plot(
        estimate_times,
        sigma/1e3,
        label="Estimated uncertainty"
    )

    ax[1, col].set_title(
        f"{code_name}: Causal uncertainty"
    )

    ax[1, col].set_ylabel(
        "Uncertainty (kOhm)"
    )

for axis in ax.flat:

    axis.axvline(
        10,
        linestyle=":",
        alpha=0.5
    )

    axis.axvline(
        20,
        linestyle=":",
        alpha=0.5
    )

    axis.set_xlabel("Time (s)")

    axis.grid(alpha=0.25)

    axis.legend()

save_figure(
    fig,
    "EXP11_Noise_Adaptive_Switching"
)

# ==============================================================
# 30. FIGURE 5: PHYSIOLOGICAL PRESERVATION
# ==============================================================

fig, ax = plt.subplots(
    2, 2,
    figsize=(13, 8)
)

for col, code_name in enumerate(
    CODES
):

    recovered = preservation_traces[
        (code_name, "Noise-aware")
    ]

    ax[0, col].plot(
        t,
        phys*1e6,
        linestyle="--",
        color="black",
        label="True physiological signal"
    )

    ax[0, col].plot(
        t,
        recovered*1e6,
        alpha=0.8,
        label="Recovered signal"
    )

    ax[0, col].set_xlim(
        16, 18
    )

    ax[0, col].set_title(
        f"{code_name}: Physiological burst"
    )

    ax[0, col].set_xlabel(
        "Time (s)"
    )

    ax[0, col].set_ylabel(
        "Voltage (uV)"
    )

    mask = (
        t >= WARMUP*T_fast
    )

    frequencies, p_true = welch(
        phys[mask]*1e6,
        fs,
        nperseg=7400
    )

    _, p_recovered = welch(
        recovered[mask]*1e6,
        fs,
        nperseg=7400
    )

    ax[1, col].plot(
        frequencies,
        10*np.log10(
            p_true+1e-15
        ),
        linestyle="--",
        label="True spectrum"
    )

    ax[1, col].plot(
        frequencies,
        10*np.log10(
            p_recovered+1e-15
        ),
        label="Recovered spectrum"
    )

    ax[1, col].set_xlim(
        30, 44
    )

    ax[1, col].set_title(
        f"{code_name}: Spectral preservation"
    )

    ax[1, col].set_xlabel(
        "Frequency (Hz)"
    )

    ax[1, col].set_ylabel(
        "PSD (dB re 1 uV^2/Hz)"
    )

for axis in ax.flat:

    axis.grid(alpha=0.25)

    axis.legend()

save_figure(
    fig,
    "EXP11_Physiological_Preservation"
)

# ==============================================================
# 31. FIGURE 6: MONTE CARLO DISTRIBUTIONS
# ==============================================================

fig, ax = plt.subplots(
    2, 3,
    figsize=(16, 9)
)

mc_metrics = [
    (
        "NRMSE",
        "Overall NRMSE (%)"
    ),
    (
        "Dynamic",
        "Dynamic NRMSE (%)"
    ),
    (
        "Residual_uV",
        "Residual probe RMS (uV)"
    )
]

for row, scenario in enumerate(
    ["S2", "S6"]
):

    subset = df_mc[
        df_mc["Scenario"]
        == scenario
    ]

    for col, (
        metric,
        ylabel
    ) in enumerate(
        mc_metrics
    ):

        values = []

        for code_name, method in (
            architectures
        ):

            selected = subset[
                (
                    subset["Code"]
                    == code_name
                )
                &
                (
                    subset["Method"]
                    == method
                )
            ][metric].dropna()

            values.append(
                selected.to_numpy()
            )

        axis = ax[row, col]

        axis.boxplot(
            values
        )

        axis.set_xticks(
            np.arange(1, 7)
        )

        axis.set_xticklabels(
            labels,
            rotation=25
        )

        axis.set_title(
            f"{scenario}: {metric}"
        )

        axis.set_ylabel(
            ylabel
        )

        axis.grid(
            axis="y",
            alpha=0.25
        )

save_figure(
    fig,
    "EXP11_Monte_Carlo"
)

# ==============================================================
# 32. FIGURE 7: PAIRED MONTE CARLO COMPARISON
# ==============================================================

fig, ax = plt.subplots(
    2, 2,
    figsize=(11, 9)
)

for row, scenario in enumerate(
    ["S2", "S6"]
):

    for col, code_name in enumerate(
        CODES
    ):

        subset = df_mc[
            (
                df_mc["Scenario"]
                == scenario
            )
            &
            (
                df_mc["Code"]
                == code_name
            )
        ]

        fixed = subset[
            subset["Method"]
            == "Fixed"
        ].set_index("Trial")

        adaptive = subset[
            subset["Method"]
            == "Noise-aware"
        ].set_index("Trial")

        paired = fixed.join(
            adaptive,
            lsuffix="_fixed",
            rsuffix="_adaptive",
            how="inner"
        )

        a = paired[
            "NRMSE_fixed"
        ]

        b = paired[
            "NRMSE_adaptive"
        ]

        upper = max(
            a.max(),
            b.max()
        )*1.05

        axis = ax[row, col]

        axis.scatter(
            a,
            b,
            alpha=0.65,
            s=22
        )

        axis.plot(
            [0, upper],
            [0, upper],
            "--",
            color="black",
            label="Equal performance"
        )

        axis.set_xlim(
            0, upper
        )

        axis.set_ylim(
            0, upper
        )

        axis.set_xlabel(
            "Fixed estimator NRMSE (%)"
        )

        axis.set_ylabel(
            "Noise-aware NRMSE (%)"
        )

        axis.set_title(
            f"{scenario}: {code_name}"
        )

        axis.grid(alpha=0.25)

        axis.legend()

save_figure(
    fig,
    "EXP11_Paired_Validation"
)

# ==============================================================
# 33. FIGURE 8: PHYSIOLOGICAL PRESERVATION METRICS
# ==============================================================

fig, ax = plt.subplots(
    1, 3,
    figsize=(14, 4.5)
)

preservation_metrics = [
    (
        "RMS_retention_percent",
        "RMS retention (%)",
        "(a) Physiological retention"
    ),
    (
        "Waveform_NRMSE_percent",
        "Waveform NRMSE (%)",
        "(b) Physiological distortion"
    ),
    (
        "Correlation",
        "Correlation coefficient",
        "(c) Waveform similarity"
    )
]

for axis, (
    metric,
    ylabel,
    title
) in zip(
    ax,
    preservation_metrics
):

    values = []

    for code_name, method in (
        architectures
    ):

        selected = df_preservation[
            (
                df_preservation["Code"]
                == code_name
            )
            &
            (
                df_preservation["Method"]
                == method
            )
        ][metric].iloc[0]

        values.append(
            selected
        )

    axis.bar(
        np.arange(6),
        values
    )

    axis.set_xticks(
        np.arange(6)
    )

    axis.set_xticklabels(
        labels,
        rotation=30
    )

    axis.set_ylabel(
        ylabel
    )

    axis.set_title(
        title
    )

    axis.grid(
        axis="y",
        alpha=0.25
    )

ax[0].axhline(
    100,
    linestyle="--",
    color="black",
    alpha=0.6
)

ax[2].set_ylim(
    0, 1.05
)

save_figure(
    fig,
    "EXP11_Preservation_Metrics"
)

# ==============================================================
# 34. FINAL ARCHITECTURE SUMMARY
# ==============================================================

print("\n" + "="*75)
print("FINAL ARCHITECTURE COMPARISON")
print("="*75)

final_summary = df_mc.groupby(
    ["Code", "Method"]
)[[
    "NRMSE",
    "Stationary",
    "Dynamic",
    "Magnitude_RMSE_kOhm",
    "Phase_RMSE_deg",
    "Residual_uV",
    "Suppression_dB",
    "Stationary_fast",
    "Dynamic_fast",
    "Acceptance"
]].mean()

print(
    final_summary.round(4)
    .to_string()
)

final_summary.to_csv(
    OUT/"EXP11_Final_Architecture_Summary.csv"
)

# ==============================================================
# 35. BEST PERFORMING CONFIGURATIONS
# ==============================================================

print("\n" + "="*75)
print("BEST PERFORMING CONFIGURATIONS")
print("="*75)

for metric in [
    "NRMSE",
    "Stationary",
    "Dynamic",
    "Residual_uV"
]:

    winner = final_summary[
        metric
    ].idxmin()

    value = final_summary.loc[
        winner,
        metric
    ]

    print(
        f"Lowest {metric}: "
        f"{winner[0]} "
        f"{winner[1]} | "
        f"{value:.4f}"
    )

winner = final_summary[
    "Suppression_dB"
].idxmax()

print(
    "Highest probe suppression: "
    f"{winner[0]} {winner[1]} | "
    f"{final_summary.loc[winner, 'Suppression_dB']:.4f} dB"
)

print("\n" + "="*75)
print("NONSTATIONARY PHYSIOLOGICAL SUMMARY")
print("="*75)

print(
    df_preservation.round(4)
    .to_string(index=False)
)

print("\n" + "="*75)
print("TRACKING LATENCY SUMMARY")
print("="*75)

print(
    df_latency.round(4)
    .to_string(index=False)
)

# ==============================================================
# 36. COMPLETION
# ==============================================================

total_time = (
    perf_counter()-START_TIME
)

print("\n" + "="*75)
print("EXP11 SIMULATION COMPLETED SUCCESSFULLY")
print("="*75)

print(
    f"Total execution time: "
    f"{total_time:.2f} seconds"
)

print(
    f"Completed Monte Carlo trials: "
    f"{N_MC}"
)

print(
    f"Monte Carlo architecture evaluations: "
    f"{len(df_mc)}"
)

print(
    f"Results directory: "
    f"{OUT.resolve()}"
)

print("\nGenerated files:")

for file in sorted(
    OUT.iterdir()
):

    print(file.name)
