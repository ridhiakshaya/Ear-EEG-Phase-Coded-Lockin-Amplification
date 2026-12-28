"""# EXP10: Integrated architecture and robustness validation

Simulation-only analysis using synthetic EEG and a simplified Randles-type circuit. No patient data or hardware/clinical validation. Original research code provided by Akshaya Ridhi; packaging changes are described in CHANGELOG.md."""


# %% Integrated architecture

# ============================================================
# EXP10: INTEGRATED ARCHITECTURE AND ROBUSTNESS VALIDATION
#
# Ear-EEG Electrode-Tissue Impedance Monitoring
#
# Integration of:
# EXP06 - Phase-coded lock-in
# EXP07 - Adaptive dual-timescale estimation
# EXP08 - Physical RC probe subtraction
# EXP09 - Optimised balanced phase coding
# ============================================================

import numpy as np
import matplotlib.pyplot as plt

from scipy.signal import welch, iirnotch, filtfilt

# ============================================================
# 1. GLOBAL SIMULATION PARAMETERS
# ============================================================

SEED = 101026

fs = 3700

f0 = 37.0

w0 = 2*np.pi*f0

Ip = 1e-9

Rs_nominal = 10e3

Rct_nominal = 200e3

Cdl_nominal = 20e-9

samples_per_cycle = 100

cycles_per_chip = 10

chip_samples = (
    cycles_per_chip*samples_per_cycle
)

guard_samples = samples_per_cycle

baseline_pattern = np.array(
    [1, -1, 1, -1]
)

optimised_pattern = np.array(
    [1, -1, -1, 1]
)

block_samples = 4*chip_samples

pair_samples = 2*chip_samples

n_blocks = 30

N = n_blocks*block_samples

n_pairs = N//pair_samples

t = np.arange(N)/fs

dt = 1/fs

T_fast = pair_samples/fs

T_slow = block_samples/fs

carrier = np.exp(1j*w0*t)

cos_carrier = np.real(carrier)

# Guard intervals are identical for all estimators.

valid = (
    np.arange(N) % chip_samples
    >= guard_samples
)

code_baseline = np.tile(
    np.repeat(
        baseline_pattern,
        chip_samples
    ),
    n_blocks
)

code_optimised = np.tile(
    np.repeat(
        optimised_pattern,
        chip_samples
    ),
    n_blocks
)

code_conventional = np.ones(N)

# Time associated with each completed pair.

update_times = (
    np.arange(1, n_pairs+1)
    * pair_samples/fs
)

endpoint_indices = (
    np.arange(1, n_pairs+1)
    * pair_samples-1
)

# Exclude startup and initial estimator filling.

evaluation_start = 3*T_slow

evaluation_mask = (
    t >= evaluation_start
)

evaluation_updates = (
    update_times >= evaluation_start
)

# Preliminary adaptive thresholds.

HIGH_THRESHOLD = 0.12

LOW_THRESHOLD = 0.06

MIN_FAST_HOLD = 2

STABLE_UPDATES_REQUIRED = 2

# Parameter acceptance bounds.

R_MIN = 1e3
R_MAX = 10e6

C_MIN = 0.1e-9
C_MAX = 1e-6

# ============================================================
# 2. NOMINAL IMPEDANCE
# ============================================================

Z_nominal = (
    Rs_nominal
    + Rct_nominal
    / (
        1
        + 1j*w0
        * Rct_nominal
        * Cdl_nominal
    )
)

print("="*80)
print("EXP10: INTEGRATED ARCHITECTURE VALIDATION")
print("="*80)

print(
    f"Probe frequency: {f0:.2f} Hz"
)

print(
    f"Sampling frequency: {fs} Hz"
)

print(
    f"Peak excitation current: {Ip*1e9:.2f} nA"
)

print(
    f"Nominal impedance: "
    f"{abs(Z_nominal)/1e3:.4f} kOhm"
)

print(
    f"Nominal phase: "
    f"{np.angle(Z_nominal, deg=True):.4f} deg"
)

print(
    f"Fast integration window: {T_fast:.6f} s"
)

print(
    f"Slow integration window: {T_slow:.6f} s"
)

print(
    f"Update interval: {T_fast:.6f} s"
)

print(
    f"Simulation duration: {N/fs:.4f} s"
)

print(
    f"Retained samples: {100*np.mean(valid):.2f}%"
)

print(
    f"Evaluation starts: {evaluation_start:.4f} s"
)

print(
    f"High threshold: {100*HIGH_THRESHOLD:.2f}%"
)

print(
    f"Low threshold: {100*LOW_THRESHOLD:.2f}%"
)

# ============================================================
# 3. VERIFY BALANCED ESTIMATION WINDOWS
# ============================================================

def verify_balance(code):

    pair_balance = np.sum(
        (code*valid).reshape(
            n_pairs,
            pair_samples
        ),
        axis=1
    )

    slow_balance = (
        pair_balance[1:]
        + pair_balance[:-1]
    )

    return (
        np.max(abs(pair_balance)),
        np.max(abs(slow_balance))
    )


base_fast_balance, base_slow_balance = (
    verify_balance(code_baseline)
)

opt_fast_balance, opt_slow_balance = (
    verify_balance(code_optimised)
)

assert base_fast_balance == 0
assert base_slow_balance == 0

assert opt_fast_balance == 0
assert opt_slow_balance == 0

print("\nBALANCED WINDOW VERIFICATION")
print("-"*65)

print(
    f"Baseline maximum fast-window imbalance: "
    f"{base_fast_balance:.0f}"
)

print(
    f"Optimised maximum fast-window imbalance: "
    f"{opt_fast_balance:.0f}"
)

print(
    f"Optimised maximum slow-window imbalance: "
    f"{opt_slow_balance:.0f}"
)

# ============================================================
# 4. PHYSICAL ELECTRODE RESPONSE
# ============================================================

# Electrode model:
#
# Z = Rs + Rct/(1+j*w*Rct*Cdl)
#
# Optional model mismatch:
#
# Z_actual = Rs + Z_RC1 + Z_RC2
#
# The second RC branch is present in the physical
# electrode but is NOT included in the reconstruction
# model.
#
# Exact sinusoidal forcing solution is used within
# each sampling interval.
#
# Capacitor voltage continuity is maintained.

def rc_branch_response(
    code,
    R,
    C,
    initial_voltage=None
):

    R = np.broadcast_to(
        np.asarray(R, dtype=float),
        (N,)
    )

    C = np.broadcast_to(
        np.asarray(C, dtype=float),
        (N,)
    )

    if np.any(R <= 0) or np.any(C <= 0):

        raise ValueError(
            "R and C must be positive."
        )

    tau = R*C

    Zp = R/(1+1j*w0*tau)

    # Particular solution at the start
    # of each sample interval.

    particular_now = (
        Ip*code*np.real(
            Zp*carrier
        )
    )

    # Particular solution at the end of
    # the interval, using the parameters
    # and code of the current interval.

    particular_next = (
        Ip*code[:-1]
        * np.real(
            Zp[:-1]*carrier[1:]
        )
    )

    decay = np.exp(
        -dt/tau[:-1]
    )

    v = np.zeros(N)

    if initial_voltage is None:

        v[0] = particular_now[0]

    else:

        v[0] = initial_voltage

    for k in range(N-1):

        v[k+1] = (
            particular_next[k]
            + (
                v[k]
                - particular_now[k]
            )*decay[k]
        )

    return v


def physical_response(
    code,
    Rs,
    Rct,
    Cdl,
    R_extra=0.0,
    C_extra=0.0
):

    current = (
        Ip*code*cos_carrier
    )

    voltage = (
        Rs*current
        + rc_branch_response(
            code,
            Rct,
            Cdl
        )
    )

    # Optional additional RC relaxation branch.

    if R_extra > 0 and C_extra > 0:

        voltage += rc_branch_response(
            code,
            R_extra,
            C_extra
        )

    return voltage


def theoretical_impedance(
    Rs,
    Rct,
    Cdl,
    R_extra=0.0,
    C_extra=0.0
):

    Z = (
        Rs
        + Rct
        / (
            1+1j*w0*Rct*Cdl
        )
    )

    if R_extra > 0 and C_extra > 0:

        Z += (
            R_extra
            / (
                1
                + 1j*w0
                * R_extra
                * C_extra
            )
        )

    return Z

# ============================================================
# 5. CONSTRUCT SIX TEST SCENARIOS
# ============================================================

def create_scenario(name):

    Rct = np.full(
        N,
        Rct_nominal
    )

    Cdl = np.full(
        N,
        Cdl_nominal
    )

    Rs = Rs_nominal

    Rs_assumed = Rs_nominal

    R_extra = 0.0

    C_extra = 0.0

    transitions = []

    dynamic_mask = np.zeros(
        N,
        dtype=bool
    )

    if name == "S1":

        description = (
            "Stationary nominal electrode"
        )

    elif name == "S2":

        description = (
            "Abrupt impedance changes"
        )

        changed = (
            (t >= 10)
            & (t < 20)
        )

        Rct[changed] = 100e3

        Cdl[changed] = 20e-9

        transitions = [10.0, 20.0]

    elif name == "S3":

        description = (
            "Gradual impedance drift"
        )

        progress = np.clip(
            (t-8)/14,
            0,
            1
        )

        Rct = (
            200e3
            - 100e3*progress
        )

        Cdl = (
            20e-9
            + 10e-9*progress
        )

        dynamic_mask = (
            (t >= 8)
            & (t <= 22)
        )

        transitions = [8.0, 22.0]

    elif name == "S4":

        description = (
            "Incorrect assumed series resistance"
        )

        Rs = 25e3

        Rs_assumed = 10e3

    elif name == "S5":

        description = (
            "Additional RC relaxation branch"
        )

        R_extra = 30e3

        C_extra = 100e-9

    elif name == "S6":

        description = (
            "Combined dynamics and model mismatch"
        )

        Rs = 25e3

        Rs_assumed = 10e3

        R_extra = 30e3

        C_extra = 100e-9

        changed = (
            (t >= 10)
            & (t < 20)
        )

        Rct[changed] = 100e3

        Cdl[changed] = 30e-9

        transitions = [10.0, 20.0]

    else:

        raise ValueError(
            "Unknown scenario."
        )

    # Dynamic evaluation intervals include
    # the first two slow-window durations
    # following an abrupt transition.

    if name in ["S2", "S6"]:

        for transition in transitions:

            dynamic_mask |= (
                (t >= transition)
                & (
                    t
                    < transition+2*T_slow
                )
            )

    Z_true = theoretical_impedance(
        Rs,
        Rct,
        Cdl,
        R_extra,
        C_extra
    )

    return {

        "Name": name,

        "Description": description,

        "Rs": Rs,

        "Rs_assumed": Rs_assumed,

        "Rct": Rct,

        "Cdl": Cdl,

        "R_extra": R_extra,

        "C_extra": C_extra,

        "Z_true": Z_true,

        "Transitions": transitions,

        "Dynamic_mask": dynamic_mask

    }


scenario_names = [
    "S1", "S2", "S3",
    "S4", "S5", "S6"
]

scenarios = {

    name: create_scenario(name)

    for name in scenario_names

}

# ============================================================
# 6. SYNTHETIC EEG AND INTERFERENCE
# ============================================================

def generate_background(seed):

    rng = np.random.default_rng(seed)

    eeg = (

        15e-6*np.sin(
            2*np.pi*2*t
        )

        + 10e-6*np.sin(
            2*np.pi*6*t+0.4
        )

        + 20e-6*np.sin(
            2*np.pi*10*t+0.8
        )

        + 8e-6*np.sin(
            2*np.pi*22*t+1.2
        )

        + 5e-6*np.sin(
            2*np.pi*40*t+0.6
        )

    )

    physiological_37 = (
        20e-6*np.cos(
            w0*t+0.4
        )
    )

    eeg += physiological_37

    mains = (
        50e-6*np.sin(
            2*np.pi*50*t+0.3
        )
    )

    noise = rng.normal(
        0,
        5e-6,
        N
    )

    # Additional nearby interference.
    # Chosen to test residual spectral
    # sensitivity of the phase code.

    nearby_interference = (
        15e-6*np.cos(
            2*np.pi*35.8*t+1.1
        )
    )

    background = (
        eeg
        + mains
        + noise
        + nearby_interference
    )

    return {

        "EEG": eeg,

        "Physiological_37": physiological_37,

        "Mains": mains,

        "Noise": noise,

        "Nearby": nearby_interference,

        "Background": background

    }


# Use identical interference conditions
# across all six scenarios.

background_data = generate_background(SEED)

eeg_true = background_data["EEG"]

physiological_37 = (
    background_data["Physiological_37"]
)

background = (
    background_data["Background"]
)

# ============================================================
# 7. BALANCED FAST AND SLOW I/Q ESTIMATION
# ============================================================

def estimate_impedance(
    measured,
    code
):

    reference = (
        code*np.conj(carrier)
    )

    product = (
        measured*reference*valid
    ).reshape(
        n_pairs,
        pair_samples
    )

    pair_sums = np.sum(
        product,
        axis=1
    )

    pair_counts = np.sum(
        valid.reshape(
            n_pairs,
            pair_samples
        ),
        axis=1
    )

    Z_fast = (
        2*pair_sums
        / (
            Ip*pair_counts
        )
    )

    Z_slow = np.full(
        n_pairs,
        np.nan+1j*np.nan
    )

    # Sliding slow window formed from two
    # consecutive completed balanced pairs.

    Z_slow[1:] = (
        2*(
            pair_sums[1:]
            + pair_sums[:-1]
        )
        / (
            Ip*(
                pair_counts[1:]
                + pair_counts[:-1]
            )
        )
    )

    return Z_fast, Z_slow

# ============================================================
# 8. ADAPTIVE DUAL-TIMESCALE ESTIMATOR
# ============================================================

# The adaptive estimator uses:
#
# 1. Difference between the fast estimate and
#    the preceding slow estimate.
#
# 2. Hysteresis thresholds.
#
# 3. Minimum fast-mode hold duration.
#
# 4. Consecutive stable updates before
#    returning to slow mode.
#
# No ground-truth impedance or transition
# times are used for adaptive switching.

def adaptive_estimator(
    Z_fast,
    Z_slow
):

    Z_adaptive = np.full(
        n_pairs,
        np.nan+1j*np.nan
    )

    change_indicator = np.full(
        n_pairs,
        np.nan
    )

    fast_mode = np.zeros(
        n_pairs,
        dtype=bool
    )

    Z_adaptive[0] = Z_fast[0]

    fast_mode[0] = True

    mode_fast = False

    hold_counter = 0

    stable_counter = 0

    for k in range(1, n_pairs):

        if k >= 2:

            reference = Z_slow[k-1]

        else:

            reference = Z_fast[k-1]

        difference = (
            abs(
                Z_fast[k]-reference
            )
            / max(
                abs(reference),
                1e-12
            )
        )

        change_indicator[k] = difference

        if not mode_fast:

            if difference > HIGH_THRESHOLD:

                mode_fast = True

                hold_counter = MIN_FAST_HOLD

                stable_counter = 0

        else:

            if hold_counter > 0:

                hold_counter -= 1

            if difference < LOW_THRESHOLD:

                stable_counter += 1

            else:

                stable_counter = 0

            if (
                hold_counter == 0
                and stable_counter
                >= STABLE_UPDATES_REQUIRED
            ):

                mode_fast = False

                stable_counter = 0

        fast_mode[k] = mode_fast

        if mode_fast:

            Z_adaptive[k] = Z_fast[k]

        else:

            Z_adaptive[k] = Z_slow[k]

    return (

        Z_adaptive,

        change_indicator,

        fast_mode

    )

# ============================================================
# 9. PHYSICAL PARAMETER EXTRACTION
# ============================================================

# Given:
#
# Z = Rs + Rct/(1+j*w*Rct*Cdl)
#
# Let:
#
# a = Re(Z)-Rs
# b = Im(Z)
#
# Then:
#
# Rct = (a^2+b^2)/a
#
# Cdl = -b/[w*(a^2+b^2)]
#
# These are effective single-RC parameters.
#
# Under model mismatch, they must NOT be
# interpreted as exact physical parameters.

def extract_parameters(
    Z_est,
    Rs_assumed
):

    R_est = np.full(
        len(Z_est),
        np.nan
    )

    C_est = np.full(
        len(Z_est),
        np.nan
    )

    accepted = np.zeros(
        len(Z_est),
        dtype=bool
    )

    # Explicit nominal initialisation.
    # Startup samples are excluded from metrics.

    last_R = Rct_nominal

    last_C = Cdl_nominal

    for k, z in enumerate(Z_est):

        if (
            np.isfinite(z.real)
            and np.isfinite(z.imag)
        ):

            a = z.real-Rs_assumed

            b = z.imag

            denominator = (
                a*a+b*b
            )

            if (
                a > 0
                and b < 0
                and denominator > 0
            ):

                R_candidate = (
                    denominator/a
                )

                C_candidate = (
                    -b
                    / (
                        w0*denominator
                    )
                )

                if (
                    R_MIN <= R_candidate <= R_MAX

                    and

                    C_MIN <= C_candidate <= C_MAX
                ):

                    last_R = R_candidate

                    last_C = C_candidate

                    accepted[k] = True

        # Hold previous valid estimate
        # if a candidate is rejected.

        R_est[k] = last_R

        C_est[k] = last_C

    return R_est, C_est, accepted

# ============================================================
# 10. CAUSAL RC PROBE RECONSTRUCTION
# ============================================================

# A completed estimate becomes available only
# AFTER its integration window has finished.
#
# Pair k therefore uses the parameters obtained
# from the preceding completed pair.
#
# No future impedance estimates are used.

def causal_rc_reconstruction(
    Z_est,
    code,
    Rs_assumed
):

    R_est, C_est, accepted = (
        extract_parameters(
            Z_est,
            Rs_assumed
        )
    )

    R_used = np.concatenate(
        (
            [Rct_nominal],
            R_est[:-1]
        )
    )

    C_used = np.concatenate(
        (
            [Cdl_nominal],
            C_est[:-1]
        )
    )

    R_samples = np.repeat(
        R_used,
        pair_samples
    )

    C_samples = np.repeat(
        C_used,
        pair_samples
    )

    reconstructed = physical_response(

        code,

        Rs_assumed,

        R_samples,

        C_samples

    )

    return {

        "Reconstructed": reconstructed,

        "R_est": R_est,

        "C_est": C_est,

        "Accepted": accepted

    }

# ============================================================
# 11. PERFORMANCE METRICS
# ============================================================

def complex_nrmse(
    estimated,
    reference
):

    estimated = np.asarray(
        estimated
    )

    reference = np.asarray(
        reference
    )

    if len(estimated) == 0:

        return np.nan

    return (

        100*np.sqrt(
            np.mean(
                abs(
                    estimated-reference
                )**2
            )
        )

        / max(
            np.sqrt(
                np.mean(
                    abs(reference)**2
                )
            ),
            1e-30
        )

    )


def voltage_rmse(
    estimated,
    reference
):

    return (
        np.sqrt(
            np.mean(
                (
                    estimated-reference
                )**2
            )
        )*1e6
    )


def snr_db(
    estimated,
    reference
):

    return (

        10*np.log10(

            np.sum(reference**2)

            / max(

                np.sum(
                    (
                        estimated-reference
                    )**2
                ),

                1e-30

            )

        )

    )


def calculate_impedance_metrics(
    Z_est,
    scenario
):

    Z_ref = scenario["Z_true"][
        endpoint_indices
    ]

    dynamic = scenario["Dynamic_mask"][
        endpoint_indices
    ]

    usable = (

        evaluation_updates

        & np.isfinite(Z_est.real)

        & np.isfinite(Z_est.imag)

    )

    stationary = (
        usable & ~dynamic
    )

    dynamic = (
        usable & dynamic
    )

    estimated = Z_est[usable]

    reference = Z_ref[usable]

    magnitude_rmse = (

        np.sqrt(
            np.mean(
                (
                    abs(estimated)
                    - abs(reference)
                )**2
            )
        )/1e3

    )

    phase_rmse = np.sqrt(

        np.mean(

            np.angle(
                estimated/reference,
                deg=True
            )**2

        )

    )

    return {

        "Overall_NRMSE": complex_nrmse(
            estimated,
            reference
        ),

        "Stationary_NRMSE": complex_nrmse(
            Z_est[stationary],
            Z_ref[stationary]
        ),

        "Dynamic_NRMSE": complex_nrmse(
            Z_est[dynamic],
            Z_ref[dynamic]
        ),

        "Magnitude_RMSE": magnitude_rmse,

        "Phase_RMSE": phase_rmse

    }


def calculate_recovery_metrics(
    recovered,
    probe,
    reconstructed
):

    mask = evaluation_mask

    residual = (
        probe-reconstructed
    )

    suppression = (

        10*np.log10(

            np.sum(
                probe[mask]**2
            )

            / max(

                np.sum(
                    residual[mask]**2
                ),

                1e-30

            )

        )

    )

    return {

        "EEG_RMSE": voltage_rmse(
            recovered[mask],
            eeg_true[mask]
        ),

        "Probe_free_RMSE": voltage_rmse(
            recovered[mask],
            background[mask]
        ),

        "Residual_RMS": voltage_rmse(
            residual[mask],
            np.zeros(
                np.sum(mask)
            )
        ),

        "Suppression_dB": suppression,

        "EEG_SNR": snr_db(
            recovered[mask],
            eeg_true[mask]
        ),

        "Probe_free_SNR": snr_db(
            recovered[mask],
            background[mask]
        ),

        "Correlation": np.corrcoef(
            recovered[mask],
            background[mask]
        )[0, 1]

    }

# ============================================================
# 12. TRACKING LATENCY
# ============================================================

# Tracking latency is measured from a true
# abrupt transition until the estimate remains
# within 10% of the new complex impedance
# for two consecutive completed updates.
#
# Ground truth is used ONLY for evaluation.
#
# If convergence does not occur before the
# next transition, return NaN.

def tracking_latency(
    Z_est,
    scenario,
    tolerance=0.10,
    consecutive=2
):

    if scenario["Name"] not in [
        "S2", "S6"
    ]:

        return []

    latencies = []

    transitions = scenario["Transitions"]

    for j, transition in enumerate(
        transitions
    ):

        transition_index = min(
            int(np.ceil(transition*fs)),
            N-1
        )

        target = scenario["Z_true"][
            transition_index
        ]

        if j+1 < len(transitions):

            end_time = transitions[j+1]

        else:

            end_time = N/fs

        indices = np.flatnonzero(

            (update_times >= transition)

            & (update_times < end_time)

        )

        stable_count = 0

        latency = np.nan

        for k in indices:

            error = (

                abs(
                    Z_est[k]-target
                )

                / abs(target)

            )

            if (
                np.isfinite(error)
                and error <= tolerance
            ):

                stable_count += 1

            else:

                stable_count = 0

            if stable_count >= consecutive:

                # Report time when the required
                # consecutive confirmations have
                # actually become available.

                latency = (
                    update_times[k]
                    - transition
                )*1000

                break

        latencies.append(latency)

    return latencies

# ============================================================
# 13. DEFINE ESTIMATION ARCHITECTURES
# ============================================================

architecture_names = [

    "Conventional",

    "EXP06",

    "EXP09",

    "Integrated"

]

architecture_codes = {

    "Conventional": code_conventional,

    "EXP06": code_baseline,

    "EXP09": code_optimised,

    "Integrated": code_optimised

}


def run_estimator(
    measured,
    architecture
):

    code = architecture_codes[
        architecture
    ]

    Z_fast, Z_slow = estimate_impedance(
        measured,
        code
    )

    if architecture == "Integrated":

        Z_est, indicator, fast_mode = (
            adaptive_estimator(
                Z_fast,
                Z_slow
            )
        )

    else:

        Z_est = Z_slow.copy()

        indicator = np.full(
            n_pairs,
            np.nan
        )

        fast_mode = np.zeros(
            n_pairs,
            dtype=bool
        )

    return {

        "Z_est": Z_est,

        "Z_fast": Z_fast,

        "Z_slow": Z_slow,

        "Indicator": indicator,

        "Fast_mode": fast_mode

    }

# ============================================================
# 14. PHYSIOLOGICAL 37 Hz PRESERVATION
# ============================================================

# A paired injection test is used.
#
# Run the same reconstruction architecture
# with and without the physiological 37 Hz
# component, while keeping every other signal
# identical.
#
# This isolates the response to physiological
# activity at the probe frequency.

def fitted_phasor(
    signal,
    mask
):

    design = np.column_stack(

        (

            np.cos(w0*t[mask]),

            -np.sin(w0*t[mask]),

            np.ones(np.sum(mask))

        )

    )

    coefficients = np.linalg.lstsq(

        design,

        signal[mask],

        rcond=None

    )[0]

    return (
        coefficients[0]
        + 1j*coefficients[1]
    )


def preservation_metrics(
    recovered_difference
):

    original = fitted_phasor(
        physiological_37,
        evaluation_mask
    )

    recovered = fitted_phasor(
        recovered_difference,
        evaluation_mask
    )

    return {

        "Amplitude_uV": (
            abs(recovered)*1e6
        ),

        "Retention_percent": (
            100*abs(recovered)
            / abs(original)
        ),

        "Phase_error_deg": (
            np.angle(
                recovered/original,
                deg=True
            )
        ),

        "Complex_error_percent": (

            100*abs(
                recovered-original
            )

            / abs(original)

        ),

        "Waveform_error_percent": (

            100*np.sqrt(

                np.mean(

                    (

                        recovered_difference[
                            evaluation_mask
                        ]

                        - physiological_37[
                            evaluation_mask
                        ]

                    )**2

                )

            )

            / np.sqrt(

                np.mean(

                    physiological_37[
                        evaluation_mask
                    ]**2

                )

            )

        )

    }


def physiological_preservation(
    measured,
    recovered,
    architecture,
    Rs_assumed
):

    measured_without_37 = (
        measured-physiological_37
    )

    estimation_without_37 = (
        run_estimator(
            measured_without_37,
            architecture
        )
    )

    reconstruction_without_37 = (
        causal_rc_reconstruction(

            estimation_without_37[
                "Z_est"
            ],

            architecture_codes[
                architecture
            ],

            Rs_assumed

        )
    )

    recovered_without_37 = (

        measured_without_37

        - reconstruction_without_37[
            "Reconstructed"
        ]

    )

    recovered_difference = (

        recovered

        - recovered_without_37

    )

    return preservation_metrics(
        recovered_difference
    )

# ============================================================
# 15. RUN ALL SIX SCENARIOS
# ============================================================

results = {}

print("\n")
print("="*80)
print("RUNNING INTEGRATED ROBUSTNESS TESTS")
print("="*80)

for name, scenario in scenarios.items():

    print(
        f"\n{name}: "
        f"{scenario['Description']}"
    )

    print("-"*65)

    results[name] = {}

    # Cache physical probe waveforms so
    # EXP09 and Integrated use exactly
    # the same physical electrode response.

    probe_cache = {}

    for architecture in architecture_names:

        code = architecture_codes[
            architecture
        ]

        if architecture == "Integrated":

            probe = probe_cache["EXP09"]

        else:

            probe = physical_response(

                code,

                scenario["Rs"],

                scenario["Rct"],

                scenario["Cdl"],

                scenario["R_extra"],

                scenario["C_extra"]

            )

            probe_cache[
                architecture
            ] = probe

        measured = (
            probe+background
        )

        estimation = run_estimator(

            measured,

            architecture

        )

        Z_est = estimation["Z_est"]

        reconstruction = (
            causal_rc_reconstruction(

                Z_est,

                code,

                scenario["Rs_assumed"]

            )
        )

        reconstructed = reconstruction[
            "Reconstructed"
        ]

        recovered = (
            measured-reconstructed
        )

        impedance_metrics = (
            calculate_impedance_metrics(

                Z_est,

                scenario

            )
        )

        recovery_metrics = (
            calculate_recovery_metrics(

                recovered,

                probe,

                reconstructed

            )
        )

        preservation = (
            physiological_preservation(

                measured,

                recovered,

                architecture,

                scenario["Rs_assumed"]

            )
        )

        latencies = tracking_latency(

            Z_est,

            scenario

        )

        accepted = reconstruction[
            "Accepted"
        ]

        accepted_fraction = (

            100*np.mean(

                accepted[
                    evaluation_updates
                ]

            )

        )

        fast_usage = (

            100*np.mean(

                estimation["Fast_mode"][
                    evaluation_updates
                ]

            )

        )

        results[name][architecture] = {

            "Probe": probe,

            "Measured": measured,

            "Recovered": recovered,

            "Reconstructed": reconstructed,

            "Estimation": estimation,

            "Reconstruction": reconstruction,

            "Impedance_metrics": impedance_metrics,

            "Recovery_metrics": recovery_metrics,

            "Preservation": preservation,

            "Latencies": latencies,

            "Accepted_fraction": accepted_fraction,

            "Fast_usage": fast_usage

        }

        print(
            f"{architecture:<15} | "
            f"Z NRMSE: "
            f"{impedance_metrics['Overall_NRMSE']:8.4f}% | "
            f"Residual: "
            f"{recovery_metrics['Residual_RMS']:8.4f} uV"
        )

# ============================================================
# 16. PRINT DETAILED IMPEDANCE RESULTS
# ============================================================

print("\n")
print("="*100)
print("COMPLEX IMPEDANCE ESTIMATION PERFORMANCE")
print("="*100)

for name in scenario_names:

    print(
        f"\n{name}: "
        f"{scenarios[name]['Description']}"
    )

    print("-"*100)

    print(

        f"{'Architecture':<17}"

        f"{'Overall(%)':>14}"

        f"{'Stationary(%)':>17}"

        f"{'Dynamic(%)':>15}"

        f"{'MagRMSE(kOhm)':>18}"

        f"{'PhaseRMSE(deg)':>18}"

    )

    for architecture in architecture_names:

        m = results[name][architecture][
            "Impedance_metrics"
        ]

        print(

            f"{architecture:<17}"

            f"{m['Overall_NRMSE']:>14.4f}"

            f"{m['Stationary_NRMSE']:>17.4f}"

            f"{m['Dynamic_NRMSE']:>15.4f}"

            f"{m['Magnitude_RMSE']:>18.4f}"

            f"{m['Phase_RMSE']:>18.4f}"

        )

# ============================================================
# 17. PRINT EEG RECOVERY RESULTS
# ============================================================

print("\n")
print("="*110)
print("CAUSAL PROBE RECONSTRUCTION AND EEG RECOVERY")
print("="*110)

for name in scenario_names:

    print(
        f"\n{name}: "
        f"{scenarios[name]['Description']}"
    )

    print("-"*110)

    print(

        f"{'Architecture':<17}"

        f"{'EEG RMSE(uV)':>16}"

        f"{'Residual(uV)':>16}"

        f"{'Suppression(dB)':>18}"

        f"{'EEG SNR(dB)':>16}"

        f"{'Probe-free SNR':>17}"

    )

    for architecture in architecture_names:

        m = results[name][architecture][
            "Recovery_metrics"
        ]

        print(

            f"{architecture:<17}"

            f"{m['EEG_RMSE']:>16.4f}"

            f"{m['Residual_RMS']:>16.4f}"

            f"{m['Suppression_dB']:>18.4f}"

            f"{m['EEG_SNR']:>16.4f}"

            f"{m['Probe_free_SNR']:>17.4f}"

        )

# ============================================================
# 18. PRINT PHYSIOLOGICAL PRESERVATION RESULTS
# ============================================================

print("\n")
print("="*105)
print("PHYSIOLOGICAL 37 Hz PRESERVATION")
print("="*105)

for name in scenario_names:

    print(
        f"\n{name}: "
        f"{scenarios[name]['Description']}"
    )

    print("-"*105)

    print(

        f"{'Architecture':<17}"

        f"{'Amplitude(uV)':>17}"

        f"{'Retained(%)':>15}"

        f"{'Phase error':>15}"

        f"{'Complex err(%)':>18}"

        f"{'Waveform err(%)':>18}"

    )

    for architecture in architecture_names:

        m = results[name][architecture][
            "Preservation"
        ]

        print(

            f"{architecture:<17}"

            f"{m['Amplitude_uV']:>17.4f}"

            f"{m['Retention_percent']:>15.4f}"

            f"{m['Phase_error_deg']:>15.4f}"

            f"{m['Complex_error_percent']:>18.4f}"

            f"{m['Waveform_error_percent']:>18.4f}"

        )

# ============================================================
# 19. PRINT DYNAMIC TRACKING PERFORMANCE
# ============================================================

print("\n")
print("="*80)
print("DYNAMIC TRACKING PERFORMANCE")
print("="*80)

for name in ["S2", "S6"]:

    print(
        f"\n{name}: "
        f"{scenarios[name]['Description']}"
    )

    print("-"*80)

    print(

        f"{'Architecture':<18}"

        f"{'Down latency(ms)':>20}"

        f"{'Up latency(ms)':>20}"

    )

    for architecture in architecture_names:

        latencies = results[name][
            architecture
        ]["Latencies"]

        print(

            f"{architecture:<18}"

            f"{latencies[0]:>20.2f}"

            f"{latencies[1]:>20.2f}"

        )

print(
    "\nLatency criterion: two consecutive "
    "updates within 10% complex error."
)

print(
    "NaN indicates that the criterion "
    "was not reached."
)

# ============================================================
# 20. ADAPTIVE SWITCHING PERFORMANCE
# ============================================================

print("\n")
print("="*95)
print("ADAPTIVE SWITCHING PERFORMANCE")
print("="*95)

print(

    f"{'Scenario':<12}"

    f"{'Fast usage(%)':>17}"

    f"{'Stationary fast(%)':>23}"

    f"{'Dynamic fast(%)':>20}"

    f"{'Accepted(%)':>18}"

)

for name in scenario_names:

    scenario = scenarios[name]

    data = results[name]["Integrated"]

    mode = data["Estimation"][
        "Fast_mode"
    ]

    dynamic = scenario[
        "Dynamic_mask"
    ][endpoint_indices]

    stationary_mask = (
        evaluation_updates
        & ~dynamic
    )

    dynamic_mask = (
        evaluation_updates
        & dynamic
    )

    stationary_usage = (

        100*np.mean(
            mode[stationary_mask]
        )

        if np.any(stationary_mask)

        else np.nan

    )

    dynamic_usage = (

        100*np.mean(
            mode[dynamic_mask]
        )

        if np.any(dynamic_mask)

        else np.nan

    )

    print(

        f"{name:<12}"

        f"{data['Fast_usage']:>17.4f}"

        f"{stationary_usage:>23.4f}"

        f"{dynamic_usage:>20.4f}"

        f"{data['Accepted_fraction']:>18.4f}"

    )

# ============================================================
# 21. ISOLATED CO-FREQUENCY REJECTION CONTROL
# ============================================================

cofrequency_interference = (
    20e-6*np.cos(
        w0*t+0.4
    )
)

print("\n")
print("="*80)
print("ISOLATED CO-FREQUENCY REJECTION CONTROL")
print("="*80)

for architecture in architecture_names:

    code = architecture_codes[
        architecture
    ]

    Z_fast, Z_slow = estimate_impedance(

        cofrequency_interference,

        code

    )

    fast_error = (

        100*np.max(
            abs(Z_fast)
        )

        / abs(Z_nominal)

    )

    slow_error = (

        100*np.nanmax(
            abs(Z_slow)
        )

        / abs(Z_nominal)

    )

    print(

        f"{architecture:<16} | "

        f"Fast error: "
        f"{fast_error:.10f}% | "

        f"Slow error: "
        f"{slow_error:.10f}%"

    )

# ============================================================
# 22. CLEAN PHYSICAL MODEL CONTROL
# ============================================================

print("\n")
print("="*85)
print("INTERFERENCE-FREE PHYSICAL MODEL CONTROL")
print("="*85)

for name in scenario_names:

    scenario = scenarios[name]

    data = results[name]["Integrated"]

    clean_probe = data["Probe"]

    clean_estimation = run_estimator(

        clean_probe,

        "Integrated"

    )

    clean_metrics = (
        calculate_impedance_metrics(

            clean_estimation["Z_est"],

            scenario

        )
    )

    clean_reconstruction = (
        causal_rc_reconstruction(

            clean_estimation["Z_est"],

            code_optimised,

            scenario["Rs_assumed"]

        )
    )

    residual = voltage_rmse(

        clean_probe[evaluation_mask],

        clean_reconstruction[
            "Reconstructed"
        ][evaluation_mask]

    )

    print(

        f"{name:<5} | "

        f"Clean Z NRMSE: "
        f"{clean_metrics['Overall_NRMSE']:9.6f}% | "

        f"Clean residual: "
        f"{residual:9.6f} uV"

    )

# ============================================================
# 23. COMPARE WITH NOTCH FILTERING
# ============================================================

# Offline zero-phase notch filtering is used
# only as a comparison method.
#
# It is not a causal real-time implementation.

b_notch, a_notch = iirnotch(

    f0,

    Q=30,

    fs=fs

)

notch_results = {}

print("\n")
print("="*85)
print("NOTCH FILTER VS INTEGRATED ARCHITECTURE")
print("="*85)

for name in scenario_names:

    data = results[name]["Integrated"]

    measured = data["Measured"]

    notch_recovered = filtfilt(

        b_notch,

        a_notch,

        measured

    )

    notch_without_37 = filtfilt(

        b_notch,

        a_notch,

        measured-physiological_37

    )

    notch_preservation = (
        preservation_metrics(

            notch_recovered
            - notch_without_37

        )
    )

    notch_rmse = voltage_rmse(

        notch_recovered[
            evaluation_mask
        ],

        background[
            evaluation_mask
        ]

    )

    notch_results[name] = {

        "Recovered": notch_recovered,

        "RMSE": notch_rmse,

        "Preservation": notch_preservation

    }

    integrated_rmse = data[
        "Recovery_metrics"
    ]["Probe_free_RMSE"]

    integrated_retention = data[
        "Preservation"
    ]["Retention_percent"]

    print(

        f"\n{name}: "

        f"{scenarios[name]['Description']}"

    )

    print(

        f"Notch probe-free RMSE: "
        f"{notch_rmse:.4f} uV"

    )

    print(

        f"Integrated probe-free RMSE: "
        f"{integrated_rmse:.4f} uV"

    )

    print(

        f"Notch physiological retention: "
        f"{notch_preservation['Retention_percent']:.4f}%"

    )

    print(

        f"Integrated physiological retention: "
        f"{integrated_retention:.4f}%"

    )

# ============================================================
# 24. COMPARATIVE PERFORMANCE SUMMARY
# ============================================================

def reduction(new, old):

    if (
        not np.isfinite(old)
        or abs(old) < 1e-30
    ):

        return np.nan

    return (
        100*(1-new/old)
    )


print("\n")
print("="*100)
print("INTEGRATED ARCHITECTURE: COMPARATIVE PERFORMANCE")
print("="*100)

print(

    f"{'Scenario':<10}"

    f"{'Z vs Conv(%)':>17}"

    f"{'Z vs EXP06(%)':>18}"

    f"{'Z vs EXP09(%)':>18}"

    f"{'Residual vs EXP06(%)':>24}"

)

for name in scenario_names:

    conv = results[name]["Conventional"]

    base = results[name]["EXP06"]

    opt = results[name]["EXP09"]

    integ = results[name]["Integrated"]

    e_conv = conv[
        "Impedance_metrics"
    ]["Overall_NRMSE"]

    e_base = base[
        "Impedance_metrics"
    ]["Overall_NRMSE"]

    e_opt = opt[
        "Impedance_metrics"
    ]["Overall_NRMSE"]

    e_integ = integ[
        "Impedance_metrics"
    ]["Overall_NRMSE"]

    residual_base = base[
        "Recovery_metrics"
    ]["Residual_RMS"]

    residual_integ = integ[
        "Recovery_metrics"
    ]["Residual_RMS"]

    print(

        f"{name:<10}"

        f"{reduction(e_integ,e_conv):>17.4f}"

        f"{reduction(e_integ,e_base):>18.4f}"

        f"{reduction(e_integ,e_opt):>18.4f}"

        f"{reduction(residual_integ,residual_base):>24.4f}"

    )

print(
    "\nPositive reduction = improvement."
)

print(
    "Negative reduction = deterioration."
)

# ============================================================
# 25. INDEPENDENT DYNAMIC VALIDATION
# ============================================================

# Repeat dynamic tests using independently
# randomised interference realisations.
#
# The adaptive thresholds remain fixed.
#
# Identical backgrounds are used for
# EXP09 and Integrated within each trial.

rng_mc = np.random.default_rng(101027)

n_trials = 30

mc_results = {

    name: {

        "Fixed_NRMSE": [],

        "Adaptive_NRMSE": [],

        "Fixed_dynamic": [],

        "Adaptive_dynamic": [],

        "Fixed_residual": [],

        "Adaptive_residual": []

    }

    for name in ["S2", "S6"]

}

print("\n")
print("="*80)
print("INDEPENDENT DYNAMIC MONTE CARLO VALIDATION")
print("="*80)

for trial in range(n_trials):

    random_background = np.zeros(N)

    frequencies = [
        2, 6, 10, 22, 37, 40
    ]

    amplitudes = np.array(
        [15, 10, 20, 8, 20, 5]
    )*1e-6

    for f, amplitude in zip(
        frequencies,
        amplitudes
    ):

        random_background += (

            amplitude

            * rng_mc.uniform(0.5, 1.5)

            * np.cos(

                2*np.pi*f*t

                + rng_mc.uniform(
                    0,
                    2*np.pi
                )

            )

        )

    random_background += (

        rng_mc.uniform(
            25e-6,
            75e-6
        )

        * np.cos(

            2*np.pi*50*t

            + rng_mc.uniform(
                0,
                2*np.pi
            )

        )

    )

    random_background += rng_mc.normal(

        0,

        rng_mc.uniform(
            3e-6,
            10e-6
        ),

        N

    )

    f_interference = rng_mc.uniform(
        25,
        50
    )

    random_background += (

        rng_mc.uniform(
            10e-6,
            30e-6
        )

        * np.cos(

            2*np.pi*f_interference*t

            + rng_mc.uniform(
                0,
                2*np.pi
            )

        )

    )

    for name in ["S2", "S6"]:

        scenario = scenarios[name]

        probe = results[name][
            "Integrated"
        ]["Probe"]

        measured = (
            probe+random_background
        )

        for architecture, prefix in [

            ("EXP09", "Fixed"),

            ("Integrated", "Adaptive")

        ]:

            estimation = run_estimator(

                measured,

                architecture

            )

            m = calculate_impedance_metrics(

                estimation["Z_est"],

                scenario

            )

            reconstruction = (
                causal_rc_reconstruction(

                    estimation["Z_est"],

                    code_optimised,

                    scenario["Rs_assumed"]

                )
            )

            residual = voltage_rmse(

                probe[evaluation_mask],

                reconstruction[
                    "Reconstructed"
                ][evaluation_mask]

            )

            mc_results[name][
                prefix+"_NRMSE"
            ].append(
                m["Overall_NRMSE"]
            )

            mc_results[name][
                prefix+"_dynamic"
            ].append(
                m["Dynamic_NRMSE"]
            )

            mc_results[name][
                prefix+"_residual"
            ].append(
                residual
            )

    if (trial+1) % 10 == 0:

        print(
            f"Completed "
            f"{trial+1}/{n_trials} trials"
        )

# ============================================================
# 26. MONTE CARLO STATISTICAL SUMMARY
# ============================================================

rng_bootstrap = np.random.default_rng(
    101028
)

print("\n")
print("="*85)
print("DYNAMIC MONTE CARLO STATISTICAL SUMMARY")
print("="*85)

for name in ["S2", "S6"]:

    print(
        f"\n{name}: "
        f"{scenarios[name]['Description']}"
    )

    print("-"*85)

    for metric in [

        "NRMSE",

        "dynamic",

        "residual"

    ]:

        fixed = np.asarray(

            mc_results[name][
                "Fixed_"+metric
            ]

        )

        adaptive = np.asarray(

            mc_results[name][
                "Adaptive_"+metric
            ]

        )

        difference = (
            fixed-adaptive
        )

        indices = rng_bootstrap.integers(

            0,

            n_trials,

            size=(2000, n_trials)

        )

        bootstrap_means = np.mean(

            difference[indices],

            axis=1

        )

        ci_low, ci_high = np.percentile(

            bootstrap_means,

            [2.5, 97.5]

        )

        print(
            f"\nMetric: {metric}"
        )

        print(

            f"Fixed mean: "
            f"{np.mean(fixed):.4f}"

        )

        print(

            f"Adaptive mean: "
            f"{np.mean(adaptive):.4f}"

        )

        print(

            f"Mean reduction: "
            f"{reduction(np.mean(adaptive),np.mean(fixed)):.2f}%"

        )

        print(

            f"Trials favouring adaptive: "
            f"{100*np.mean(adaptive<fixed):.2f}%"

        )

        print(

            f"Mean paired improvement: "
            f"{np.mean(difference):.4f}"

        )

        print(

            f"95% bootstrap CI: "
            f"[{ci_low:.4f}, "
            f"{ci_high:.4f}]"

        )

# ============================================================
# 27. FIGURE 1: INTEGRATED ROBUSTNESS SUMMARY
# ============================================================

fig1, ax1 = plt.subplots(

    2, 3,

    figsize=(16, 9)

)

positions = np.arange(
    len(scenario_names)
)

width = 0.19

for i, architecture in enumerate(
    architecture_names
):

    offset = (
        i-1.5
    )*width

    impedance_errors = [

        results[name][architecture][
            "Impedance_metrics"
        ]["Overall_NRMSE"]

        for name in scenario_names

    ]

    residual_errors = [

        results[name][architecture][
            "Recovery_metrics"
        ]["Residual_RMS"]

        for name in scenario_names

    ]

    suppression_values = [

        results[name][architecture][
            "Recovery_metrics"
        ]["Suppression_dB"]

        for name in scenario_names

    ]

    retention_values = [

        results[name][architecture][
            "Preservation"
        ]["Retention_percent"]

        for name in scenario_names

    ]

    ax1[0, 0].bar(

        positions+offset,

        impedance_errors,

        width,

        label=architecture

    )

    ax1[0, 1].bar(

        positions+offset,

        residual_errors,

        width,

        label=architecture

    )

    ax1[0, 2].bar(

        positions+offset,

        suppression_values,

        width,

        label=architecture

    )

    ax1[1, 0].bar(

        positions+offset,

        retention_values,

        width,

        label=architecture

    )

ax1[0, 0].set_title(
    "(a) Complex impedance estimation"
)

ax1[0, 0].set_ylabel(
    "Complex NRMSE (%)"
)

ax1[0, 1].set_title(
    "(b) Residual probe contamination"
)

ax1[0, 1].set_ylabel(
    "Residual RMS (µV)"
)

ax1[0, 2].set_title(
    "(c) Probe suppression"
)

ax1[0, 2].set_ylabel(
    "Suppression (dB)"
)

ax1[1, 0].set_title(
    "(d) Physiological 37 Hz preservation"
)

ax1[1, 0].set_ylabel(
    "Retained amplitude (%)"
)

ax1[1, 0].axhline(

    100,

    linestyle="--",

    color="black",

    linewidth=1

)

# E. Adaptive fast-mode utilisation

fast_usage_values = [

    results[name]["Integrated"][
        "Fast_usage"
    ]

    for name in scenario_names

]

ax1[1, 1].bar(

    scenario_names,

    fast_usage_values

)

ax1[1, 1].set_title(
    "(e) Adaptive fast-mode utilisation"
)

ax1[1, 1].set_ylabel(
    "Fast-mode usage (%)"
)

ax1[1, 1].set_ylim(
    0,
    105
)

# F. Notch comparison

notch_errors = [

    notch_results[name]["RMSE"]

    for name in scenario_names

]

integrated_errors = [

    results[name]["Integrated"][
        "Recovery_metrics"
    ]["Probe_free_RMSE"]

    for name in scenario_names

]

ax1[1, 2].bar(

    positions-0.18,

    notch_errors,

    0.36,

    label="Notch"

)

ax1[1, 2].bar(

    positions+0.18,

    integrated_errors,

    0.36,

    label="Integrated"

)

ax1[1, 2].set_title(
    "(f) Probe-free recording recovery"
)

ax1[1, 2].set_ylabel(
    "RMSE (µV)"
)

ax1[1, 2].legend(
    fontsize=8
)

for axis in [

    ax1[0, 0],

    ax1[0, 1],

    ax1[0, 2],

    ax1[1, 0],

    ax1[1, 2]

]:

    axis.set_xticks(

        positions,

        scenario_names

    )

for axis in ax1.flat:

    axis.grid(
        alpha=0.25
    )

ax1[0, 0].legend(
    fontsize=7
)

plt.tight_layout()

plt.savefig(

    "EXP10_Integrated_Robustness.pdf",

    bbox_inches="tight"

)

plt.savefig(

    "EXP10_Integrated_Robustness.png",

    dpi=300,

    bbox_inches="tight"

)

# ============================================================
# 28. FIGURE 2: DYNAMIC TRACKING
# ============================================================

fig2, ax2 = plt.subplots(

    3, 2,

    figsize=(14, 11)

)

for column, name in enumerate(
    ["S2", "S6"]
):

    scenario = scenarios[name]

    Z_ref = scenario["Z_true"]

    data = results[name]["Integrated"]

    fixed = results[name]["EXP09"][
        "Estimation"
    ]["Z_est"]

    fast = data["Estimation"][
        "Z_fast"
    ]

    adaptive = data["Estimation"][
        "Z_est"
    ]

    # Magnitude tracking.

    ax2[0, column].plot(

        t,

        abs(Z_ref)/1e3,

        "k--",

        linewidth=1.5,

        label="Ground truth"

    )

    for estimate, label in [

        (fast, "Fast"),

        (fixed, "Fixed slow"),

        (adaptive, "Adaptive")

    ]:

        ax2[0, column].step(

            update_times,

            abs(estimate)/1e3,

            where="post",

            label=label,

            alpha=0.85

        )

    ax2[0, column].set_title(

        f"{name}: Impedance magnitude"

    )

    ax2[0, column].set_ylabel(
        "Magnitude (kΩ)"
    )

    # Phase tracking.

    ax2[1, column].plot(

        t,

        np.angle(
            Z_ref,
            deg=True
        ),

        "k--",

        label="Ground truth"

    )

    for estimate, label in [

        (fast, "Fast"),

        (fixed, "Fixed slow"),

        (adaptive, "Adaptive")

    ]:

        ax2[1, column].step(

            update_times,

            np.angle(
                estimate,
                deg=True
            ),

            where="post",

            label=label

        )

    ax2[1, column].set_title(

        f"{name}: Impedance phase"

    )

    ax2[1, column].set_ylabel(
        "Phase (degrees)"
    )

    # Adaptive change indicator.

    indicator = data["Estimation"][
        "Indicator"
    ]

    mode = data["Estimation"][
        "Fast_mode"
    ]

    ax2[2, column].step(

        update_times,

        100*indicator,

        where="post",

        label="Change indicator"

    )

    ax2[2, column].axhline(

        100*HIGH_THRESHOLD,

        linestyle="--",

        label="High threshold"

    )

    ax2[2, column].axhline(

        100*LOW_THRESHOLD,

        linestyle=":",

        label="Low threshold"

    )

    for k in range(n_pairs-1):

        if mode[k]:

            ax2[2, column].axvspan(

                update_times[k],

                update_times[k+1],

                color="orange",

                alpha=0.10,

                label=(
                    "Fast mode"
                    if k == np.flatnonzero(
                        mode
                    )[0]
                    else None
                )

            )

    ax2[2, column].set_title(

        f"{name}: Adaptive mode switching"

    )

    ax2[2, column].set_ylabel(
        "Relative change (%)"
    )

    for row in range(3):

        axis = ax2[row, column]

        for transition in scenario[
            "Transitions"
        ]:

            axis.axvline(

                transition,

                color="gray",

                linestyle=":",

                alpha=0.6

            )

        axis.set_xlim(
            5,
            27
        )

        axis.set_xlabel(
            "Time (s)"
        )

        axis.legend(
            fontsize=8
        )

        axis.grid(
            alpha=0.25
        )

plt.tight_layout()

plt.savefig(

    "EXP10_Dynamic_Tracking.pdf",

    bbox_inches="tight"

)

plt.savefig(

    "EXP10_Dynamic_Tracking.png",

    dpi=300,

    bbox_inches="tight"

)

# ============================================================
# 29. FIGURE 3: EEG RECOVERY AND MODEL MISMATCH
# ============================================================

fig3, ax3 = plt.subplots(

    2, 3,

    figsize=(16, 9)

)

nominal = results["S1"][
    "Integrated"
]

mismatch = results["S6"][
    "Integrated"
]

# A. Raw nominal recording

ax3[0, 0].plot(

    t,

    nominal["Measured"]*1e6,

    label="Raw recording",

    linewidth=0.8

)

ax3[0, 0].plot(

    t,

    eeg_true*1e6,

    label="True EEG"

)

ax3[0, 0].set_xlim(
    5,
    5.5
)

ax3[0, 0].set_title(
    "(a) Probe-contaminated EEG"
)

# B. Nominal recovery

ax3[0, 1].plot(

    t,

    background*1e6,

    "k--",

    label="Probe-free recording"

)

ax3[0, 1].plot(

    t,

    nominal["Recovered"]*1e6,

    label="Integrated recovery",

    linewidth=0.8

)

ax3[0, 1].set_xlim(
    5,
    5.5
)

ax3[0, 1].set_title(
    "(b) Nominal electrode recovery"
)

# C. Recovery with model mismatch

ax3[0, 2].plot(

    t,

    background*1e6,

    "k--",

    label="Probe-free recording"

)

ax3[0, 2].plot(

    t,

    mismatch["Recovered"]*1e6,

    label="Integrated recovery",

    linewidth=0.8

)

ax3[0, 2].set_xlim(
    15,
    15.5
)

ax3[0, 2].set_title(
    "(c) Recovery under model mismatch"
)

for axis in ax3[0, :]:

    axis.set_xlabel(
        "Time (s)"
    )

    axis.set_ylabel(
        "Voltage (µV)"
    )

    axis.legend(
        fontsize=7
    )

# D. Residual during abrupt impedance change

residual_fixed = (

    results["S6"]["EXP09"]["Probe"]

    - results["S6"]["EXP09"][
        "Reconstructed"
    ]

)

residual_adaptive = (

    mismatch["Probe"]

    - mismatch["Reconstructed"]

)

ax3[1, 0].plot(

    t,

    residual_fixed*1e6,

    label="Fixed RC subtraction",

    alpha=0.7

)

ax3[1, 0].plot(

    t,

    residual_adaptive*1e6,

    label="Adaptive RC subtraction",

    linewidth=0.8

)

ax3[1, 0].axvline(

    10,

    linestyle="--",

    color="black"

)

ax3[1, 0].set_xlim(
    9,
    13
)

ax3[1, 0].set_title(
    "(d) Reconstruction lag during transition"
)

ax3[1, 0].set_xlabel(
    "Time (s)"
)

ax3[1, 0].set_ylabel(
    "Residual probe (µV)"
)

ax3[1, 0].legend(
    fontsize=7
)

# E. EEG spectral comparison

spectral_signals = {

    "True EEG": eeg_true,

    "Probe-free": background,

    "Raw": nominal["Measured"],

    "Notch": notch_results["S1"][
        "Recovered"
    ],

    "Integrated": nominal["Recovered"]

}

for label, signal in spectral_signals.items():

    frequencies, psd = welch(

        signal[evaluation_mask]*1e6,

        fs=fs,

        nperseg=7400,

        noverlap=3700

    )

    ax3[1, 1].plot(

        frequencies,

        10*np.log10(
            np.maximum(
                psd,
                1e-20
            )
        ),

        label=label

    )

ax3[1, 1].axvline(

    f0,

    linestyle="--",

    color="black",

    alpha=0.5

)

ax3[1, 1].set_xlim(
    0,
    70
)

ax3[1, 1].set_title(
    "(e) EEG spectral preservation"
)

ax3[1, 1].set_xlabel(
    "Frequency (Hz)"
)

ax3[1, 1].set_ylabel(
    "PSD (dB re 1 µV²/Hz)"
)

ax3[1, 1].legend(
    fontsize=7
)

# F. Physiological preservation

labels = [

    "Conventional",

    "Notch",

    "EXP06",

    "EXP09",

    "Integrated"

]

retentions = [

    results["S1"]["Conventional"][
        "Preservation"
    ]["Retention_percent"],

    notch_results["S1"][
        "Preservation"
    ]["Retention_percent"],

    results["S1"]["EXP06"][
        "Preservation"
    ]["Retention_percent"],

    results["S1"]["EXP09"][
        "Preservation"
    ]["Retention_percent"],

    results["S1"]["Integrated"][
        "Preservation"
    ]["Retention_percent"]

]

bars = ax3[1, 2].bar(

    labels,

    retentions

)

ax3[1, 2].bar_label(

    bars,

    fmt="%.2f",

    padding=3,

    fontsize=8

)

ax3[1, 2].axhline(

    100,

    color="black",

    linestyle="--"

)

ax3[1, 2].set_ylim(

    0,

    max(
        120,
        max(retentions)*1.15
    )

)

ax3[1, 2].tick_params(

    axis="x",

    rotation=20

)

ax3[1, 2].set_title(
    "(f) Physiological 37 Hz preservation"
)

ax3[1, 2].set_ylabel(
    "Recovered amplitude (%)"
)

for axis in ax3.flat:

    axis.grid(
        alpha=0.25
    )

plt.tight_layout()

plt.savefig(

    "EXP10_EEG_Recovery.pdf",

    bbox_inches="tight"

)

plt.savefig(

    "EXP10_EEG_Recovery.png",

    dpi=300,

    bbox_inches="tight"

)

# ============================================================
# 30. FIGURE 4: INDEPENDENT MONTE CARLO VALIDATION
# ============================================================

fig4, ax4 = plt.subplots(

    2, 3,

    figsize=(15, 8)

)

for row, name in enumerate(
    ["S2", "S6"]
):

    for column, metric, ylabel in [

        (
            0,
            "NRMSE",
            "Overall complex NRMSE (%)"
        ),

        (
            1,
            "dynamic",
            "Dynamic complex NRMSE (%)"
        ),

        (
            2,
            "residual",
            "Residual probe RMS (µV)"
        )

    ]:

        fixed = mc_results[name][
            "Fixed_"+metric
        ]

        adaptive = mc_results[name][
            "Adaptive_"+metric
        ]

        ax4[row, column].boxplot(

            [
                fixed,
                adaptive
            ]

        )

        ax4[row, column].set_xticks(

            [1, 2],

            [
                "Fixed",
                "Adaptive"
            ]

        )

        ax4[row, column].set_title(

            f"{name}: {metric}"

        )

        ax4[row, column].set_ylabel(
            ylabel
        )

        ax4[row, column].grid(
            alpha=0.25
        )

plt.tight_layout()

plt.savefig(

    "EXP10_Monte_Carlo.pdf",

    bbox_inches="tight"

)

plt.savefig(

    "EXP10_Monte_Carlo.png",

    dpi=300,

    bbox_inches="tight"

)

# ============================================================
# 31. EXPORT NUMERICAL RESULTS
# ============================================================

import csv

with open(

    "EXP10_Results.csv",

    "w",

    newline=""

) as file:

    writer = csv.writer(file)

    writer.writerow([

        "Scenario",

        "Description",

        "Architecture",

        "Overall_NRMSE_percent",

        "Stationary_NRMSE_percent",

        "Dynamic_NRMSE_percent",

        "Magnitude_RMSE_kOhm",

        "Phase_RMSE_deg",

        "EEG_RMSE_uV",

        "Residual_RMS_uV",

        "Probe_suppression_dB",

        "Probe_free_SNR_dB",

        "Physiological_retention_percent",

        "Physiological_phase_error_deg",

        "Fast_mode_usage_percent",

        "Accepted_parameters_percent"

    ])

    for name in scenario_names:

        for architecture in architecture_names:

            data = results[name][
                architecture
            ]

            im = data[
                "Impedance_metrics"
            ]

            rm = data[
                "Recovery_metrics"
            ]

            pm = data[
                "Preservation"
            ]

            writer.writerow([

                name,

                scenarios[name][
                    "Description"
                ],

                architecture,

                im["Overall_NRMSE"],

                im["Stationary_NRMSE"],

                im["Dynamic_NRMSE"],

                im["Magnitude_RMSE"],

                im["Phase_RMSE"],

                rm["EEG_RMSE"],

                rm["Residual_RMS"],

                rm["Suppression_dB"],

                rm["Probe_free_SNR"],

                pm["Retention_percent"],

                pm["Phase_error_deg"],

                data["Fast_usage"],

                data["Accepted_fraction"]

            ])

with open(

    "EXP10_Monte_Carlo_Results.csv",

    "w",

    newline=""

) as file:

    writer = csv.writer(file)

    writer.writerow([

        "Scenario",

        "Trial",

        "Fixed_NRMSE",

        "Adaptive_NRMSE",

        "Fixed_dynamic_NRMSE",

        "Adaptive_dynamic_NRMSE",

        "Fixed_residual_uV",

        "Adaptive_residual_uV"

    ])

    for name in ["S2", "S6"]:

        for k in range(n_trials):

            writer.writerow([

                name,

                k+1,

                mc_results[name][
                    "Fixed_NRMSE"
                ][k],

                mc_results[name][
                    "Adaptive_NRMSE"
                ][k],

                mc_results[name][
                    "Fixed_dynamic"
                ][k],

                mc_results[name][
                    "Adaptive_dynamic"
                ][k],

                mc_results[name][
                    "Fixed_residual"
                ][k],

                mc_results[name][
                    "Adaptive_residual"
                ][k]

            ])

# ============================================================
# 32. FINAL OUTPUT
# ============================================================

print("\n")
print("="*80)
print("EXP10 SIMULATION COMPLETED")
print("="*80)

print("Generated files:")

print("1. EXP10_Integrated_Robustness.pdf")
print("2. EXP10_Integrated_Robustness.png")

print("3. EXP10_Dynamic_Tracking.pdf")
print("4. EXP10_Dynamic_Tracking.png")

print("5. EXP10_EEG_Recovery.pdf")
print("6. EXP10_EEG_Recovery.png")

print("7. EXP10_Monte_Carlo.pdf")
print("8. EXP10_Monte_Carlo.png")

print("9. EXP10_Results.csv")
print("10. EXP10_Monte_Carlo_Results.csv")

plt.show()
