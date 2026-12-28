"""# Conventional and phase-coded lock-in analysis (EXP01-06)

Simulation-only analysis using synthetic EEG and a simplified Randles-type circuit. No patient data or hardware/clinical validation. Original research code provided by Akshaya Ridhi; packaging changes are described in CHANGELOG.md."""


# %% Analytical ETI and LTspice measurement reconstruction

import numpy as np
import matplotlib.pyplot as plt
from scipy import signal

# Reproducibility
rng = np.random.default_rng(42)

# Simulation parameters
fs = 1000
duration = 20
f0 = 37
Ip = 1e-9

t = np.arange(0, duration, 1/fs)
w0 = 2 * np.pi * f0

# ETI equivalent circuit
Rs = 10e3
Rct = 200e3
Cdl = 20e-9

# Analytical complex impedance
Z = Rs + Rct / (1 + 1j*w0*Rct*Cdl)

Zmag = np.abs(Z)
Zphase = np.angle(Z, deg=True)

# LTspice validated I/Q measurements
I_spice = 5.86246752638e-5
Q_spice = 4.98684442076e-5

Z_spice = 2 * (I_spice - 1j*Q_spice) / Ip

# Complex relative error
error = 100 * abs(Z_spice - Z) / abs(Z)

print("ANALYTICAL ETI REFERENCE")
print(f"Frequency: {f0} Hz")
print(f"Magnitude: {Zmag/1000:.4f} kOhm")
print(f"Phase: {Zphase:.4f} degrees")

print("\nLTSPICE I/Q RECONSTRUCTION")
print(f"Magnitude: {abs(Z_spice)/1000:.4f} kOhm")
print(f"Phase: {np.angle(Z_spice, deg=True):.4f} degrees")
print(f"Complex relative error: {error:.6f}%")

# Ideal steady-state ETI voltage
v_eti = Ip * np.real(Z * np.exp(1j*w0*t))

plt.figure(figsize=(9, 3))
plt.plot(t, v_eti*1e6)
plt.xlim(0, 0.15)
plt.xlabel("Time (s)")
plt.ylabel("ETI voltage (µV)")
plt.title("Reference ETI Response at 37 Hz")
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()


# %% EXP04: Synthetic EEG interference

# ==========================================
# EXP04: ETI ESTIMATION WITH EEG INTERFERENCE
# ==========================================

rng = np.random.default_rng(42)

# 1. Generate synthetic EEG
eeg = (
    15e-6 * np.sin(2*np.pi*2*t)
    + 10e-6 * np.sin(2*np.pi*6*t + 0.4)
    + 20e-6 * np.sin(2*np.pi*10*t + 0.8)
    + 8e-6 * np.sin(2*np.pi*22*t + 1.2)
    + 5e-6 * np.sin(2*np.pi*40*t + 0.6)
)

# 2. Generate power-line interference
mains = 50e-6 * np.sin(2*np.pi*50*t + 0.3)

# 3. Generate measurement noise
noise = rng.normal(0, 5e-6, len(t))

# 4. Construct the complete measured signal
x = v_eti + eeg + mains + noise

# 5. Synchronous reference signals
ref_i = np.cos(w0*t)
ref_q = np.sin(w0*t)

# 6. I/Q multiplication
mix_i = x * ref_i
mix_q = x * ref_q

# 7. Digital equivalent of the LTspice RC filter
tau = 0.159

b, a = signal.bilinear(
    [1],
    [tau, 1],
    fs=fs
)

def lowpass(x):
    stage1 = signal.lfilter(b, a, x)
    stage2 = signal.lfilter(b, a, stage1)
    return stage2

I_out = lowpass(mix_i)
Q_out = lowpass(mix_q)

# 8. Reconstruct complex impedance
Z_est = 2 * (I_out - 1j*Q_out) / Ip

mag_est = np.abs(Z_est)
phase_est = np.angle(Z_est, deg=True)

# 9. Exclude initial settling transient
valid = t >= 2

Z_mean = np.mean(Z_est[valid])

complex_bias = (
    100 * abs(Z_mean - Z) / abs(Z)
)

complex_nrmse = (
    100 * np.sqrt(
        np.mean(abs(Z_est[valid] - Z)**2)
    ) / abs(Z)
)

mag_rmse = np.sqrt(
    np.mean((mag_est[valid] - abs(Z))**2)
)

phase_error = np.angle(
    Z_est[valid] / Z, deg=True
)

phase_rmse = np.sqrt(
    np.mean(phase_error**2)
)

# 10. Print results
print("EXP04: CONTAMINATED SIGNAL ESTIMATION")
print("=" * 45)

print(f"True magnitude: {abs(Z)/1e3:.4f} kOhm")
print(f"Estimated magnitude: {abs(Z_mean)/1e3:.4f} kOhm")

print(f"True phase: {np.angle(Z, deg=True):.4f} deg")
print(f"Estimated phase: {np.angle(Z_mean, deg=True):.4f} deg")

print(f"Complex bias: {complex_bias:.4f}%")
print(f"Complex NRMSE: {complex_nrmse:.4f}%")

print(f"Magnitude RMSE: {mag_rmse/1e3:.4f} kOhm")
print(f"Phase RMSE: {phase_rmse:.4f} deg")

print(f"I average: {np.mean(I_out[valid])*1e6:.4f} uV")
print(f"Q average: {np.mean(Q_out[valid])*1e6:.4f} uV")


# %% EXP04: Consolidated figure

# ==========================================
# EXP04: CONSOLIDATED RESULTS FIGURE
# ==========================================

fig, ax = plt.subplots(2, 2, figsize=(12, 7))

# A. Underlying synthetic EEG
ax[0, 0].plot(t, eeg*1e6, linewidth=1)
ax[0, 0].set_xlim(0, 1)
ax[0, 0].set_title("(a) Synthetic EEG")
ax[0, 0].set_ylabel("Voltage (µV)")

# B. Complete contaminated signal
ax[0, 1].plot(
    t, x*1e6,
    linewidth=0.8,
    label="Measured signal"
)

ax[0, 1].plot(
    t, v_eti*1e6,
    linestyle="--",
    linewidth=1,
    label="True ETI response"
)

ax[0, 1].set_xlim(0, 0.3)
ax[0, 1].set_title("(b) Contaminated electrode voltage")
ax[0, 1].set_ylabel("Voltage (µV)")
ax[0, 1].legend(fontsize=8)

# C. Impedance magnitude estimation
ax[1, 0].plot(
    t, mag_est/1e3,
    linewidth=1,
    label="Estimated"
)

ax[1, 0].axhline(
    abs(Z)/1e3,
    linestyle="--",
    label="Ground truth"
)

ax[1, 0].set_xlim(0, 5)
ax[1, 0].set_title("(c) Impedance magnitude")
ax[1, 0].set_ylabel("Magnitude (kΩ)")
ax[1, 0].legend(fontsize=8)

# D. Impedance phase estimation
ax[1, 1].plot(
    t, phase_est,
    linewidth=1,
    label="Estimated"
)

ax[1, 1].axhline(
    np.angle(Z, deg=True),
    linestyle="--",
    label="Ground truth"
)

ax[1, 1].set_xlim(0, 5)
ax[1, 1].set_title("(d) Impedance phase")
ax[1, 1].set_ylabel("Phase (degrees)")
ax[1, 1].legend(fontsize=8)

for axis in ax.flat:
    axis.set_xlabel("Time (s)")
    axis.grid(alpha=0.25)

plt.tight_layout()

plt.savefig(
    "EXP04_Conventional_Lockin.pdf",
    bbox_inches="tight"
)

plt.savefig(
    "EXP04_Conventional_Lockin.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()


# %% EXP05 A-B: Frequency overlap and integration time

# ==========================================
# EXP05: LIMITATIONS OF CONVENTIONAL LOCK-IN
# ==========================================

rng5 = np.random.default_rng(123)

# ------------------------------------------
# A. Frequency overlap
# ------------------------------------------

A_interf = 20e-6
f_interf = np.linspace(25, 50, 251)

delta_f = np.abs(f_interf - f0)

H_diff = 1 / (
    1 + (2*np.pi*delta_f*tau)**2
)

error_theory = (
    100 * A_interf * H_diff / (Ip*abs(Z))
)

# Simulate selected interference frequencies
test_freqs = np.array([
    25, 30, 35, 36, 36.5,
    37, 37.5, 38, 39, 40, 50
])

error_sim = []

# Interference-free baseline
Z_clean = 2 * (
    lowpass(v_eti*ref_i)
    - 1j*lowpass(v_eti*ref_q)
) / Ip

for f in test_freqs:

    interference = A_interf * np.cos(
        2*np.pi*f*t + 0.4
    )

    x_test = v_eti + interference

    Z_test = 2 * (
        lowpass(x_test*ref_i)
        - 1j*lowpass(x_test*ref_q)
    ) / Ip

    # Isolate the interference-induced error
    err = 100 * np.sqrt(
        np.mean(
            abs(Z_test[valid] - Z_clean[valid])**2
        )
    ) / abs(Z)

    error_sim.append(err)

print("A. FREQUENCY OVERLAP")
print("-" * 45)

for f, err in zip(test_freqs, error_sim):
    print(f"{f:5.1f} Hz : {err:.4f}% error")


# ------------------------------------------
# B. Integration time versus noise and SNR
# ------------------------------------------

# Integer carrier cycles ensure coherence
cycles = np.array([4, 10, 20, 37, 74, 148])
T_values = cycles / f0

# Sampling rate divisible by probe frequency
fs_mc = 3700
trials = 300
sigma_n = 5e-6

rmse_mc = []
rmse_theory = []
snr_mc = []

print("\nB. INTEGRATION TIME AND SNR")
print("-" * 45)

for T in T_values:

    N = int(round(T * fs_mc))
    tt = np.arange(N) / fs_mc

    carrier = np.exp(1j*w0*tt)

    v = Ip * np.real(Z * carrier)

    noise_mc = rng5.normal(
        0, sigma_n, (trials, N)
    )

    # Coherent complex demodulation
    estimates = (
        2 * ((v + noise_mc) @ np.conj(carrier))
        / (N*Ip)
    )

    mse = np.mean(abs(estimates - Z)**2)

    err = 100 * np.sqrt(mse) / abs(Z)

    theoretical_err = (
        100 * 2*sigma_n
        / (Ip*abs(Z)*np.sqrt(N))
    )

    snr = 10*np.log10(abs(Z)**2 / mse)

    rmse_mc.append(err)
    rmse_theory.append(theoretical_err)
    snr_mc.append(snr)

    print(
        f"T={T:.3f} s | "
        f"NRMSE={err:.4f}% | "
        f"SNR={snr:.2f} dB"
    )


# %% EXP05 C: Corrected dynamic impedance simulation

# ==========================================
# EXP05(C): CORRECTED DYNAMIC ETI SIMULATION
# ==========================================

change_time = 5.0

Rct_dynamic = np.where(
    t < change_time, 200e3, 100e3
)

Z_true_dynamic = Rs + Rct_dynamic / (
    1 + 1j*w0*Rct_dynamic*Cdl
)

i_probe = Ip * np.cos(w0*t)

v_cap = np.zeros(len(t))

# Initialise capacitor in sinusoidal steady state
Z_parallel_initial = Rct / (
    1 + 1j*w0*Rct*Cdl
)

v_cap[0] = Ip * np.real(Z_parallel_initial)

dt = 1/fs

# Exact sinusoidal RC solution over each interval
for k in range(len(t)-1):

    Rk = Rct_dynamic[k]

    Zp = Rk / (1 + 1j*w0*Rk*Cdl)

    decay = np.exp(-dt/(Rk*Cdl))

    # Sinusoidal particular solution
    vp_now = Ip * np.real(
        Zp * np.exp(1j*w0*t[k])
    )

    vp_next = Ip * np.real(
        Zp * np.exp(1j*w0*t[k+1])
    )

    # Particular solution + natural response
    v_cap[k+1] = (
        vp_next
        + (v_cap[k] - vp_now)*decay
    )

# Total physical electrode voltage
v_dynamic = Rs*i_probe + v_cap

# Contaminated electrode voltage
x_dynamic = v_dynamic + eeg + mains + noise

# General two-stage low-pass filter
def lpf_tau(x_in, tau_value):

    bb, aa = signal.bilinear(
        [1], [tau_value, 1], fs=fs
    )

    y1 = signal.lfilter(bb, aa, x_in)

    return signal.lfilter(bb, aa, y1)

# Complex impedance estimator
def estimate_dynamic(x_in, tau_value):

    I = lpf_tau(x_in*ref_i, tau_value)
    Q = lpf_tau(x_in*ref_q, tau_value)

    return 2*(I - 1j*Q)/Ip

# Clean response for intrinsic tracking time
Z_slow_clean = estimate_dynamic(
    v_dynamic, 0.159
)

Z_fast_clean = estimate_dynamic(
    v_dynamic, 0.0318
)

# Contaminated response for estimation accuracy
Z_slow = estimate_dynamic(
    x_dynamic, 0.159
)

Z_fast = estimate_dynamic(
    x_dynamic, 0.0318
)

# Sustained 5% complex step-error criterion
def settling_time(z_est):

    final_Z = Z_true_dynamic[-1]

    step_size = abs(
        Z_true_dynamic[0] - final_Z
    )

    tolerance = 0.05 * step_size

    within = abs(z_est-final_Z) <= tolerance

    hold = int(0.2*fs)

    sustained = np.convolve(
        within.astype(int),
        np.ones(hold, dtype=int),
        mode="valid"
    ) == hold

    idx = np.flatnonzero(
        sustained &
        (t[:len(sustained)] >= change_time)
    )

    return (
        t[idx[0]] - change_time
        if len(idx) else np.nan
    )

print("CORRECTED EXP05(C)")
print("="*45)

print(
    f"Initial magnitude: "
    f"{abs(Z_true_dynamic[0])/1e3:.4f} kOhm"
)

print(
    f"Initial phase: "
    f"{np.angle(Z_true_dynamic[0], deg=True):.4f} deg"
)

print(
    f"Final magnitude: "
    f"{abs(Z_true_dynamic[-1])/1e3:.4f} kOhm"
)

print(
    f"Final phase: "
    f"{np.angle(Z_true_dynamic[-1], deg=True):.4f} deg"
)

steady = t >= 8

for name, clean, contaminated, tau_test in [
    ("Narrow filter", Z_slow_clean, Z_slow, 0.159),
    ("Wide filter", Z_fast_clean, Z_fast, 0.0318)
]:

    Z_final = Z_true_dynamic[-1]

    clean_error = 100*np.sqrt(
        np.mean(abs(clean[steady]-Z_final)**2)
    ) / abs(Z_final)

    noisy_error = 100*np.sqrt(
        np.mean(abs(contaminated[steady]-Z_final)**2)
    ) / abs(Z_final)

    print(f"\n{name}")

    print(
        f"Stage cutoff: "
        f"{1/(2*np.pi*tau_test):.3f} Hz"
    )

    print(
        f"Intrinsic tracking time: "
        f"{settling_time(clean):.4f} s"
    )

    print(
        f"Clean NRMSE: "
        f"{clean_error:.4f}%"
    )

    print(
        f"Contaminated NRMSE: "
        f"{noisy_error:.4f}%"
    )

    print(
        f"Estimated final magnitude: "
        f"{abs(np.mean(contaminated[steady]))/1e3:.4f} kOhm"
    )

    print(
        f"Estimated final phase: "
        f"{np.angle(np.mean(contaminated[steady]), deg=True):.4f} deg"
    )


# %% EXP05: Consolidated limitations figure

# ==========================================
# EXP05: CONSOLIDATED LIMITATIONS FIGURE
# ==========================================

fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))

# A. Frequency overlap
ax[0].plot(
    f_interf, error_theory,
    label="Analytical"
)

ax[0].scatter(
    test_freqs, error_sim,
    s=22, label="Simulation"
)

ax[0].axvline(
    f0, linestyle="--",
    color="gray", alpha=0.6
)

ax[0].set_title("(a) Frequency overlap")
ax[0].set_xlabel("Interference frequency (Hz)")
ax[0].set_ylabel("Complex error (%)")
ax[0].legend(fontsize=8)

# B. Integration time
ax[1].loglog(
    T_values, rmse_mc,
    "o-", label="Monte Carlo"
)

ax[1].loglog(
    T_values, rmse_theory,
    "--", label="Analytical"
)

ax[1].set_title("(b) Integration-time trade-off")
ax[1].set_xlabel("Integration time (s)")
ax[1].set_ylabel("Complex NRMSE (%)")
ax[1].legend(fontsize=8)

# C. Impedance tracking
ax[2].plot(
    t, abs(Z_true_dynamic)/1e3,
    "k--", label="Reference"
)

ax[2].plot(
    t, abs(Z_slow)/1e3,
    label="1 Hz stage cutoff"
)

ax[2].plot(
    t, abs(Z_fast)/1e3,
    alpha=0.8,
    label="5 Hz stage cutoff"
)

ax[2].set_xlim(4, 7)
ax[2].set_title("(c) Dynamic impedance tracking")
ax[2].set_xlabel("Time (s)")
ax[2].set_ylabel("Magnitude (kΩ)")
ax[2].legend(fontsize=8)

for axis in ax:
    axis.grid(alpha=0.25)

plt.tight_layout()

plt.savefig(
    "EXP05_Lockin_Limitations.pdf",
    bbox_inches="tight"
)

plt.savefig(
    "EXP05_Lockin_Limitations.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()


# %% EXP06: Balanced phase-coded lock-in

# ==========================================
# EXP06: PROPOSED PHASE-CODED LOCK-IN
# ==========================================

rng6 = np.random.default_rng(2026)

# ------------------------------------------
# 1. Simulation parameters
# ------------------------------------------

fs6 = 3700
samples_per_cycle = 100

cycles_per_chip = 10
chip_samples = cycles_per_chip * samples_per_cycle

guard_samples = samples_per_cycle

code_pattern = np.array([1, -1, 1, -1])

block_samples = len(code_pattern) * chip_samples

n_blocks = 20
N6 = n_blocks * block_samples

t6 = np.arange(N6) / fs6

carrier6 = np.exp(1j*w0*t6)

code6 = np.tile(
    np.repeat(code_pattern, chip_samples),
    n_blocks
)

T_block = block_samples / fs6

# Equal guard intervals for both estimators
valid6 = (
    np.arange(N6) % chip_samples
    >= guard_samples
)

# ------------------------------------------
# 2. Conventional electrode response
# ------------------------------------------

i_conv = Ip * np.real(carrier6)

v_conv = Ip * np.real(Z * carrier6)

# ------------------------------------------
# 3. Physical phase-coded electrode response
# ------------------------------------------

i_coded = Ip * code6 * np.real(carrier6)

Zp = Rct / (1 + 1j*w0*Rct*Cdl)

tau_eti = Rct*Cdl

v_cap6 = np.zeros(N6)

v_cap6[0] = Ip * np.real(Zp)

# Exact RC solution within each code interval
for start in range(0, N6, chip_samples):

    end = start + chip_samples

    idx = np.arange(start, end)

    c = code6[start]

    elapsed = (idx-start)/fs6

    particular = (
        Ip*c*np.real(Zp*carrier6[idx])
    )

    initial_error = (
        v_cap6[start] - particular[0]
    )

    v_cap6[idx] = (
        particular
        + initial_error*np.exp(
            -elapsed/tau_eti
        )
    )

    # Preserve capacitor voltage continuity
    if end < N6:

        next_particular = (
            Ip*c*np.real(Zp*carrier6[end])
        )

        v_cap6[end] = (
            next_particular
            + initial_error*np.exp(
                -(end-start)/(fs6*tau_eti)
            )
        )

v_coded = Rs*i_coded + v_cap6

# ------------------------------------------
# 4. Identical interference conditions
# ------------------------------------------

eeg6 = (
    15e-6*np.sin(2*np.pi*2*t6)
    + 10e-6*np.sin(2*np.pi*6*t6 + 0.4)
    + 20e-6*np.sin(2*np.pi*10*t6 + 0.8)
    + 8e-6*np.sin(2*np.pi*22*t6 + 1.2)
    + 5e-6*np.sin(2*np.pi*40*t6 + 0.6)
)

mains6 = 50e-6*np.sin(
    2*np.pi*50*t6 + 0.3
)

noise6 = rng6.normal(0, 5e-6, N6)

cofreq = 20e-6*np.cos(w0*t6 + 0.4)

background = eeg6 + mains6 + noise6

x_conv = v_conv + background + cofreq

x_coded = v_coded + background + cofreq

# ------------------------------------------
# 5. Block-wise coherent I/Q estimation
# ------------------------------------------

def block_estimate(x_in, coded=False):

    reference = np.conj(carrier6)

    if coded:
        reference = code6 * reference

    product = (
        x_in * reference * valid6
    ).reshape(n_blocks, block_samples)

    counts = valid6.reshape(
        n_blocks, block_samples
    ).sum(axis=1)

    return (
        2*np.sum(product, axis=1)
        / (Ip*counts)
    )

Z_conv6 = block_estimate(x_conv)

Z_coded6 = block_estimate(
    x_coded, coded=True
)

# Interference-free controls
Z_conv_clean = block_estimate(v_conv)

Z_coded_clean = block_estimate(
    v_coded, coded=True
)

# ------------------------------------------
# 6. Performance metrics
# ------------------------------------------

def metrics6(est):

    mean_Z = np.mean(est)

    bias = 100*abs(mean_Z-Z)/abs(Z)

    nrmse = 100*np.sqrt(
        np.mean(abs(est-Z)**2)
    )/abs(Z)

    mag_rmse = np.sqrt(
        np.mean((abs(est)-abs(Z))**2)
    )/1e3

    phase_rmse = np.sqrt(
        np.mean(
            np.angle(est/Z, deg=True)**2
        )
    )

    return {
        "Magnitude": abs(mean_Z)/1e3,
        "Phase": np.angle(mean_Z, deg=True),
        "Bias": bias,
        "NRMSE": nrmse,
        "Mag_RMSE": mag_rmse,
        "Phase_RMSE": phase_rmse
    }

m_conv = metrics6(Z_conv6)
m_coded = metrics6(Z_coded6)

print("EXP06: PHASE-CODED LOCK-IN")
print("="*50)

print(f"Reference magnitude: {abs(Z)/1e3:.4f} kOhm")
print(f"Reference phase: {np.angle(Z, deg=True):.4f} deg")
print(f"Estimation window: {T_block:.4f} s")
print(f"Retained samples: {100*np.mean(valid6):.1f}%")

for name, result in [
    ("CONVENTIONAL", m_conv),
    ("PROPOSED CODED", m_coded)
]:

    print(f"\n{name}")
    print("-"*35)

    print(f"Magnitude: {result['Magnitude']:.4f} kOhm")
    print(f"Phase: {result['Phase']:.4f} deg")
    print(f"Complex bias: {result['Bias']:.4f}%")
    print(f"Complex NRMSE: {result['NRMSE']:.4f}%")
    print(f"Magnitude RMSE: {result['Mag_RMSE']:.4f} kOhm")
    print(f"Phase RMSE: {result['Phase_RMSE']:.4f} deg")

improvement = (
    m_conv["NRMSE"]/m_coded["NRMSE"]
)

reduction = 100*(
    1-m_coded["NRMSE"]/m_conv["NRMSE"]
)

print("\nCOMPARATIVE PERFORMANCE")
print("-"*35)

print(f"NRMSE improvement: {improvement:.2f}x")
print(f"NRMSE reduction: {reduction:.2f}%")

print(
    f"Conventional clean NRMSE: "
    f"{metrics6(Z_conv_clean)['NRMSE']:.6f}%"
)

print(
    f"Coded clean NRMSE: "
    f"{metrics6(Z_coded_clean)['NRMSE']:.6f}%"
)

# ------------------------------------------
# 7. Frequency-overlap comparison
# ------------------------------------------

freq_sweep = np.linspace(25, 50, 251)

err_conv6 = []
err_coded6 = []

for f in freq_sweep:

    interference = 20e-6*np.cos(
        2*np.pi*f*t6 + 0.4
    )

    z1 = block_estimate(
        v_conv + interference
    )

    z2 = block_estimate(
        v_coded + interference,
        coded=True
    )

    # Isolate interference-induced error
    err_conv6.append(
        100*np.sqrt(
            np.mean(abs(z1-Z_conv_clean)**2)
        )/abs(Z)
    )

    err_coded6.append(
        100*np.sqrt(
            np.mean(abs(z2-Z_coded_clean)**2)
        )/abs(Z)
    )

idx37 = np.argmin(abs(freq_sweep-f0))

print("\nISOLATED CO-FREQUENCY INTERFERENCE")
print("-"*35)

print(
    f"Conventional error at 37 Hz: "
    f"{err_conv6[idx37]:.6f}%"
)

print(
    f"Coded error at 37 Hz: "
    f"{err_coded6[idx37]:.6f}%"
)


# %% EXP06: Consolidated results figure

# ==========================================
# EXP06: CONSOLIDATED RESULTS FIGURE
# ==========================================

fig, ax = plt.subplots(2, 2, figsize=(11, 7))

# A. Physical phase-coded response

ax[0, 0].plot(
    t6, v_coded*1e6,
    label="Physical ETI response",
    linewidth=1
)

ax[0, 0].plot(
    t6, code6*v_conv*1e6,
    "--", linewidth=0.8,
    label="Ideal coded response"
)

transition = chip_samples/fs6

ax[0, 0].axvspan(
    transition,
    transition + guard_samples/fs6,
    alpha=0.18,
    label="Guard interval"
)

ax[0, 0].set_xlim(
    transition-0.04,
    transition+0.08
)

ax[0, 0].set_title("(a) Electrode switching transient")
ax[0, 0].set_xlabel("Time (s)")
ax[0, 0].set_ylabel("Voltage (µV)")
ax[0, 0].legend(fontsize=8)

# B. Frequency-overlap comparison

ax[0, 1].plot(
    freq_sweep, err_conv6,
    label="Conventional"
)

ax[0, 1].plot(
    freq_sweep, err_coded6,
    label="Phase-coded"
)

ax[0, 1].axvline(
    f0, linestyle="--", alpha=0.5
)

ax[0, 1].set_title("(b) Interference sensitivity")
ax[0, 1].set_xlabel("Interference frequency (Hz)")
ax[0, 1].set_ylabel("Complex error (%)")
ax[0, 1].legend(fontsize=8)

# C. Complex impedance estimation

ax[1, 0].scatter(
    Z_conv6.real/1e3,
    Z_conv6.imag/1e3,
    label="Conventional", s=25
)

ax[1, 0].scatter(
    Z_coded6.real/1e3,
    Z_coded6.imag/1e3,
    label="Phase-coded", s=25
)

ax[1, 0].scatter(
    Z.real/1e3,
    Z.imag/1e3,
    marker="*", s=180,
    label="Ground truth"
)

ax[1, 0].set_title("(c) Complex impedance estimates")
ax[1, 0].set_xlabel("Real impedance (kΩ)")
ax[1, 0].set_ylabel("Imaginary impedance (kΩ)")
ax[1, 0].legend(fontsize=8)
ax[1, 0].set_aspect("equal", adjustable="datalim")

# D. Overall estimation performance

names = ["Conventional", "Phase-coded"]

values = [
    m_conv["NRMSE"],
    m_coded["NRMSE"]
]

bars = ax[1, 1].bar(names, values)

ax[1, 1].set_yscale("log")

ax[1, 1].bar_label(
    bars, fmt="%.4f%%", padding=4
)

ax[1, 1].set_ylim(
    min(values)/2,
    max(values)*2
)

ax[1, 1].set_title("(d) Overall estimation error")
ax[1, 1].set_ylabel("Complex NRMSE (%)")

for axis in ax.flat:
    axis.grid(alpha=0.25)

plt.tight_layout()

plt.savefig(
    "EXP06_Proposed_Phase_Coded_Lockin.pdf",
    bbox_inches="tight"
)

plt.savefig(
    "EXP06_Proposed_Phase_Coded_Lockin.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()
