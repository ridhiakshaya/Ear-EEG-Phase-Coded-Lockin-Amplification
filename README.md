# Phase-Coded I/Q Lock-In Amplification for Continuous Electrode-Tissue Impedance Estimation in Ear-EEG

**Akshaya Ridhi** | Electrical and Electronics Engineering, Dayananda Sagar College of Engineering, Bengaluru

Independent research submission task (2026). This repository contains the Python experiments and LTspice schematic sources supporting a simulation-level investigation of continuous electrode-tissue impedance (ETI) monitoring. It is not a published paper, a clinically validated device, or a human EEG dataset.

## Research motivation

Changes in electrode contact can affect dry ear-EEG recordings. A low-frequency impedance probe may overlap the physiological signal band, so narrowband filtering alone cannot reliably distinguish the probe from unrelated interference at the same carrier frequency. This study investigates balanced bipolar phase coding, quadrature lock-in detection, and a transient-aware coherent estimator that can reject a stationary co-frequency tone under the assumed signal model.

The equivalent circuit is a series resistance in series with a parallel charge-transfer resistance and double-layer capacitance (a simplified Randles-type model):

```math
Z(j\omega) = R_s + \frac{R_{ct}}{1 + j\omega R_{ct}C_{dl}}
```

| Baseline simulation parameter | Value |
| --- | ---: |
| Series resistance, Rs | 10 kΩ |
| Charge-transfer resistance, Rct | 200 kΩ |
| Double-layer capacitance, Cdl | 20 nF |
| Probe frequency | 37 Hz |
| Peak simulated current | 1 nA |
| Analytical impedance magnitude | 153.9345 kΩ |
| Analytical phase | -40.3846° |

The parameters are illustrative circuit-model values, not measurements from a person.

## Methodology

1. Establish the analytical complex impedance and reconstruct it from recorded LTspice I/Q averages.
2. Examine conventional lock-in detection under synthetic EEG, mains interference and noise.
3. Quantify frequency overlap, integration time, filter bandwidth and dynamic tracking trade-offs.
4. Apply a balanced phase-coded excitation and discard switching guard intervals from the impedance-estimation window.
5. Evaluate adaptive fast/slow integration, RC-model probe subtraction and balanced-code optimisation.
6. Compare integrated architectures under simulated contact changes and model mismatch using paired trials and bootstrap intervals.

![Original phase-coded estimator comparison](results/original_figures/exp06_phase_coded_comparison_01.png)

## Original recorded results

These figures are extracted from the submission report and original saved notebook outputs. Except where specifically noted in the verification section, they are not newly recomputed.

### Conventional validation and phase coding

| Metric | Conventional | Balanced phase-coded |
| --- | ---: | ---: |
| Complex NRMSE with matched synthetic contamination | 13.0472% | 1.6915% |
| Complex bias | 13.0333% | 0.0746% |
| Magnitude RMSE | 10.0348 kΩ | 1.8779 kΩ |
| Phase RMSE | 6.2780° | 0.6710° |

- **87.04% relative reduction in complex NRMSE**, or 7.71× lower error, for the specified EXP06 synthetic contamination including a stationary 37 Hz interferer. Both estimators use a 1.0811 s window, the same excitation current and 90% retained samples.
- The ideal circuit reconstruction from recorded LTspice mixer measurements has 0.002918% complex relative error.
- Exact co-frequency cancellation applies to the ideal stationary model; phase coding creates sidebands and can increase the random error contribution. In EXP06 the random component increased from about 0.60% to 1.69%, despite reducing bias.
- The EXP08 RC-model probe subtraction retained 100.17% of the modeled 37 Hz physiological amplitude, compared with 0.03% for notch filtering, under the stated synthetic conditions. Amplitude retention does not by itself guarantee waveform recovery.

### Final integrated experiments (EXP11)

Mean results for two simulated dynamic scenarios (S2, S6; 100 paired trials per scenario), reproduced from the final report. The selected EXP09 code is `+--+`.

| Code | Window controller | Overall complex NRMSE | Stationary NRMSE | Dynamic NRMSE | Residual probe RMS |
| --- | --- | ---: | ---: | ---: | ---: |
| EXP06 | Fixed slow | 7.658% | 3.189% | 19.193% | 10.384 µV |
| EXP06 | Percentage | 6.387% | 3.970% | 13.444% | 9.589 µV |
| EXP06 | Noise-aware | 6.201% | 3.189% | 14.586% | 9.430 µV |
| EXP09 | Fixed slow | 7.593% | 2.857% | 19.282% | 10.341 µV |
| EXP09 | Percentage | 6.296% | 3.723% | **13.296%** | 9.521 µV |
| EXP09 | Noise-aware | **6.085%** | **2.857%** | 14.567% | **9.338 µV** |

The noise-aware configuration has the lowest mean overall error in this comparison, not the lowest dynamic error. The percentage controller tracks some changes better and the ranking depends on the stationary/dynamic mix, interference, and model assumptions.

## Repository contents

```text
notebooks/       Four cleaned, sequential Jupyter notebooks
scripts/         Equivalent Python scripts exported from the notebooks
ltspice/         Three original .asc LTspice schematic sources
results/
  original_figures/   Original generated notebook figures
  original_outputs/   Original saved terminal output (local path removed)
  reproduced/         Packaging rerun evidence (EXP01-08)
requirements.txt
README.md
CHANGELOG.md
```

| File stem (.ipynb or .py) | Experiments |
| --- | --- |
| `01_Conventional_and_Phase_Coded_Lockin` | Analytical/circuit reconstruction, EXP04, EXP05, EXP06 |
| `02_Adaptive_Recovery_and_Code_Optimisation` | EXP07, EXP07B, EXP08, EXP09 |
| `03_Integrated_Architecture_EXP10` | EXP10 integrated architecture comparison |
| `04_Noise_Adaptive_Validation_EXP11` | Final executed EXP11 revision, 100 paired trials per scenario |

The LTspice files are the author's actual supplied schematic sources. The file named `Exp1_ETI_AC_Analysis.asc` is preserved as supplied, with a transient directive in its saved state; it is not a separate verified AC-sweep run. The Python analytical reconstruction uses recorded mixer averages, rather than launching LTspice or loading raw waveform files. For circuit inspection, open the provided `.asc` files with LTspice. No simulator cache or raw data is necessary for the Python experiments.

## Running the Python experiments

The original notebook metadata records Python 3.14.3. The requirements specify compatible package minimums; exact original package versions were not recorded. Python-generated input data is synthetic and does not require external downloads.

From the repository root, create/activate a Python virtual environment, then:

```bash
python -m pip install -r requirements.txt
jupyter lab
```

Open the four notebooks in numerical order and run each from top to bottom. Use a fresh kernel for each notebook. Alternatively, run the scripts in a separate output directory so regenerated figures and CSVs are not mixed with archived evidence:

```bash
mkdir generated
cd generated
python ../scripts/01_Conventional_and_Phase_Coded_Lockin.py
python ../scripts/02_Adaptive_Recovery_and_Code_Optimisation.py
python ../scripts/03_Integrated_Architecture_EXP10.py
python ../scripts/04_Noise_Adaptive_Validation_EXP11.py
```

When running scripts in an interactive environment, close figure windows to continue when needed. EXP09-11 include computationally heavier searches or Monte Carlo runs and may take substantial time. Seeds, trial counts, and original numerical parameters are retained.

## Verification and limitations

- All exported Python cells and scripts were syntax-checked. The cleaned conventional/coded EXP01-06 script was rerun successfully and reproduced the original EXP06 error reduction (13.0472% to 1.6915%). EXP07, EXP07B and EXP08 also executed successfully.
- Original aggregate outputs and 21 figures are retained, with incomplete and superseded variants excluded. The older EXP05 dynamic tracking plot has been replaced in the execution flow by the corrected calculation, and the earlier unexecuted EXP11 draft is not part of the finalized repository.
- EXP09-11 full optimisation/Monte Carlo experiments and LTspice circuits were not independently rerun as part of the packaging step; the saved results are evidence from the original work, not a fresh replication.
- The model assumes a simplified linear RC interface and synchronous reference. Finite changes in impedance, variable interference, ADC headroom, calibration, code-correlated signals, and electrode model mismatch can affect results. A single-frequency probe does not independently identify all three RC model parameters.
- No real EEG recordings, patient exposure, circuit fabrication or clinical validation were undertaken. The simulated 1 nA excitation does not establish electrical safety for any human-connected device.

## Research credit and status

Akshaya Ridhi, *Phase-Coded I/Q Lock-In Amplification for Continuous Electrode-Tissue Impedance Estimation in Ear-EEG*, independent research submission task, 2026 (unpublished).

The manuscript and assignment prompt are not redistributed here. Relevant references and the full derivation are in the submission report. Before public release, confirm that the submission terms allow code/results to be shared and select a code license if appropriate.
