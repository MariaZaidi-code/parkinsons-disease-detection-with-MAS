# Voice Biomarkers in Parkinson's Speech

Original notes on what each interpretable measure means for Parkinson's disease
screening. Cites: Sakar et al. 2018 (UCI ID 470, CC BY 4.0) and
Little et al. 2007 (voice-based PD detection, uci ID 174).

## Pitch measures
- MDVP:Fo(Hz) — average fundamental frequency. PD speech often shows reduced
  pitch mean and range (Little et al. 2007).
- MDVP:Fhi(Hz) / MDVP:Flo(Hz) — highest / lowest pitch. Reduced vocal pitch
  range (monopitch) is a known PD sign.

## Jitter (frequency perturbation)
- MDVP:Jitter(%) / MDVP:Jitter(Abs) — cycle-to-cycle frequency variability.
  Increased jitter reflects vocal instability in PD.
- MDVP:RAP, MDVP:PPQ — perturbation quotients; Jitter:DDP — difference of
  differences of periods. Higher values indicate less stable phonation.

## Shimmer (amplitude perturbation)
- MDVP:Shimmer / MDVP:Shimmer(dB) — amplitude variability between cycles.
- Shimmer:APQ3 / APQ5 / MDVP:APQ / Shimmer:DDA — amplitude perturbation
  quotients. Elevated shimmer is associated with PD dysphonia.

## Noise-to-harmonics
- NHR — noise-to-harmonics ratio; higher = more noise in the voice signal.
- HNR — harmonics-to-noise ratio; lower HNR (higher NHR) is typical of PD.

## Nonlinear dynamics
- RPDE — recurrence period density entropy; measures signal complexity.
- DFA — detrended fluctuation analysis; correlates with vocal fold control.
- PPE — pitch period entropy; increased entropy reflects irregular pitch.

## Clinical note
This prototype is trained on 252 subjects (188 PD, 64 healthy) from a single
clinic, ~75% PD prevalence. It is a decision-support prototype, not a medical
device. (Sakar et al. 2018; Little et al. 2007.)
