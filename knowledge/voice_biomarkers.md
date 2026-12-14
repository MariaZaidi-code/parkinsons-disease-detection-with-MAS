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


## UCI 470 vocabulary (primary dataset)

The primary dataset (Sakar et al. 2018, UCI ID 470) uses different column
names than UCI 174. The LLM view for 470 consists of these interpretable
measures:

### Jitter (frequency perturbation)
- locPctJitter - local jitter percentage; cycle-to-cycle frequency variability.
- locAbsJitter - local absolute jitter in microseconds.
- rapJitter, ppq5Jitter - relative average perturbation and 5-point
  perturbation quotient; ddpJitter - difference of differences of periods.
  Higher values = less stable phonation, a known PD sign.

### Shimmer (amplitude perturbation)
- locShimmer - local shimmer percentage; locDbShimmer - shimmer in dB.
- apq3Shimmer, apq5Shimmer, apq11Shimmer - amplitude perturbation quotients
  over 3/5/11 periods; ddaShimmer - difference of differences of amplitudes.
  Elevated shimmer is associated with PD dysphonia.

### Harmonicity
- meanAutoCorrHarmonicity - mean auto-correlation of the harmonics.
- meanNoiseToHarmHarmonicity (NHR-like) - noise-to-harmonics ratio; higher =
  more noise. meanHarmToNoiseHarmonicity (HNR-like) - harmonics-to-noise
  ratio; lower HNR is typical of PD.

### Nonlinear dynamics
- RPDE - recurrence period density entropy; signal complexity.
- DFA - detrended fluctuation analysis; vocal fold control.
- PPE - pitch period entropy; increased entropy reflects irregular pitch.

### Intensity
- minIntensity, maxIntensity, meanIntensity - vocal intensity range (dB);
  reduced intensity control can appear in PD speech.

Both vocabularies are cited to Sakar et al. 2018 (UCI 470) and Little et
al. 2007 (UCI 174).