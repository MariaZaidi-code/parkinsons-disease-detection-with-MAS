# Voice Biomarkers in Parkinson's Speech

Original notes on what each interpretable measure means for Parkinson's disease
screening. Cites: Sakar et al. 2018 (UCI ID 470, CC BY 4.0) and
Little et al. 2007 (voice-based PD detection, uci ID 174).

## Pitch measures

Pitch is the highness or lowness of the voice. Parkinson's speech often shows
reduced pitch mean and a narrower pitch range, so the voice can sound flat or
monotone. The highest and lowest pitch in a recording capture that lost
pitch range.

## Jitter

Jitter is the small cycle-to-cycle variability in pitch frequency. A healthy
voice is steady from cycle to cycle, while a Parkinson's voice is often less
steady, so greater jitter reflects vocal instability. Several related
measures describe this steadiness in slightly different ways: how much the
pitch period changes between neighbouring cycles, on average over short
windows, and over longer stretches. In each case, higher values mean less
stable phonation.

## Shimmer

Shimmer is the cycle-to-cycle variability in loudness. A healthy voice keeps
a steady loudness, while a Parkinson's voice often wobbles in volume, so
elevated shimmer is associated with Parkinson's dysphonia. Related measures
average this loudness variability over short windows of three, five, or
eleven periods, and in decibels for the ear's own loudness scale. Higher
values mean a less steady loudness.

## Noise and harmony in the voice

Two measures describe how much noise sits inside the voice. The
noise-to-harmonics ratio rises when the voice gets breathier and noisier.
The harmonics-to-noise ratio moves the other way: lower values mean more
noise and less clear harmonic sound, which is typical of Parkinson's voices.

## Nonlinear dynamics

Three measures describe the complexity and control of the voice signal. One
measures how predictable the recurrence pattern of the signal is, another
tracks how fluctuations scale over time and relate to vocal fold control,
and a third measures how irregular the pitch periods are. In Parkinson's
speech these patterns tend to shift, reflecting less flexible voice control.

## Clinical note

This prototype is trained on hundreds of volunteers from a single clinic,
most of whom had Parkinson's, so it is a decision-support prototype rather
than a medical device. (Sakar et al. 2018; Little et al. 2007.)

## UCI 470 vocabulary (primary dataset)

The primary dataset (Sakar et al. 2018, UCI ID 470) uses different column
names than UCI 174, but the ideas are the same. Its jitter measures describe
local jitter percentage, absolute jitter in microseconds, and relative
perturbation averages; higher values mean less stable phonation. Its shimmer
measures describe local shimmer percentage, shimmer in decibels, and
amplitude perturbation quotients over short windows; elevated shimmer is
associated with Parkinson's dysphonia. Its harmonicity measures describe how
strongly the harmonics correlate with themselves, how much noise sits in the
voice, and the reverse of that noise measure. Its nonlinear dynamics measures
cover recurrence complexity, detrended fluctuation for vocal fold control,
and pitch period entropy, which rises when pitch becomes more irregular.
Its intensity measures describe the minimum, maximum, and average loudness,
since reduced loudness control can appear in Parkinson's speech.

Both vocabularies are cited to Sakar et al. 2018 (UCI 470) and Little et
al. 2007 (UCI 174).
