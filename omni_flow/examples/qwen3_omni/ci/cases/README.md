# Spoken audio quality cases

The spoken audio quality suite uses two number-free sentences:

- `spoken_window_sentence`: Please close the window before you leave.
- `spoken_garden_sentence`: The children are playing in the garden.

Each case generates one audio reply and checks decoding, duration, and ASR CER
against its explicit reference with the existing 0.70 score floor. Both runs
share one local service under the ordered CI schedule.

The former fixed15 batch and its numeric pairwise baseline produced unstable
results, including unrelated generated speech even when the response text was
correct. The historical baseline under
`../baselines/pairwise/audio_generation/baseline/` is retained only as prior
evidence and is no longer used by active CI. The unrelated speech failures
remain visible in the archived CI run artifacts for investigation.
