# Project specification: Folk Audio → Carnatic Swara Transcription

## 1. Objective
Build a locally runnable Python prototype that accepts a recording of a single singer performing an Indian folk melody and produces an approximate, editable Carnatic swara transcription with timestamps and a tonic-relative pitch plot. Reuse pretrained compIAM pitch extraction rather than train an audio model. The core engineering problem is continuous pitch → discrete musical notation. Do not force the melody into a known raga.

This is an MVP, not a claim of musicological accuracy. Preserve the original pitch contour alongside the transcription so ornaments and nonstandard tuning are not lost.

## 2. Instructions to Codex
- Inspect the existing repository before making changes; preserve unrelated work. If empty, initialize the structure below.
- Implement a functioning end-to-end baseline first, not just scaffolding or pseudocode. Run tests and a synthetic demonstration before declaring success.
- Verify compIAM's actual installed/current API, supported Python versions, model identifier, output format, and weight-download instructions against its documentation/source. Do not invent APIs or silently substitute a different model. Record tested dependency versions and any installation limitations in README.
- Prioritize a simple, reproducible CPU workflow; GPU optional. Keep model downloads separate from ordinary unit tests. Do not require a paid API or cloud service.
- If compIAM or its weights cannot run in the environment, implement and test the independent contour-to-notation pipeline, provide an explicitly labeled optional pYIN fallback, and report the integration as unverified. Never claim a real-audio test passed unless it ran.
- Do not scrape archives or redistribute recordings/weights without checking permissions. No external training dataset is required for the initial baseline.

## 3. Scope
### Required
1. Load WAV/FLAC and optionally MP3 (document decoder requirements).
2. Extract predominant vocal F0 with compIAM (prefer its Carnatic FTA-Net model where supported).
3. Accept explicit Sa in Hz; optionally estimate tonic through a verified compIAM method. Manual override always wins.
4. Normalize F0 to cents relative to Sa, preserving octave and unvoiced frames.
5. Segment the pitch contour and infer approximate swaras without raga constraints.
6. Produce timestamped JSON, CSV, human-readable notation, and a pitch/transcription plot.
7. Provide a small local Streamlit UI plus a command-line interface.
8. Supply synthetic test fixtures and a documented evaluation path for real recordings.

### Not required initially
Neural network training, source separation beyond the chosen extractor, polyphonic transcription, lyrics, tala inference, exact gamaka notation, automatic raga classification, cloud deployment, full score alignment, mobile app, or corpus scraping. Do not block the MVP on these.

## 4. Architecture
```text
Audio file → audio loader → PitchExtractor (compIAM / explicit pYIN fallback)
                                 ↓
                       timestamped F0 + voiced mask
                                 ↓
               manual Sa or optional tonic estimation
                                 ↓
                         cents normalization
                                 ↓
               denoising + candidate note segmentation
                                 ↓
                    contour-aware swara decoder
                                 ↓
              notation + JSON/CSV + interactive plot
```
Support a direct contour CSV input to develop and evaluate the decoder independently of compIAM. Internal operations must use actual timestamps rather than assuming a fixed hop. Resampling or interpolation may be used explicitly when necessary, but never across long unvoiced gaps.

## 5. Data contracts
Use dataclasses or typed equivalents. All timestamps in seconds, frequencies in Hz, relative pitches in cents.

```python
@dataclass
class PitchTrack:
    time_s: np.ndarray
    f0_hz: np.ndarray       # NaN for unvoiced
    voiced: np.ndarray      # bool
    confidence: np.ndarray | None  # only if extractor supplies meaningful scores

@dataclass
class NoteEvent:
    start_s: float
    end_s: float
    pitch_class: int | None # 0–11; None for rest/unknown
    octave: int | None      # relative to supplied Sa
    swara: str              # canonical display label or REST/UNKNOWN
    alternatives: list[str]
    median_cents: float | None
    tuning_error_cents: float | None
    quality_score: float | None # heuristic, NOT calibrated probability
    ornament: str           # stable / glide / oscillatory / uncertain / rest
```
Keep pitch arrays aligned; time must be finite and strictly increasing. Treat nonpositive or nonfinite F0 as unvoiced. End times are exclusive; infer final frame duration from median hop or audio duration. Store raw F0 and normalized contour before smoothing. JSON must use null instead of NaN. Include schema version, input filename, tonic, tonic source, extractor, decoder, config, and warnings. CSV contour format: `time_s,f0_hz,voiced,confidence` (confidence optional).

## 6. Swara representation
Compute `cents = 1200 * log2(f0_hz / tonic_hz)` for voiced frames only. For nominal 12-tone pitch classes, `k = round(cents / 100)`, `octave, pitch_class = divmod(k, 12)`; use deterministic tie behavior. This is an approximate reference grid, not a claim that Carnatic intonation is equal-tempered.

| Semitones from Sa | Display label | Alternate identities |
|---:|---|---|
| 0 | S | |
| 1 | R1 | |
| 2 | R2 | G1 |
| 3 | G2 | R3 |
| 4 | G3 | |
| 5 | M1 | |
| 6 | M2 | |
| 7 | P | |
| 8 | D1 | |
| 9 | D2 | N1 |
| 10 | N2 | D3 |
| 11 | N3 | |

Do not pretend pitch alone resolves enharmonic swara identities. Canonical labels above are an arbitrary display convention; expose alternatives and let users edit. Store relative octave separately (0 = tonic octave, -1 = lower, +1 = higher); display e.g. `S'`, `S,` for upper/lower octaves. Rests are explicit. Do not use CTC blank as a musical rest. Durations in seconds are required; beat/tala durations are not inferred. A sustained note may display as `G2(0.80s)` rather than invented rhythmic notation.

## 7. Pitch extraction and tonic
Create a `PitchExtractor` interface returning PitchTrack. Implement compIAM adapter using verified documented API (see resources). Convert model-specific outputs to contract, including unvoiced encoding. Check time axis and units with a known signal. Preserve the extractor's actual temporal resolution. Lazy-load pretrained weights; cache models locally and expose helpful setup errors. pYIN via librosa may be used as a separately selected baseline for monophonic audio; label it in every output. Do not silently fallback. An extractor that returns only F0 must not fabricate confidence.

Tonic: require `--sa-hz` or explicit `--auto-tonic`; validate finite positive value. Auto-tonic is optional and potentially unreliable on short, unaccompanied folk melodies. Show candidate/result and warning; allow user correction and rerun decoder without re-extracting pitch. If unavailable or uncertain, request manual Sa instead of guessing silently. UI default is manual Sa with an editable example value (clearly labeled). Never impose raga constraints.

## 8. Decoder implementation
Implement two selectable modes using shared data contracts.

### A. Naive baseline (`quantize`)
Map each voiced frame to nearest semitone, group adjacent identical labels, represent unvoiced spans as rests, preserve octave. This deliberately simple baseline helps quantify improvements. No forced merging. Handle time gaps explicitly.

### B. Contour-aware baseline (`contour`, default)
Use interpretable heuristics, not a trained model. Suggested algorithm:
1. Split into voiced runs. Optionally bridge only short gaps (default <=30 ms) with interpolated pitch for decoding; retain original voiced mask. Long gaps stay rests.
2. Apply a short median filter (~30 ms) within voiced runs only; maintain raw contour. Avoid octave-jump correction unless isolated glitches are supported by neighboring frames; never erase sustained octave changes.
3. Compute local pitch slope, rolling dispersion and turning points using timestamps. Detect stable anchors (e.g. within ~35 cents of a nominal pitch, low slope, >=60 ms); thresholds configurable and deliberately provisional.
4. Use anchors, sustained pitch changes, and unvoiced gaps as candidate boundaries. For a brief monotonic glide between two anchors, treat the glide as transition rather than a series of independent notes. Assign boundaries consistently (e.g. midpoint of transition); retain timing uncertainty.
5. Detect oscillation candidates via repeated slope reversals and recurring pitch excursions within a local segment. If a coherent oscillation is surrounded by or returns to a stable anchor, propose the anchor swara for the phrase; flag `oscillatory`. Do NOT assume all oscillations represent their mean pitch or one fixed swara. If the intended anchor is ambiguous, use UNKNOWN or low quality and retain alternatives. Fast deliberate notes and gamakas can be fundamentally ambiguous from F0 alone.
6. For remaining voiced spans, use robust pitch summaries and nearest semitone to propose labels, keeping tuning deviation. Large deviations, unstable spans, ambiguous segmentation or missing context lower heuristic quality; do not fabricate calibrated probabilities. Never drop short notes solely by duration; merge only when transition evidence supports it. Preserve unresolved fragments as UNKNOWN.
7. Merge neighboring identical labels only when continuity supports it. Repeated same-pitch notes may be indistinguishable without articulation; optionally accept onset/amplitude evidence later. Document this limitation.
8. Return sorted non-overlapping events, including rests, spanning the analyzed interval. Retain each event's raw contour through its timestamps and provide a debug plot of anchor/boundary decisions.

Use config values in milliseconds/cents, not fixed frame counts. Put defaults in a typed config; expose the most useful parameters via CLI and UI. Keep implementation deterministic. A Viterbi/HMM or semi-Markov decoder can be added after the heuristic baseline, not as a prerequisite.

## 9. Interfaces
### CLI examples (implement these)
```bash
python -m swara_transcribe transcribe recording.wav --sa-hz 220 --extractor compiam --decoder contour --out outputs/demo
python -m swara_transcribe transcribe recording.wav --sa-hz 220 --extractor pyin --decoder quantize --out outputs/baseline
python -m swara_transcribe from-contour tests/fixtures/simple.csv --sa-hz 220 --decoder contour --out outputs/synthetic
python -m swara_transcribe demo --out outputs/demo
streamlit run app.py
```
`demo` generates a synthetic pitch contour and runs both decoders; no network or external audio needed. Example files must be generated by a reproducible command or committed. Output directories contain `transcription.json`, `notes.csv`, `notation.txt`, `contour.csv`, `pitch_plot.png`. Fail with descriptive errors and nonzero exit status on invalid input.

### UI
- Upload a recording or contour CSV; local processing, no external upload API.
- Audio player for original recording (if audio supplied).
- Extractor selection, manual tonic field, optional automatic tonic, decoder selector and advanced threshold controls.
- Interactive plot of raw and smoothed tonic-relative pitch versus time, note boundaries, and decoded note overlay; show uncertainty and octave clearly. Use Plotly or equivalent. Plot unvoiced gaps honestly.
- Display editable notes table (swara label/alternative, octave, start/end times), validate edits, and regenerate notation/downloads from edited events. Keep original predictions separately. Label any quality scores as heuristic. If audio syncing/region playback is difficult, basic audio playback is sufficient; do not block core workflow.
- Cache extraction by file content and extractor settings; changing Sa or decoding thresholds should not rerun audio extraction. Provide export buttons and clear error messages.

## 10. Repository structure (suggested)
```text
README.md
pyproject.toml
app.py
src/swara_transcribe/
  __init__.py
  __main__.py
  cli.py
  types.py
  audio.py
  pitch.py
  tonic.py
  notation.py
  decoder.py
  export.py
  evaluate.py
  synthetic.py
tests/
  fixtures/
  test_notation.py
  test_decoder.py
  test_pitch_adapter.py
  test_exports.py
  test_cli.py
outputs/                 # gitignored
```
Use NumPy, SciPy, librosa (optional fallback), compIAM (optional extra), matplotlib, Streamlit and Plotly as appropriate. Use pytest. Prefer compatible dependency ranges and provide reproducible tested install commands. If compIAM dependencies conflict with UI dependencies, document separate environments and contour CSV interchange rather than blocking the prototype.

## 11. Tests and evaluation
Generate deterministic synthetic fixtures, with exact event labels/times where meaningful. Unit tests must cover:
- Sa=220 Hz and F0=220/440/110 Hz → S in octaves 0/+1/-1; semitone mappings and aliases; tonic transposition invariance.
- Straight sustained note sequence with rests, irregular timestamps, short valid notes, long gaps, missing/zero F0, and isolated glitches.
- A monotonic transition between stable notes: contour decoder should avoid emitting every intermediate pitch as a separate note.
- An anchored oscillatory fixture: contour decoder should produce fewer spurious notes than naive quantization; ambiguous unanchored oscillation should not be treated as confidently correct. Synthetic tests demonstrate algorithm behavior, not real gamaka recognition.
- Repeated same-pitch notes with and without an observable separation; document ambiguity when no separation exists.
- JSON validity, timestamp ordering, non-overlap, deterministic exports, CLI smoke test and clean errors. Mock compIAM for unit tests; mark real-model integration test optional and report whether executed.
- Optional pYIN smoke test using a generated tone; does not validate compIAM performance.

Implement an evaluation script taking predicted and reference note sequences (CSV/JSON). Compute swara error rate = (substitutions + insertions + deletions)/reference note count using edit distance; state whether rests and octaves count. Support pitch-class-only scoring to avoid penalizing unresolvable aliases. For timed annotations, optionally compute onset/offset accuracy with configurable tolerance. Handle empty references explicitly. Compare naive and contour modes on identical examples. Report metrics separately for synthetic and real data; never claim synthetic performance generalizes.

## 12. Future ML extension (design for it; do not implement before MVP works)
If the heuristic approach fails on real ornamented phrases, train a small BiLSTM + CTC on pre-extracted contour features: cents, first/second differences, voicing, optional energy/onset. Output pitch classes and separate rest/blank semantics; preserve octave either with a bounded octave-aware token vocabulary or a separate aligned head. CTC uses ordered swara sequences, not necessarily note-level timestamps, but requires matching audio passages and notation with repetitions resolved. Recover event timings from alignments and validate independently. Use composition- and singer-disjoint splits, fit normalization on training data only, avoid imposing classical raga priors on folk recordings. Consider HMM/semi-Markov baseline first. Fine-tune on consented, manually annotated folk examples only after measuring baseline errors. Only fine-tune pitch extraction if F0 itself fails. Do not choose a fixed data requirement before measuring learning curves.

Potential data/resources (verify access, licenses and exact annotation formats):
- compIAM: https://github.com/MTG/compIAM ; https://mtg.github.io/compIAM/
- State-based melodic transcription reference: https://mtg.github.io/IAM-tutorial-ismir22/melodic_analysis/melodic-transcription.html (raga-dependent; inspiration, not a required dependency)
- Carnatic Varnam Dataset: https://zenodo.org/records/7726167
- Saraga: https://mtg.github.io/saraga/

## 13. Acceptance criteria and delivery
A fresh user can install the documented core environment, run the offline synthetic demo, see notation plus plot, and run pytest. The UI and CLI share one decoder implementation. A user with working compIAM weights can submit real audio and receive approximate notation without training a model. If real compIAM inference cannot be verified, deliver the working contour pipeline and fallback, document the exact blocker and reproduction steps, and mark that criterion incomplete. Include README with setup, commands, architecture, limitations, test results, sample exports, and a short list of next experiments. Clearly distinguish implemented, tested, and unverified functionality.

Start by implementing the data contracts, synthetic fixtures and decoder, then CLI/exports, extractor integration and UI. Run tests after each stage. Finish with a concise report of files changed, commands executed, results, and remaining blockers. Do not stop at planning.
