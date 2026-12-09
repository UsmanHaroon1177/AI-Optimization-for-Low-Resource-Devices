# On-device memory: measured, and the Whisper fix

## 1. Summary

A screening on the phone used far more memory than its model files suggest. After tapping **Next** the app loaded Whisper (the voice-note model) for everyone, whether or not they recorded anything, and Whisper's worker was never closed. That alone held about 1.3 GB, on top of the 250 MB symptom-text model that loads later.

Whisper now loads only when a voice note is recorded, and it is closed before the symptom-text model loads, so the two are never in memory together.

| Screening (models already downloaded) | Before: peak | After: peak | Before: held after the result | After: held after the result |
|---|---|---|---|---|
| Photo + typed or tapped symptoms (no voice note) | 2,191 / 3,025 / 2,916 MB | **1,016 / 1,014 / 1,004 MB** | 1,561 / 1,569 / 2,328 MB | **390 / 387 / 384 MB** |
| Photo + voice note + typed symptoms | 2,364 / 2,319 / 2,855 MB | 2,046 / 2,298 / 3,516 MB | 1,291 / 1,299 / 1,288 MB | **459 / 456 / 647 MB** |

Three runs each, before = `main` at ca7e1e6, after = this change (#13). Analysis time without a voice note is unchanged (about 1.5 s). With a voice note it went from 5.1 / 5.1 / 6.2 s to 6.3 / 6.0 / 6.3 s, about 0.7 s slower in typical runs: Whisper now starts loading when recording starts instead of on **Next**, so it can still be loading when **Run Analysis** is tapped.

**Not fixed:** loading Whisper itself still briefly needs 1.2 to 3.5 GB (section 5), so screenings with a voice note still peak about where they did.

## 2. How it was measured

- **Browser:** Playwright's Chromium (headless), emulating a Pixel 7, against the production build (`vite preview` on `:4173`, the API from the Docker stack). Windows 11, 16 logical processors, 15.3 GB RAM.
- **What is counted:** the private memory of **every** process of that browser (page, workers, GPU, network), summed, sampled every 100 ms. "Peak" is the highest sample from tapping **Next** to 5 s after the result. "Held after the result" is the last sample, 5 s after the result.
- **Models already on the device:** each measured run reuses one browser profile; a first, unmeasured run downloads the models. Run-to-run differences come mostly from when the browser's garbage collector runs.
- **Flow:** choose *This phone*, add a lesion photo, **Next**, (for the voice rows) record a 5 s voice note, type a symptom sentence, **Run Analysis**.

This is desktop Chromium, not a phone. Mobile Chrome's WebAssembly memory behaves broadly alike, but these are not phone measurements, and a physical phone is still untested.

**Reproduce:** `e2e/memory/measure-memory.mjs` (Windows only). With the e2e setup running:

```
cd e2e
MEMORY_BROWSER_PATH=<a Chromium chrome.exe that is not your everyday browser> node memory/measure-memory.mjs --runs 3
MEMORY_BROWSER_PATH=... E2E_AUDIO=<a WAV file> node memory/measure-memory.mjs --runs 3 --voice
```

A full Chrome binary also counts its GPU and utility processes, so its figures run higher than the headless figures above (about 1.18 GB peak for the fixed photo + text path, 256 MB idle). Compare before and after with the same browser.

## 3. The changes

| Change | Where | Why |
|---|---|---|
| Whisper no longer loads after **Next** | `pages/ScreeningPage.jsx` (`goToVoice`) | It needs well over 1 GB once loaded, and many people never record a voice note |
| Whisper starts loading when recording starts | `ScreeningPage.jsx` (`startVoice`) | Only people who record pay for it, and it is usually loaded by the time they tap **Run Analysis** |
| Whisper's files are downloaded after **Next**, without loading the model (added after #13, section 7) | `ScreeningPage.jsx` (`goToVoice`), `ondevice/asr.js` (`prefetchAsr`), `asr.worker.js` (`prefetch` message) | So a voice note recorded later with no signal is still transcribed on the phone. Storing the files takes little memory; the worker closes when the download ends, unless a voice note needs the model by then |
| Whisper's worker is closed before the symptom-text model loads | `ondevice/asr.js` (`releaseAsr`), `finishOnDevice` | The two models are never in memory together. The files stay in Cache Storage, so the next voice note loads from disk, not the network |
| Whisper's worker is closed when leaving the screening page | `ScreeningPage.jsx` (unmount effect) | A recording that was never analysed no longer leaves the model in memory |
| Cached Whisper files are read in one go | `ondevice/asr.worker.js` | With a progress callback, transformers.js streams each file in small pieces into a buffer, leaving a whole file's worth of pieces for the garbage collector. Files already downloaded have no progress to report |

The symptom-text worker was already closed after every use (`ondevice/symptomText.js`). The 14 MB skin model stays loaded, which is cheap.

## 4. Tests

- `client/src/__tests__/asrRelease.test.js` (11 tests): the worker is closed; the next voice note starts a fresh one; a waiting call is rejected instead of hanging; releasing twice, or with nothing loaded, is safe; a late reply from a closed worker cannot answer a newer call. The file download asks the worker for the files only and closes it afterwards, unless a voice note or transcription started meanwhile; leaving the page during the download rejects it.
- `e2e/tests/ondevice.spec.js`: without a voice note, every Whisper worker (the file download) is closed by the time the result shows.
- `e2e/tests/whisper.spec.js`: with a voice note, it is transcribed on the device and every Whisper worker is closed by the time the result shows.

## 5. Still open: loading Whisper

Loaded on its own, Whisper (330 MB of int8 files) settles at about 1.2–1.3 GB, but some loads briefly reach 2–3.5 GB, all inside the page's own process. Each run lands in one of these two modes, whatever ONNX Runtime setting is used:

| Setting tried (Whisper loaded on its own) | Runs | Settled memory after loading |
|---|---|---|
| Default | 6 | 1,288 to 3,439 MB |
| Memory arena and memory pattern off | 3 | 1,296 to 2,667 MB |
| One thread instead of four | 3 | 1,265 to 3,392 MB |
| Basic graph optimisation | 2 | 1,288 to 2,769 MB |
| No weight prepacking | 4 | 1,194 to 3,322 MB |

So the spikes are copies of the model files in JavaScript memory that the garbage collector has not freed yet, not ONNX Runtime's own allocations. The likely cause is that transformers.js reads the encoder and decoder files into memory and builds both sessions at the same time. Possible next steps:

1. Build the encoder and decoder sessions one after the other, dropping each file's bytes before the next.
2. Hand ONNX Runtime the files without a JavaScript copy, if the browser build supports it.
3. Measure on a real 3–4 GB phone. Mobile Chrome may collect garbage sooner, or end the tab instead.

## 7. Follow-up: Whisper's files are downloaded again, without loading the model

**Problem found in QA after #13.** Before #13, the first on-device screening loaded Whisper on **Next**, which also downloaded and cached its files. #13 stopped that load, and with it the download. So someone who had only screened by photo and text, and later recorded a voice note with no signal, got no on-device transcription. The audio still went to the server later.

**Change.**
- After **Next** (when online), a worker downloads Whisper's files into Cache Storage, in resumable pieces, without loading the model.
- When a voice note starts during that download, the model load waits for the same download instead of starting a second one.
- At **Run Analysis** and when the screening page closes, Whisper is released only if the model was loaded. A download-only worker carries on in the background (little memory) and closes itself when done. On a slow phone connection the download can take minutes. Without this, it would be cut off at every screening.

**Measured.** Full Chrome build (`MEMORY_BROWSER_PATH`), photo + typed symptoms, `main` at ed81aec (#13) vs this change. "Whisper cached" is checked in Cache Storage after the run:

| | Peak | Held after the result | Analysis | Whisper cached |
|---|---|---|---|---|
| First screening (empty profile), before | 1,603 / 1,576 MB | 707 / 635 MB | 3.6 / 3.5 s | **no** |
| First screening (empty profile), after | 1,587 / 1,594 MB | 649 / 699 MB | 4.9 / 4.5 s | **yes**, by the end of the screening |
| Models cached, before | 1,941 / 1,981 / 1,219 MB | 1,300 / 601 / 594 MB | 2.4 / 2.2 / 1.9 s | no |
| Models cached, after | 1,205 / 1,282 / 1,163 MB | 576 / 565 / 532 MB | 2.0 / 2.2 / 2.1 s | yes |

- **Memory:** the download adds no measurable memory. The before runs vary widely; two of them peaked near 1.9 GB, which looks like garbage-collection timing. That variation is not an effect of this change.
- **First screening:** about 1 s slower, because the 330 MB download runs alongside the symptom-text model's first download. Later screenings are unaffected.
- **Download speed:** these runs download from `localhost`, so the download finished within the screening. On a phone it runs on in the background.

## 6. Related

- [ONNX migration](ONNX_MIGRATION.md): the server side of the same work. Peak RAM 5,222 → 869 MiB.
- [Monitoring and validation](MONITORING_AND_VALIDATION.md): the client's JS-heap telemetry. It only covers the page's JavaScript heap, which is why this measurement counts whole processes.
