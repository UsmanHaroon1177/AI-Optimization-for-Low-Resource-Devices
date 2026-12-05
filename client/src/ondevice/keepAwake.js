// Keep the screen on while a model downloads (Whisper 330 MB, symptom text 250 MB): a sleeping phone suspends the page
// and stalls the download.
// The lock is released a few seconds after the last progress message, and the browser drops it whenever the tab is
// hidden, so the next progress message simply asks for it again.
let wakeLock = null;
let wakeTimer = null;
export function keepAwake() {
  clearTimeout(wakeTimer);
  wakeTimer = setTimeout(() => {
    wakeLock?.release().catch(() => {});
    wakeLock = null;
  }, 5000);
  if (wakeLock || !navigator.wakeLock) return;
  navigator.wakeLock
    .request('screen')
    .then((lock) => {
      wakeLock = lock;
      lock.addEventListener('release', () => {
        if (wakeLock === lock) wakeLock = null;
      });
    })
    .catch(() => {});
}
