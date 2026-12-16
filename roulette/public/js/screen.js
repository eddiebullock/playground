// For pages left open on a TV or laptop: stop the screen going to sleep.

let lock = null;

async function ask() {
  try {
    if ('wakeLock' in navigator && document.visibilityState === 'visible' && !lock) {
      lock = await navigator.wakeLock.request('screen');
      lock.addEventListener('release', () => {
        lock = null;
      });
    }
  } catch {
    // Not allowed yet (needs a click on some browsers); tried again later.
  }
}

document.addEventListener('visibilitychange', () => ask());

/** Ask now, and again whenever the page comes back into view. */
export const keepAwake = ask;

export function toggleFullScreen() {
  if (document.fullscreenElement) document.exitFullscreen();
  else document.documentElement.requestFullscreen().catch(() => {});
}
