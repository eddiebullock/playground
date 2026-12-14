// Talking to the table: a server-sent event stream for updates, small JSON
// posts for actions, and a clock lined up with the server's.

let offset = 0;
const samples = [];

function noteServerTime(serverNow) {
  samples.push(serverNow - Date.now());
  if (samples.length > 12) samples.shift();
  // A late message makes the server look behind; the largest sample is the
  // least delayed one.
  offset = Math.max(...samples);
}

/** Current time on the server's clock. */
export const serverNow = () => Date.now() + offset;

/**
 * Open the live feed. onMessage gets { you, left, state } on every change;
 * onStatus gets true or false as the connection comes and goes; onPopup gets
 * { text, from, style } when the secret panel sends this screen a pop-up.
 * The TV passes tv: true so pop-ups meant for the TV find it.
 */
export function connect(token, { onMessage, onStatus, onPopup, tv = false }) {
  let source = null;
  let stopped = false;
  let quiet = null;

  const open = () => {
    if (source) source.close();
    const query = token ? `?token=${encodeURIComponent(token)}` : tv ? '?tv=1' : '';
    source = new EventSource(`/events${query}`);
    source.onopen = () => onStatus && onStatus(true);
    source.addEventListener('ping', watchdog);
    source.addEventListener('popup', (ev) => {
      watchdog();
      let popup;
      try {
        popup = JSON.parse(ev.data);
      } catch {
        return;
      }
      if (onPopup && popup && typeof popup.text === 'string') onPopup(popup);
    });
    source.onerror = () => onStatus && onStatus(false);
    source.onmessage = (ev) => {
      watchdog();
      let msg;
      try {
        msg = JSON.parse(ev.data);
      } catch {
        return;
      }
      if (msg.state && msg.state.now) noteServerTime(msg.state.now);
      onStatus && onStatus(true);
      onMessage(msg);
    };
  };

  // Phones drop the stream when the screen locks; reopen it on wake, and if
  // nothing (not even a ping) has arrived for a while.
  const watchdog = () => {
    clearTimeout(quiet);
    quiet = setTimeout(() => !stopped && open(), 40_000);
  };
  const onVisible = () => {
    if (document.visibilityState === 'visible' && !stopped) open();
  };
  document.addEventListener('visibilitychange', onVisible);

  open();
  watchdog();
  return {
    close() {
      stopped = true;
      clearTimeout(quiet);
      document.removeEventListener('visibilitychange', onVisible);
      if (source) source.close();
    },
  };
}

export class ApiError extends Error {
  constructor(message, data) {
    super(message);
    this.data = data;
  }
}

export async function post(path, body) {
  let res;
  try {
    res = await fetch(path, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
    });
  } catch {
    throw new ApiError('Cannot reach the table. Check you are on the same Wi-Fi.', { code: 'offline' });
  }
  let data = {};
  try {
    data = await res.json();
  } catch {
    data = { ok: false, error: 'The table sent a bad reply.' };
  }
  if (!data.ok) throw new ApiError(data.error || 'That did not work.', data);
  return data;
}
