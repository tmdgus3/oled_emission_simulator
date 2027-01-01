// Browser adapters for the supplied miniapp. This page works without Toss SDK.
export const storage = {
  async getItem(key) { return localStorage.getItem(key); },
  async setItem(key, value) { localStorage.setItem(key, value); },
  async removeItem(key) { localStorage.removeItem(key); },
};

export async function copyText(text) {
  if (navigator.clipboard?.writeText) return navigator.clipboard.writeText(text);
  const field = document.createElement('textarea');
  field.value = text;
  field.style.cssText = 'position:fixed;opacity:0;pointer-events:none;';
  document.body.append(field);
  field.select();
  const copied = document.execCommand('copy');
  field.remove();
  if (!copied) throw new Error('복사 권한을 확인해 주세요.');
}

export function haptic(success = false) {
  try { navigator.vibrate?.(success ? [20, 25, 20] : 12); } catch { /* Optional device feedback. */ }
}

export function listenBack(onBack, onError) {
  const handler = event => {
    if (event.key !== 'Escape' || event.defaultPrevented) return;
    event.preventDefault();
    try { onBack(); } catch (error) { onError?.(error); }
  };
  document.addEventListener('keydown', handler);
  return () => document.removeEventListener('keydown', handler);
}

export async function closeApp() {
  if (window.parent !== window) {
    window.parent.postMessage({ type: 'bol4:show-recap' }, window.location.origin);
    return;
  }
  window.location.assign('../');
}
