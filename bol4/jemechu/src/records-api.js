const configuredBase = String(globalThis.BOL4_CONFIG?.recordsApiUrl || '').trim().replace(/\/+$/, '');
const API_BASE = validateApiBase(configuredBase);
function validateApiBase(value) {
  if (!value) return '';
  try {
    const url = new URL(value);
    const local = ['localhost', '127.0.0.1', '[::1]'].includes(url.hostname);
    if ((url.protocol !== 'https:' && !(local && url.protocol === 'http:')) || url.username || url.password || url.search || url.hash || url.pathname !== '/') return '';
    return url.origin;
  } catch { return ''; }
}
export const recordsConfigured = () => Boolean(API_BASE);
let session = null;
let authGeneration = 0;

export class RecordsError extends Error {
  constructor(message, status = 0) { super(message); this.status = status; }
}
async function request(path, { method = 'GET', body, token, signal } = {}) {
  if (!API_BASE) throw new RecordsError('공용 기록 서버가 아직 연결되지 않았어요.');
  let response;
  try {
    response = await fetch(`${API_BASE}${path}`, {
      method, cache: 'no-store', signal: signal || AbortSignal.timeout(10000),
      headers: { ...(body ? { 'Content-Type': 'application/json' } : {}), ...(token ? { Authorization: `Bearer ${token}` } : {}) },
      ...(body ? { body: JSON.stringify(body) } : {}),
    });
  } catch { throw new RecordsError('서버에 연결하지 못했어요. 인터넷 연결을 확인하고 다시 시도해 주세요.'); }
  let data;
  try { data = await response.json(); }
  catch { throw new RecordsError('서버 응답을 확인하지 못했어요. 다시 시도해 주세요.'); }
  if (!response.ok) throw new RecordsError(data.error || '요청을 처리하지 못했어요.', response.status);
  return data;
}

export const hasAdminSession = () => Boolean(session && session.expiresAt * 1000 > Date.now());
export const readRecords = () => request('/api/records');
export async function loginAdmin(password) {
  const generation = ++authGeneration;
  const result = await request('/api/admin/login', { method: 'POST', body: { password } });
  if (generation !== authGeneration) {
    void request('/api/admin/logout', { method: 'POST', token: result.token }).catch(() => {});
    return false;
  }
  session = result; // 관리자 인증 정보는 메모리에만 보관하며 localStorage에 저장하지 않아요.
  return true;
}
export async function logoutAdmin() {
  ++authGeneration;
  const token = session?.token;
  session = null;
  if (token) await request('/api/admin/logout', { method: 'POST', token });
}
export function discardSession() {
  ++authGeneration;
  session = null;
}
export async function writeRecords(records, version) {
  if (!hasAdminSession()) { discardSession(); throw new RecordsError('관리자 인증이 만료됐어요. 다시 인증해 주세요.', 401); }
  try {
    return await request('/api/records', { method: 'PUT', token: session.token, body: { records, version } });
  } catch (error) {
    if (error.status === 401) discardSession();
    throw error;
  }
}
