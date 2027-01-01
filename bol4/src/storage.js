const DB_NAME = 'bol4-recap-v1';
const STORE_NAME = 'app-state';
const STATE_KEY = 'state';
const MAX_PHOTO_BYTES = 2 * 1024 * 1024;
let databasePromise;

function invalid(message) { throw new Error(message); }
function record(value, label) {
  if (!value || typeof value !== 'object' || Array.isArray(value)) invalid(`${label} 형식이 올바르지 않아요.`);
  return value;
}
function text(value, label, maximum, { optional = false, multiline = false } = {}) {
  if (value === undefined && optional) return '';
  if (typeof value !== 'string') invalid(`${label}을(를) 확인해 주세요.`);
  const cleaned = value.replace(multiline ? /[\u0000-\u0008\u000B\u000C\u000E-\u001F\u007F]/g : /[\u0000-\u001F\u007F]/g, ' ').trim();
  if ((!optional && !cleaned) || cleaned.length > maximum) invalid(`${label}은(는) ${maximum}자 이내로 입력해 주세요.`);
  return cleaned;
}
function number(value, label, minimum, maximum) {
  if (typeof value !== 'number' || !Number.isFinite(value) || value < minimum || value > maximum) invalid(`${label} 값이 올바르지 않아요.`);
  return value;
}
function choice(value, choices, label, fallback) {
  const resolved = value === undefined ? fallback : value;
  if (!choices.includes(resolved)) invalid(`${label} 값이 올바르지 않아요.`);
  return resolved;
}
function calendarDate(value) {
  if (typeof value !== 'string' || !/^\d{4}-\d{2}-\d{2}$/.test(value)) invalid('일정 날짜는 YYYY-MM-DD 형식이어야 해요.');
  const year = Number(value.slice(0, 4));
  const parsed = new Date(`${value}T00:00:00.000Z`);
  if (year < 1900 || year > 2100 || !Number.isFinite(parsed.getTime()) || parsed.toISOString().slice(0, 10) !== value) invalid('존재하는 일정 날짜를 입력해 주세요.');
  return value;
}
function sourceUrl(value) {
  if (value === undefined || value === '') return '';
  const raw = text(value, '일정 출처 주소', 2048, { optional: true });
  let url;
  try { url = new URL(raw); } catch { invalid('일정 출처 주소를 확인해 주세요.'); }
  if (url.protocol !== 'https:' || url.username || url.password) invalid('일정 출처는 HTTPS 주소만 사용할 수 있어요.');
  return url.href;
}
function photo(value) {
  if (value === undefined || value === null || value === '') return undefined;
  if (typeof value !== 'string') invalid('사진 형식이 올바르지 않아요.');
  const match = /^data:image\/(jpeg|png|webp);base64,([A-Za-z0-9+/]+={0,2})$/.exec(value);
  if (!match || match[2].length % 4 !== 0) invalid('사진은 JPEG, PNG, WebP 파일만 사용할 수 있어요.');
  const data = match[2];
  const byteLength = data.length * 3 / 4 - (data.endsWith('==') ? 2 : data.endsWith('=') ? 1 : 0);
  if (byteLength > MAX_PHOTO_BYTES) invalid('사진 한 장은 2 MB 이하여야 해요.');
  let prefix;
  try { prefix = atob(data.slice(0, 32)); } catch { invalid('사진 데이터가 손상되었어요.'); }
  const signatureValid = match[1] === 'jpeg' ? prefix.startsWith('\xFF\xD8\xFF')
    : match[1] === 'png' ? prefix.startsWith('\x89PNG\r\n\x1A\n')
      : prefix.startsWith('RIFF') && prefix.slice(8, 12) === 'WEBP';
  if (!signatureValid) invalid('사진 파일의 실제 형식이 표시된 형식과 달라요.');
  return value;
}

/** Validate imported or persisted data. Unknown UI/runtime fields are discarded. */
export function validateBackup(data) {
  const input = record(data, '백업 파일');
  if (input.schemaVersion !== 1) invalid('지원하지 않는 백업 버전이에요. BOL4 리캡에서 저장한 백업 파일을 선택해 주세요.');
  const year = number(input.year, '연도', 1900, 2100);
  if (!Number.isInteger(year)) invalid('연도는 정수여야 해요.');
  const origin = record(input.origin, '출발지');
  const options = record(input.options, '영상 설정');
  if (options.showCaptions !== undefined && typeof options.showCaptions !== 'boolean') invalid('영상 전체 자막 표시 설정이 올바르지 않아요.');
  if (!Array.isArray(input.events) || input.events.length > 500) invalid('일정은 최대 500개까지 저장할 수 있어요.');
  const usedIds = new Set();
  const events = input.events.map((value, index) => {
    const event = record(value, `${index + 1}번째 일정`);
    const id = text(event.id, '일정 ID', 100);
    if (usedIds.has(id)) invalid('중복된 일정 ID가 있어요. 백업 파일을 확인해 주세요.');
    usedIds.add(id);
    if (event.selected !== undefined && typeof event.selected !== 'boolean') invalid('일정 선택 값이 올바르지 않아요.');
    if (event.locationPending !== undefined && typeof event.locationPending !== 'boolean') invalid('장소 확인 상태가 올바르지 않아요.');
    if (event.hideVenueInVideo !== undefined && typeof event.hideVenueInVideo !== 'boolean') invalid('영상의 장소 숨김 설정이 올바르지 않아요.');
    if (event.showCaption !== undefined && typeof event.showCaption !== 'boolean') invalid('일정 자막 표시 설정이 올바르지 않아요.');
    const locationPending = event.locationPending === true;
    if (locationPending && (event.lat !== null || event.lng !== null)) invalid('장소 확인 중인 일정의 좌표는 위도·경도 모두 비워 주세요.');
    const image = photo(event.photo);
    const createdAt = event.createdAt === undefined ? 0 : number(event.createdAt, '일정 생성 시각', 0, Number.MAX_SAFE_INTEGER);
    if (!Number.isInteger(createdAt)) invalid('일정 생성 시각이 올바르지 않아요.');
    return {
      id,
      title: text(event.title, '행사명', 120),
      caption: text(event.caption, '영상 자막', 120, { optional: true }),
      showCaption: event.showCaption !== false,
      date: calendarDate(event.date),
      place: text(event.place, '장소명', 160, { optional: true }),
      city: text(event.city, '도시명', 100, { optional: true }),
      country: text(event.country, '국가명', 100, { optional: true }),
      lat: locationPending ? null : number(event.lat, '장소 위도', -90, 90),
      lng: locationPending ? null : number(event.lng, '장소 경도', -180, 180),
      locationPending,
      hideVenueInVideo: event.hideVenueInVideo === true,
      sourceUrl: sourceUrl(event.sourceUrl),
      verification: choice(event.verification, ['user-date', 'verified', 'draft'], '일정 확인 상태', 'draft'),
      note: text(event.note, '메모', 500, { optional: true, multiline: true }),
      ...(event.personalNote !== undefined ? { personalNote: text(event.personalNote, '개인 메모', 500, { optional: true, multiline: true }) } : {}),
      transport: choice(event.transport, ['train', 'plane', 'car', 'walk'], '이동수단', 'car'),
      type: choice(event.type, ['concert', 'festival', 'fanmeeting', 'other'], '행사 종류', 'concert'),
      selected: locationPending ? false : event.selected === undefined ? true : event.selected,
      ...(image ? { photo: image } : {}),
      createdAt,
    };
  });
  return {
    schemaVersion: 1,
    year,
    title: text(input.title, '리캡 제목', 80, { optional: true }),
    origin: {
      name: text(origin.name, '출발지 이름', 100),
      lat: number(origin.lat, '출발지 위도', -90, 90),
      lng: number(origin.lng, '출발지 경도', -180, 180),
      country: text(origin.country, '출발지 국가명', 100, { optional: true }),
    },
    options: {
      tripMode: choice(options.tripMode, ['roundtrip', 'continuous'], '이동 방식', 'roundtrip'),
      aspect: choice(options.aspect, ['9:16', '16:9', '1:1'], '화면 비율', '9:16'),
      duration: choice(options.duration, [15, 30, 45, 60, 90, 120, 180], '영상 길이', 30),
      theme: choice(options.theme, ['coral', 'night'], '영상 테마', 'coral'),
      showCaptions: options.showCaptions !== false,
      defaultTransport: choice(options.defaultTransport, ['car', 'train', 'plane', 'walk'], '기본 이동수단', 'car'),
    },
    events,
  };
}

function databaseError(error, verb) {
  if (error?.name === 'QuotaExceededError') return new Error('브라우저 저장 공간이 부족해요. 백업을 내려받고 사진 크기나 일정 수를 줄여 주세요.');
  return new Error(`이 브라우저에 기록을 ${verb} 못했어요. 브라우저의 저장소 설정을 확인하고 백업 파일을 보관해 주세요.`);
}

function openDatabase() {
  if (databasePromise) return databasePromise;
  if (!globalThis.indexedDB) return Promise.reject(new Error('이 브라우저는 기록 저장소를 사용할 수 없어요. 다른 브라우저에서 열거나 백업 파일을 이용해 주세요.'));
  databasePromise = new Promise((resolve, reject) => {
    let request;
    let settled = false;
    const fail = error => {
      if (settled) return;
      settled = true;
      clearTimeout(timer);
      reject(error);
    };
    const timer = setTimeout(() => fail(new Error('기록 저장소에 연결하지 못했어요. 이 앱의 다른 탭을 닫고 다시 열어 주세요.')), 10000);
    try { request = indexedDB.open(DB_NAME, 1); }
    catch (error) { fail(databaseError(error, '연결하지')); return; }
    request.onupgradeneeded = () => {
      if (!request.result.objectStoreNames.contains(STORE_NAME)) request.result.createObjectStore(STORE_NAME);
    };
    request.onerror = () => fail(databaseError(request.error, '연결하지'));
    request.onblocked = () => fail(new Error('다른 탭에서 기록 저장소를 사용하고 있어요. 이 앱의 다른 탭을 닫고 다시 시도해 주세요.'));
    request.onsuccess = () => {
      const db = request.result;
      if (settled) { db.close(); return; }
      settled = true;
      clearTimeout(timer);
      db.onversionchange = () => { db.close(); databasePromise = undefined; };
      db.onclose = () => { databasePromise = undefined; };
      resolve(db);
    };
  }).catch(error => { databasePromise = undefined; throw error; });
  return databasePromise;
}

/** Resolve only after the read transaction completed successfully. */
export async function loadState() {
  const db = await openDatabase();
  return new Promise((resolve, reject) => {
    let tx;
    let result;
    try {
      tx = db.transaction(STORE_NAME, 'readonly');
      const request = tx.objectStore(STORE_NAME).get(STATE_KEY);
      request.onsuccess = () => { result = request.result; };
    } catch (error) { reject(databaseError(error, '불러오지')); return; }
    tx.oncomplete = () => {
      try { resolve(result === undefined ? null : validateBackup(result)); }
      catch (error) { reject(error); }
    };
    tx.onerror = () => reject(databaseError(tx.error, '불러오지'));
    tx.onabort = () => reject(databaseError(tx.error, '불러오지'));
  });
}

/** A successful promise means the validated state was committed to IndexedDB. */
export async function saveState(state) {
  const validated = validateBackup(state);
  const db = await openDatabase();
  return new Promise((resolve, reject) => {
    let tx;
    try {
      tx = db.transaction(STORE_NAME, 'readwrite');
      tx.objectStore(STORE_NAME).put(validated, STATE_KEY);
    } catch (error) { reject(databaseError(error, '저장하지')); return; }
    tx.oncomplete = () => resolve();
    tx.onerror = () => reject(databaseError(tx.error, '저장하지'));
    tx.onabort = () => reject(databaseError(tx.error, '저장하지'));
  });
}
