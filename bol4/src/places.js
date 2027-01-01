// Offline points are approximate city centres, not venue entrances.
// Base data: assets/cities.json, Natural Earth 1:50m populated places (public domain).
// Additional Korean cities: Natural Earth 1:10m populated places, same licence.
// https://github.com/nvkelso/natural-earth-vector/blob/master/geojson/ne_10m_populated_places_simple.geojson
const KOREAN_EXTRA = [
  ['Eumseong', 36.93525, 127.68972], ['Cheongju', 36.64390, 127.50120],
  ['Wonju', 37.35515, 127.93962], ['Chuncheon', 37.87470, 127.73416],
  ['Ansan', 37.34807, 126.85953], ['Iksan', 35.94097, 126.94542],
  ['Gyeongju', 35.84276, 129.21169], ['Changwon', 35.21910, 128.58356],
  ['Yeosu', 34.73678, 127.74583], ['Andong', 36.56592, 128.72500],
  ['Jeju', 33.51014, 126.52193], ['Gangneung', 37.75587, 128.89615],
  ['Sokcho', 38.20871, 128.59116], ['Jeonju', 35.83142, 127.14039],
  ['Gunsan', 35.98177, 126.71602], ['Mokpo', 34.80680, 126.39584],
  ['Bucheon', 37.50084, 126.78111], ['Songnam', 37.44056, 127.13583],
  ['Goyang', 37.65468, 126.83530], ['Suwon', 37.25973, 127.00895],
  ['Pohang', 36.02086, 129.37152], ['Ulsan', 35.54868, 129.31501],
  ['Daegu', 35.86874, 128.60503],
].map(([name, lat, lng]) => ({ name, lat, lng, country: 'South Korea' }));

const COUNTRY_ALIASES = {
  'South Korea': ['대한민국', '한국', '남한', 'korea'],
  Japan: ['일본'], Taiwan: ['대만', '타이완'], China: ['중국'],
  Thailand: ['태국'], Vietnam: ['베트남'], Singapore: ['싱가포르'],
  Malaysia: ['말레이시아'], Indonesia: ['인도네시아'], Philippines: ['필리핀'],
  'Hong Kong S.A.R.': ['홍콩', 'hong kong'], 'Hong Kong': ['홍콩'],
  'Macao S.A.R': ['마카오', 'macau'], 'Macao S.A.R.': ['마카오', 'macau'],
  'United States of America': ['미국', 'USA', 'US'], 'United States': ['미국', 'USA', 'US'],
  'United Kingdom': ['영국', 'UK'], Canada: ['캐나다'], Australia: ['호주'],
  France: ['프랑스'], Germany: ['독일'], Italy: ['이탈리아'], Spain: ['스페인'],
};

const CITY_ALIASES = {
  'South Korea': {
    Seoul: ['서울', '서울특별시'], Busan: ['부산', '부산광역시', 'Pusan'],
    Incheon: ['인천', '인천광역시'], Daejeon: ['대전', '대전광역시'],
    Gwangju: ['광주', '광주광역시'], Daegu: ['대구', '대구광역시'],
    Ulsan: ['울산', '울산광역시'], Suwon: ['수원', '수원시'],
    Songnam: ['성남', '성남시', 'Seongnam', '분당'], Goyang: ['고양', '고양시', '일산'],
    Bucheon: ['부천', '부천시'], Ansan: ['안산', '안산시'], Cheongju: ['청주', '청주시'],
    Eumseong: ['음성', '음성군'], Wonju: ['원주', '원주시'], Chuncheon: ['춘천', '춘천시'],
    Iksan: ['익산', '익산시'], Gyeongju: ['경주', '경주시'], Changwon: ['창원', '창원시'],
    Yeosu: ['여수', '여수시'], Andong: ['안동', '안동시'], Jeju: ['제주', '제주시', '제주도'],
    Gangneung: ['강릉', '강릉시'], Sokcho: ['속초', '속초시'], Jeonju: ['전주', '전주시'],
    Gunsan: ['군산', '군산시'], Mokpo: ['목포', '목포시'], Pohang: ['포항', '포항시'],
  },
  Japan: {
    Tokyo: ['도쿄', '토쿄', '東京'], 'Ōsaka': ['오사카', 'Osaka', '大阪'],
    Nagoya: ['나고야', '名古屋'], Fukuoka: ['후쿠오카', '福岡'], Sapporo: ['삿포로', '札幌'],
    Kyoto: ['교토', '쿄토', '京都'], Hiroshima: ['히로시마'], Nagasaki: ['나가사키'],
    Sendai: ['센다이'], Gifu: ['기후'], Matsuyama: ['마쓰야마', '마츠야마'],
    Miyazaki: ['미야자키'], Naha: ['나하', '오키나와', 'Okinawa'], 'Kōchi': ['고치', 'Kochi'],
    Nagano: ['나가노'], Kushiro: ['구시로', '쿠시로'], Hakodate: ['하코다테'], Sakata: ['사카타'],
  },
  Taiwan: { Taipei: ['타이베이', '타이페이', '台北'], Taichung: ['타이중', '台中'], Kaohsiung: ['가오슝', '高雄'] },
  Thailand: { Bangkok: ['방콕'], 'Chiang Mai': ['치앙마이'], 'Surat Thani': ['수랏타니'], 'Nakhon Ratchasima': ['나콘랏차시마'] },
  Singapore: { Singapore: ['싱가포르'] },
  Vietnam: { Hanoi: ['하노이'], 'Ho Chi Minh City': ['호찌민', '호치민', '사이공', 'Saigon'], 'Da Nang': ['다낭'], Haiphong: ['하이퐁'] },
  Malaysia: { 'Kuala Lumpur': ['쿠알라룸푸르', '쿠알라룸푸어'] },
  Indonesia: { Jakarta: ['자카르타'] },
  Philippines: { Manila: ['마닐라'], Cebu: ['세부'] },
  China: {
    Beijing: ['베이징', '북경'], Shanghai: ['상하이', '상해'], Guangzhou: ['광저우'],
    Shenzhen: ['선전', '심천'], Qingdao: ['칭다오', '청도'], Chengdu: ['청두'],
    Hangzhou: ['항저우'], Nanjing: ['난징'], Chongqing: ['충칭'], Xian: ['시안'],
    Xiamen: ['샤먼'], Tianjin: ['톈진', '천진'], Dalian: ['다롄'],
  },
  'United States of America': {
    'New York': ['뉴욕', '뉴욕시', 'NYC'], 'Los Angeles': ['로스앤젤레스', '로스엔젤레스', 'LA'],
    'San Francisco': ['샌프란시스코'], Chicago: ['시카고'], Seattle: ['시애틀'], Boston: ['보스턴'],
  },
  'United Kingdom': { London: ['런던'], Manchester: ['맨체스터'] },
  France: { Paris: ['파리'] }, Germany: { Berlin: ['베를린'], Frankfurt: ['프랑크푸르트'] },
  Australia: { Sydney: ['시드니'], Melbourne: ['멜버른'] },
  Canada: { Toronto: ['토론토'], Vancouver: ['밴쿠버'] },
};

let cities = [];
let loadingPromise;
const onlineCache = new Map();
const normalized = value => String(value).normalize('NFD').replace(/[\u0300-\u036f]/g, '').toLowerCase().replace(/[\s\p{P}]+/gu, '');
const validCoordinates = item => typeof item.lat === 'number' && typeof item.lng === 'number'
  && Number.isFinite(item.lat) && Number.isFinite(item.lng) && Math.abs(item.lat) <= 90 && Math.abs(item.lng) <= 180;
const publicCity = item => ({ name: item.name, city: item.city, country: item.country, lat: item.lat, lng: item.lng, source: item.source });

function decorateCity(item) {
  const aliases = CITY_ALIASES[item.country]?.[item.name] || [];
  const countryAliases = COUNTRY_ALIASES[item.country] || [];
  const name = aliases[0] || item.name;
  return {
    name, city: name, country: countryAliases[0] || item.country,
    lat: item.lat, lng: item.lng, source: 'natural-earth',
    originalName: item.name, originalCountry: item.country,
    names: [name, item.name, ...aliases].map(normalized),
    countryNames: [item.country, ...countryAliases].map(normalized),
  };
}

export async function loadCities() {
  if (cities.length) return;
  if (loadingPromise) return loadingPromise;
  loadingPromise = (async () => {
    const response = await fetch(new URL('../assets/cities.json', import.meta.url));
    if (!response.ok) throw new Error('기본 도시 목록을 불러오지 못했어요. 페이지를 새로고침해 주세요.');
    const data = await response.json();
    if (!Array.isArray(data)) throw new Error('기본 도시 목록의 형식이 올바르지 않아요.');
    const seen = new Set();
    const all = [...data, ...KOREAN_EXTRA].filter(item => {
      if (!item || typeof item.name !== 'string' || typeof item.country !== 'string' || !validCoordinates(item)) return false;
      const key = `${item.name}|${item.country}|${Math.round(item.lat * 10)}|${Math.round(item.lng * 10)}`;
      if (seen.has(key)) return false;
      seen.add(key);
      return true;
    });
    if (!all.length) throw new Error('기본 도시 목록이 비어 있어요.');
    cities = all.map(decorateCity);
  })().catch(error => { loadingPromise = undefined; throw error; });
  return loadingPromise;
}

export function popularCities() {
  const preferred = [
    ['Seoul', 'South Korea'], ['Busan', 'South Korea'], ['Daegu', 'South Korea'],
    ['Daejeon', 'South Korea'], ['Gwangju', 'South Korea'], ['Jeju', 'South Korea'],
    ['Incheon', 'South Korea'], ['Tokyo', 'Japan'], ['Ōsaka', 'Japan'],
    ['Taipei', 'Taiwan'], ['Bangkok', 'Thailand'], ['Singapore', 'Singapore'],
  ];
  return preferred.map(([name, country]) => cities.find(item => item.originalName === name && item.originalCountry === country)).filter(Boolean).map(publicCity);
}

/** Local-only search; this function never sends a network request. */
export function searchCities(query) {
  const term = normalized(String(query || '').slice(0, 120));
  if (!term) return popularCities();
  return cities.map(item => {
    let score = 0;
    if (item.names.some(name => name === term)) score = 100;
    else if (item.names.some(name => name.startsWith(term))) score = 80;
    else if (item.names.some(name => name.includes(term))) score = 60;
    else if (item.countryNames.some(name => name.includes(term))) score = 30;
    else if (item.names.some(name => item.countryNames.some(country => `${name}${country}`.includes(term) || `${country}${name}`.includes(term)))) score = 20;
    if (score && item.originalCountry === 'South Korea') score += 1;
    return { item, score };
  }).filter(result => result.score > 0)
    .sort((a, b) => b.score - a.score || a.item.name.localeCompare(b.item.name, 'ko'))
    .slice(0, 20).map(({ item }) => publicCity(item));
}

function searchEndpoint() {
  const raw = String(globalThis.BOL4_CONFIG?.citySearchUrl || '').trim();
  if (!raw) throw new Error('온라인 도시 검색이 설정되지 않았어요. 기본 도시 목록이나 직접 좌표 입력을 사용해 주세요.');
  let url;
  try { url = new URL(raw); } catch { throw new Error('온라인 도시 검색 주소를 확인해 주세요.'); }
  if (url.protocol !== 'https:' || url.username || url.password) throw new Error('온라인 도시 검색에는 올바른 HTTPS 주소가 필요해요.');
  return url;
}

/** Explicit online lookup only. Uses Open-Meteo/GeoNames-compatible results. */
export async function onlineSearchCities(query, { signal } = {}) {
  const term = String(query || '').trim();
  if (term.length < 2 || term.length > 120) throw new Error('검색할 도시 이름을 2~120자로 입력해 주세요.');
  if (signal?.aborted) throw new DOMException('검색을 취소했어요.', 'AbortError');
  const url = searchEndpoint();
  url.searchParams.set('name', term);
  url.searchParams.set('count', '10');
  url.searchParams.set('language', 'ko');
  url.searchParams.set('format', 'json');
  const cacheKey = url.href;
  const cached = onlineCache.get(cacheKey);
  if (cached && Date.now() - cached.time < 10 * 60 * 1000) return cached.results.map(publicCity);
  const controller = new AbortController();
  let timedOut = false;
  const cancel = () => controller.abort();
  signal?.addEventListener('abort', cancel, { once: true });
  const timer = setTimeout(() => { timedOut = true; controller.abort(); }, 8000);
  try {
    const response = await fetch(url, {
      signal: controller.signal, credentials: 'omit', referrerPolicy: 'no-referrer',
      headers: { Accept: 'application/json' },
    });
    if (!response.ok) throw new Error('온라인 도시 검색에 연결하지 못했어요. 기본 도시 목록이나 직접 좌표 입력을 사용해 주세요.');
    const data = await response.json();
    if (data.error) throw new Error('온라인 도시 검색 요청을 처리하지 못했어요.');
    if (data.results !== undefined && !Array.isArray(data.results)) throw new Error('온라인 도시 검색 응답을 확인하지 못했어요.');
    const results = (data.results || []).slice(0, 10).map(item => ({
      name: String(item.name || '').trim().slice(0, 100),
      city: String(item.name || '').trim().slice(0, 100),
      country: String(item.country || item.country_code || '').trim().slice(0, 100),
      lat: item.latitude, lng: item.longitude, source: 'geonames',
    })).filter(item => item.name && validCoordinates(item));
    onlineCache.set(cacheKey, { time: Date.now(), results });
    if (onlineCache.size > 100) onlineCache.delete(onlineCache.keys().next().value);
    return results.map(publicCity);
  } catch (error) {
    if (signal?.aborted) throw new DOMException('검색을 취소했어요.', 'AbortError');
    if (timedOut) throw new Error('도시 검색 응답이 늦어지고 있어요. 잠시 후 다시 시도해 주세요.');
    if (error instanceof TypeError) throw new Error('인터넷 연결을 확인해 주세요. 기본 도시 목록은 오프라인에서도 사용할 수 있어요.');
    throw error;
  } finally {
    clearTimeout(timer);
    signal?.removeEventListener('abort', cancel);
  }
}
