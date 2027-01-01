// 공용 졍메추 기록 서버를 배포했다면 HTTPS 주소를 넣어주세요.
// 비밀번호나 관리자 토큰은 절대 이 파일에 넣지 마세요.
window.BOL4_CONFIG = Object.freeze({
  recordsApiUrl: '',
  // 개인용/비상업적 도시 검색. 빈 문자열이면 온라인 검색을 사용하지 않아요.
  citySearchUrl: 'https://geocoding-api.open-meteo.com/v1/search',
});
