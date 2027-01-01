# 외부 자료와 출처

확인 기준: 2026-12-31. 아래 데이터의 출처와 라이선스 표시는 재배포 시 함께 유지해 주세요.

## Natural Earth

- 사용 자료: 세계 육지 경계 1:50m, 내장 도시 1:50m, 한국 도시 보완용 1:10m populated places.
- 포함 위치: `assets/world-land.geojson`, `assets/cities.json`, `src/places.js`의 한국 도시 보완 목록.
- 처리: 도시 이름의 한국어 별칭, 좌표 추출, 화면용 투영·단순화.
- 라이선스: **Public domain**. [이용 조건](https://www.naturalearthdata.com/about/terms-of-use/) · [원본 데이터 저장소](https://github.com/nvkelso/natural-earth-vector)

## OpenStreetMap

공용 일정의 일부 행사장 대표점에 OpenStreetMap 자료를 사용합니다. 각 좌표의 확인 자료는 assets/schedule-sources.json에 기록되어 있습니다. 공용 목록에는 개인의 방문 여부·사진·개인 문구를 포함하지 않습니다.

**© OpenStreetMap contributors.** OpenStreetMap에서 추출한 지도 데이터에는 **Open Database License 1.0 (ODbL)**이 적용됩니다. 데이터 재배포·수정 시 해당 라이선스와 출처 표시를 유지해야 합니다. [저작권 및 라이선스 안내](https://www.openstreetmap.org/copyright) · [ODbL 1.0](https://opendatacommons.org/licenses/odbl/1-0/)

영상에는 Natural Earth와 OpenStreetMap 출처를 표시합니다. 이 앱은 OpenStreetMap 타일 서버나 Nominatim 검색 API를 호출하지 않습니다.

## 온라인 도시 검색: GeoNames / Open-Meteo

온라인 검색은 선택한 경우에만 Open-Meteo Geocoding API를 호출하며, 검색어가 해당 서비스에 전달됩니다. 지명 데이터의 출처는 GeoNames입니다. API 응답 데이터에는 **CC BY 4.0** 조건이 적용됩니다.

- [Geocoding API와 출처 안내](https://open-meteo.com/en/docs/geocoding-api)
- [Open-Meteo 이용 조건](https://open-meteo.com/en/terms)
- [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

현재 설정한 공용 무료 API는 **비상업적 사용과 호출 한도**를 전제로 합니다. 광고·유료 기능 등 운영 방식이 바뀌면 서비스의 현재 조건을 확인해야 합니다. `config.js`에서 `citySearchUrl`을 비우면 온라인 검색을 끌 수 있습니다. 내장 지도·도시 목록과 직접 좌표 입력에는 이 API가 필요하지 않습니다.

## 일정·사진·오디오

공개 배포본은 관리자가 등록한 공연·행사 목록을 표시합니다. 방문 여부는 선택되지 않은 상태로 시작합니다. 각 이용자가 선택한 방문 여부·교통수단·사진·문구·출발지는 브라우저에 저장되며 서버에 업로드되지 않습니다.

졍메추의 사진 두 장은 사용자가 첨부한 기존 앱에서 가져왔습니다. 리캡에 넣는 추가 사진과 오디오는 사용자가 직접 선택한 파일입니다. 이 패키지에는 음악 파일이나 외부 음악을 내려받는 기능을 포함하지 않습니다.
