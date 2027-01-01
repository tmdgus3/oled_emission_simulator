import { storage, copyText, haptic, listenBack, closeApp } from "./platform.js";
import { readRecords, writeRecords, loginAdmin, logoutAdmin, discardSession, hasAdminSession, recordsConfigured, RecordsError } from "./records-api.js";

    const STORAGE_KEY = "jemechu-roulette-menus-v8";
    let recordsVersion = 0;
    let recordsLoaded = false;
    let refreshing = false;
    let lastRefresh = 0;
    let loginPending = false;
    let isAdmin = false;
    let editingPickId = null;
    const IDLE_IMAGE = "jiyoung.png";
    const POINTING_IMAGE = "jiyoung_pointing.png";

    const DEFAULT_MENUS = {
      "밥": [
        "제육덮밥", "오므라이스", "카레라이스", "하이라이스", "마파두부덮밥", "소고기덮밥", "규동", "가츠동",
        "치킨마요덮밥", "스팸마요덮밥", "참치마요덮밥", "낙지덮밥", "오징어덮밥", "쭈꾸미덮밥", "새우볶음밥", "해물볶음밥",
        "계란볶음밥", "나시고렝", "알밥", "비빔밥", "돌솥비빔밥", "돈카츠카레", "초밥", "연어덮밥", "회덮밥", "포케",
        "리조또", "로제파스타", "토마토파스타", "크림파스타", "알리오올리오", "라자냐", "피자", "햄버거", "샌드위치", "토스트",
        "타코", "부리또", "김밥", "참치김밥", "떡볶이", "엽기떡볶이", "신전떡볶이", "라볶이", "엽기닭볶음탕", "닭볶음탕",
        "찜닭", "물갈비", "낙곱새", "쭈꾸미볶음", "아구찜", "월남쌈", "샤브샤브", "만두전골", "도시락", "편의점 도시락"
      ],
      "고기": [
        "굽네 오리지널", "굽네 고추바사삭", "굽네 볼케이노", "BHC 뿌링클", "BHC 맛초킹", "BBQ 황금올리브", "BBQ 자메이카 통다리",
        "교촌 허니콤보", "교촌 레드콤보", "네네치킨 스노윙치즈", "네네치킨 파닭", "처갓집 슈프림양념", "처갓집 양념치킨",
        "푸라닭 블랙알리오", "푸라닭 고추마요", "60계 호랑이치킨", "멕시카나 땡초치킨", "노랑통닭 알싸한 마늘치킨",
        "페리카나 양념치킨", "호식이두마리치킨 매운간장", "자담치킨 맵슐랭", "또래오래 갈릭반핫양념반", "지코바 숯불양념치킨",
        "동근이 숯불두마리치킨", "꾸브라꼬 숯불두마리치킨", "삼겹살", "목살구이", "항정살", "갈매기살", "돼지갈비",
        "소갈비살", "LA갈비", "차돌박이", "불고기", "닭갈비", "오리고기", "훈제오리", "족발", "보쌈", "수육", "곱창",
        "대창", "막창", "양꼬치", "스테이크", "돈카츠", "치즈돈카츠", "함박스테이크", "바베큐폭립", "닭발", "닭꼬치"
      ],
      "국물": [
        "부대찌개", "어묵탕", "순두부찌개", "된장찌개", "순대국", "돼지국밥", "뼈해장국", "감자탕", "설렁탕", "곰탕", "갈비탕",
        "육개장", "닭곰탕", "닭개장", "콩나물국밥", "곱창전골", "샤브칼국수", "닭한마리", "샤브샤브", "마라탕", "훠궈",
        "짬뽕", "나가사키짬뽕", "탄탄멘", "라멘", "쌀국수", "우동", "칼국수", "칼만두국", "만둣국", "떡만둣국", "수제비",
        "알탕", "매운탕", "조개탕", "홍합탕", "라면", "신라면", "진라면 매운맛", "열라면", "육개장 사발면", "튀김우동 컵라면",
        "컵누들 매콤한맛", "편의점 라면 세트"
      ],
      "졍스팟": [
        "Red&Green 버거", "강남 모모베.이글", "경춘자라닭,블루보틀 삼성카페", "논현 외계인방앗간", "동무밥상", "마루돈까스 합정",
        "망원 꼬꼬댁", "망원 포항물회", "망원 행진", "삼성동수제비", "상수김치삼겹살", "식물학,올드페리도넛", "연남물갈비",
        "연남 피프에스프레소바", "연희김밥", "저스트텐동 연남", "정돈", "종로 구들장삼겹살", "청담91떡볶이", "청담 옛날집",
        "초기전", "합정 스케줄", "합정 시오", "합정 오레노라멘", "합정 조이 떡볶이", "카페 코르", "합정 호맥"
      ]
    };


    const CATEGORY_ORDER = ["밥", "고기", "국물", "랜덤", "졍스팟"];
    const CATEGORY_PREFIX = { "밥": "BAP", "고기": "MEAT", "국물": "SOUP", "랜덤": "RAND", "졍스팟": "SPOT" };

    const $ = (selector) => document.querySelector(selector);
    const $$ = (selector) => Array.from(document.querySelectorAll(selector));

    const state = {
      menus: cloneMenus(DEFAULT_MENUS),
      picks: [],
      currentCategory: "밥",
      currentItem: null,
      finalized: false,
      spinning: false
    };

    const els = {
      menuCount: $("#menuCount"),
      rouletteTab: $("#rouletteTab"),
      recordTab: $("#recordTab"),
      rouletteView: $("#rouletteView"),
      recordView: $("#recordView"),
      pickForm: $("#pickForm"),
      pickDate: $("#pickDate"),
      pickName: $("#pickName"),
      pickList: $("#pickList"),
      categoryPill: $("#categoryPill"),
      resultId: $("#resultId"),
      slotArea: $("#slotArea"),
      slotLabel: $("#slotLabel"),
      speechBubble: $("#speechBubble"),
      portrait: $("#portrait"),
      dishName: $("#dishName"),
      copyResult: $("#copyResult"),
      starResult: $("#starResult"),
      spinAgain: $("#spinAgain"),
      openEditor: $("#openEditor"),
      editorDialog: $("#editorDialog"),
      editRice: $("#editRice"),
      editMeat: $("#editMeat"),
      editSoup: $("#editSoup"),
      editSpot: $("#editSpot"),
      saveMenus: $("#saveMenus"),
      resetMenus: $("#resetMenus"),
      toast: $("#toast")
    };

    function cloneMenus(source) {
      return Object.fromEntries(Object.entries(source).map(([category, rows]) => [category, rows.map(toMenuItem)]));
    }

    function toMenuItem(item) {
      if (typeof item === "string") return { name: item.trim(), note: "" };
      if (Array.isArray(item)) return { name: String(item[0] || "").trim(), note: String(item[1] || "").trim() };
      return { name: String(item?.name || "").trim(), note: String(item?.note || "").trim() };
    }

    async function loadMenus() {
      const raw = await storage.getItem(STORAGE_KEY);
      const saved = raw == null ? null : JSON.parse(raw);
      if (!saved) return cloneMenus(DEFAULT_MENUS);
      return Object.fromEntries(Object.keys(DEFAULT_MENUS).map(category =>
        [category, normalizeSavedList(saved[category], DEFAULT_MENUS[category])]));
    }

    function normalizeSavedList(list, fallback) {
      if (!Array.isArray(list) || list.length === 0) return fallback.map(toMenuItem);
      const parsed = list.map(toMenuItem).filter((item) => item.name);
      return parsed.length ? parsed : fallback.map(toMenuItem);
    }

    async function refreshPicks(force = false) {
      if (!recordsConfigured()) {
        recordsLoaded = false;
        $("#recordsStatus").textContent = "공용 기록 서버가 아직 연결되지 않았어요. 메뉴 추천과 개인 메뉴 편집은 사용할 수 있어요.";
        $("#refreshRecords").disabled = true;
        renderPicks(); updateStarUI();
        return;
      }
      if (refreshing || saving || (editingPickId && !force)) return;
      refreshing = true;
      $("#refreshRecords").disabled = true;
      $("#recordsStatus").textContent = "공용 기록을 불러오고 있어요.";
      try {
        const result = await readRecords();
        if (!Array.isArray(result.records) || !Number.isSafeInteger(result.version)) throw new Error("Invalid records response");
        state.picks = result.records;
        recordsVersion = result.version;
        recordsLoaded = true;
        lastRefresh = Date.now();
        $("#recordsStatus").textContent = "최신 공용 기록이에요.";
      } catch (error) {
        recordsLoaded = false;
        $("#recordsStatus").textContent = `${error.message} ${state.picks.length ? "마지막으로 불러온 기록을 표시하고 있어요." : ""}`;
      } finally {
        refreshing = false;
        $("#refreshRecords").disabled = false;
        renderPicks(); updateStarUI();
      }
    }

    function normalizePick(pick) {
      const date = String(pick?.date || "").trim();
      const name = String(pick?.name || "").trim();
      if (!/^\d{4}-\d{2}-\d{2}$/.test(date) || !name || name.length > 80) return null;
      const parsedDate = new Date(date + "T12:00:00");
      if (Number.isNaN(parsedDate.getTime()) || todayISO(parsedDate) !== date) return null;
      return {
        id: makePickId(date, name),
        date,
        name,
        category: String(pick?.category || "지영").trim() || "지영"
      };
    }

    function dedupePicks(list) {
      const seen = new Set();
      return list.filter((pick) => {
        if (seen.has(pick.id)) return false;
        seen.add(pick.id);
        return true;
      });
    }

    async function saveMenusToStorage() {
      await storage.setItem(STORAGE_KEY, JSON.stringify(state.menus));
    }

    async function savePicks() {
      if (!recordsLoaded) throw new RecordsError("최신 기록을 먼저 불러와 주세요.");
      const result = await writeRecords(state.picks, recordsVersion);
      state.picks = result.records;
      recordsVersion = result.version;
      $("#recordsStatus").textContent = "공용 기록에 저장했어요. 다른 사용자는 기록을 새로 불러오면 볼 수 있어요.";
    }

    let saving = false;
    function safelySave(action) {
      return async (event) => {
        event?.preventDefault();
        if (saving) return;
        saving = true;
        const before = JSON.stringify({ menus: state.menus, picks: state.picks });
        try { await action(event); }
        catch (error) {
          Object.assign(state, JSON.parse(before));
          isAdmin = hasAdminSession();
          renderPicks(); updateStarUI(); updateMenuCount();
          if (error.status === 409) {
            saving = false;
            await refreshPicks(true);
          }
          showToast(error instanceof RecordsError ? error.message : "저장하지 못했어요. 다시 시도해 주세요.");
        } finally { saving = false; }
      };
    }

    function getPool(category) {
      if (category === "랜덤") {
        return CATEGORY_ORDER
          .filter((realCategory) => realCategory !== "랜덤")
          .flatMap((realCategory) => state.menus[realCategory].map((item, index) => ({ ...item, category: realCategory, index })));
      }
      return state.menus[category].map((item, index) => ({ ...item, category, index }));
    }

    function randomFrom(list) {
      return list[Math.floor(Math.random() * list.length)];
    }

    function todayISO(date = new Date()) {
      const yyyy = date.getFullYear();
      const mm = String(date.getMonth() + 1).padStart(2, "0");
      const dd = String(date.getDate()).padStart(2, "0");
      return `${yyyy}-${mm}-${dd}`;
    }

    function formatDateYYMMDD(date = new Date()) {
      const yy = String(date.getFullYear()).slice(-2);
      const mm = String(date.getMonth() + 1).padStart(2, "0");
      const dd = String(date.getDate()).padStart(2, "0");
      return `${yy}.${mm}.${dd}`;
    }

    function formatKoreanDate(value) {
      const [year, month, day] = value.split("-");
      return `${year}년 ${Number(month)}월 ${Number(day)}일`;
    }

    function makePickId(date, name) {
      return `${date}|${name.trim()}`;
    }

    function setDishText(name) {
      els.dishName.classList.toggle("is-long", name.length >= 9);
      els.dishName.classList.toggle("is-extra-long", name.length >= 14);
      els.dishName.textContent = name;
    }

    function setPose(kind) {
      const nextSrc = kind === "pointing" ? POINTING_IMAGE : IDLE_IMAGE;
      if (!els.portrait.src.endsWith(nextSrc)) els.portrait.src = nextSrc;
      els.slotArea.classList.toggle("result-ready", kind === "pointing");
    }

    function renderInitial() {
      state.finalized = false;
      state.currentItem = null;
      els.slotLabel.textContent = formatDateYYMMDD();
      els.speechBubble.textContent = "메뉴를 골라드려요";
      setDishText("오늘 뭐 먹지?");
      setPose("idle");
      updateStarUI();
      updateMenuCount();
    }

    function renderResult(category, item, finalized = false) {
      state.currentCategory = category;
      state.currentItem = item;
      state.finalized = finalized;
      els.categoryPill.dataset.category = category;
      els.categoryPill.textContent = category;
      if (els.resultId) els.resultId.textContent = "";
      els.slotLabel.textContent = formatDateYYMMDD();
      els.speechBubble.textContent = finalized ? "이 메뉴를 추천해요!" : "메뉴를 골라드려요";
      setDishText(item.name);
      setPose(finalized ? "pointing" : "idle");
      updateStarUI();
      updateMenuCount();
    }

    function updateMenuCount() {
      const total = getPool("랜덤").length;
      els.menuCount.textContent = `밥 ${state.menus["밥"].length} · 고기 ${state.menus["고기"].length} · 국물 ${state.menus["국물"].length} · 졍스팟 ${state.menus["졍스팟"].length} · 총 ${total}`;
    }

    function vibrate(pattern) { haptic(Array.isArray(pattern)); }

    function spin(category) {
      if (state.spinning || saving) return;
      const pool = getPool(category);
      if (!pool.length) {
        showToast("메뉴가 비어 있어요");
        return;
      }

      const target = randomFrom(pool);
      const duration = matchMedia("(prefers-reduced-motion: reduce)").matches ? 0 : 900 + Math.floor(Math.random() * 300);
      const start = performance.now();
      let lastTick = 0;
      state.spinning = true;
      state.finalized = false;
      setPose("idle");
      setControlsDisabled(true);
      els.slotArea.classList.add("spinning");
      els.slotLabel.textContent = formatDateYYMMDD();
      vibrate(16);

      function frame(now) {
        const elapsed = now - start;
        const progress = Math.min(elapsed / Math.max(duration, 1), 1);
        const delay = 24 + progress * progress * 168;

        if (now - lastTick > delay) {
          renderResult(category, randomFrom(pool), false);
          lastTick = now;
        }

        if (progress < 1) {
          requestAnimationFrame(frame);
          return;
        }

        state.spinning = false;
        els.slotArea.classList.remove("spinning");
        renderResult(category, target, true);
        setControlsDisabled(false);
        burstSparks();
        vibrate([24, 36, 28]);
      }

      requestAnimationFrame(frame);
    }

    function setControlsDisabled(disabled) {
      $$(".category-button, #spinAgain, #openEditor").forEach((button) => { button.disabled = disabled; });
      updateStarUI();
    }

    function currentPickId() {
      if (!state.currentItem || !state.finalized) return "";
      return makePickId(todayISO(), state.currentItem.name);
    }

    function isCurrentStarred() {
      const id = currentPickId();
      return Boolean(id && state.picks.some((pick) => pick.id === id));
    }

    function updateStarUI() {
      const active = isCurrentStarred();
      els.starResult.disabled = !recordsConfigured() || state.spinning || !state.finalized || !state.currentItem;
      els.starResult.title = recordsConfigured() ? "관리자 인증 후 공용 기록에 표시" : "공용 기록 서버 연결 후 사용할 수 있어요";
      els.starResult.setAttribute("aria-pressed", String(active));
      const label = els.starResult.querySelector("span");
      if (label) label.textContent = active ? "별표됨" : "별표";
    }

    async function toggleCurrentPick() {
      if (!requireAdmin()) return;
      if (!state.currentItem || !state.finalized) return;
      const date = todayISO();
      const id = makePickId(date, state.currentItem.name);
      const exists = state.picks.some((pick) => pick.id === id);
      if (exists) {
        state.picks = state.picks.filter((pick) => pick.id !== id);
      } else {
        state.picks = dedupePicks([{ id, date, name: state.currentItem.name, category: state.currentItem.category }, ...state.picks]);
      }
      await savePicks();
      renderPicks();
      updateStarUI();
      showToast(exists ? "별표를 껐어요" : "기록에 넣었어요");
    }

    function renderPicks() {
      isAdmin = hasAdminSession();
      $("#pickForm").hidden = !isAdmin;
      $("#adminToggle").textContent = isAdmin ? "관리자 잠금" : "관리자 인증";
      $("#adminToggle").disabled = !recordsConfigured();
      $("#adminToggle").title = recordsConfigured() ? "" : "공용 기록 서버 연결이 필요해요";
      $("#adminStatus").textContent = !recordsConfigured() ? "공용 기록 서버 연결 대기 중" : isAdmin ? "관리자 모드예요. 기록을 변경할 수 있어요." : "기록은 관리자만 변경할 수 있어요.";
      els.pickList.innerHTML = "";
      const rows = [...state.picks].sort((a, b) => b.date.localeCompare(a.date));
      if (!rows.length) els.pickList.textContent = recordsLoaded ? "아직 등록된 기록이 없어요." : "기록을 불러오면 여기에 표시돼요.";
      rows.forEach((pick) => {
        const row = document.createElement("div");
        row.className = "pick-row";

        const date = document.createElement("div");
        date.className = "pick-date";
        date.textContent = formatKoreanDate(pick.date);

        const name = document.createElement("div");
        name.className = "pick-name";
        name.textContent = pick.name;

        const remove = document.createElement("button");
        remove.className = "pick-remove";
        remove.type = "button";
        remove.setAttribute("aria-label", `${pick.name} 기록 삭제`);
        remove.textContent = "삭제";
        remove.addEventListener("click", safelySave(async () => {
          if (!requireAdmin()) return;
          state.picks = state.picks.filter((item) => item.id !== pick.id);
          await savePicks();
          if (editingPickId === pick.id) cancelPickEdit();
          renderPicks();
          updateStarUI();
        }));

        row.append(date, name);
        if (isAdmin) {
          const controls = document.createElement("div");
          controls.className = "pick-controls";
          const edit = document.createElement("button");
          edit.type = "button";
          edit.className = "pick-edit minor-button";
          edit.textContent = "수정";
          edit.setAttribute("aria-label", `${pick.name} 기록 수정`);
          edit.addEventListener("click", () => {
            if (saving || !requireAdmin()) return;
            editingPickId = pick.id;
            els.pickDate.value = pick.date;
            els.pickName.value = pick.name;
            $("#addPick").textContent = "수정 저장";
            $("#cancelPickEdit").hidden = false;
            els.pickName.focus();
          });
          controls.append(edit, remove);
          row.append(controls);
        }
        els.pickList.appendChild(row);
      });
    }

    async function addManualPick(event) {
      event.preventDefault();
      if (!requireAdmin()) return;
      const date = els.pickDate.value || todayISO();
      const name = els.pickName.value.trim();
      if (!normalizePick({ date, name })) {
        showToast("올바른 날짜와 80자 이내 메뉴를 입력해 주세요");
        return;
      }
      const nextId = makePickId(date, name);
      if (state.picks.some(pick => pick.id === nextId && pick.id !== editingPickId)) {
        showToast("같은 날짜에 같은 메뉴가 이미 있어요.");
        return;
      }
      if (editingPickId && !state.picks.some(pick => pick.id === editingPickId)) {
        cancelPickEdit();
        showToast("이 기록은 다른 곳에서 변경되었어요. 다시 선택해 주세요.");
        return;
      }
      const wasEditing = editingPickId !== null;
      const previous = state.picks.find(pick => pick.id === editingPickId);
      state.picks = [{ id: nextId, date, name, category: previous?.category || "지영" },
        ...state.picks.filter(pick => pick.id !== editingPickId)];
      await savePicks();
      cancelPickEdit();
      renderPicks();
      updateStarUI();
      els.pickName.value = "";
      showToast(wasEditing ? "수정했어요" : "추가했어요");
    }

    function cancelPickEdit() {
      editingPickId = null;
      els.pickName.value = "";
      els.pickDate.value = todayISO();
      $("#addPick").textContent = "추가";
      $("#cancelPickEdit").hidden = true;
    }

    function requireAdmin() {
      if (!recordsConfigured()) {
        showToast("공용 기록 서버 연결 후 사용할 수 있어요.");
        return false;
      }
      if (!recordsLoaded || refreshing) {
        showToast("공용 기록을 먼저 불러와 주세요.");
        if (!refreshing) void refreshPicks();
        return false;
      }
      isAdmin = hasAdminSession();
      if (isAdmin) return true;
      $("#adminError").textContent = "";
      $("#adminPassword").value = "";
      if (!$("#adminDialog").open) $("#adminDialog").showModal();
      $("#adminPassword").focus();
      return false;
    }

    async function lockAdmin() {
      if (saving) { showToast("저장이 끝난 뒤 잠가주세요."); return; }
      const logout = logoutAdmin();
      isAdmin = false;
      cancelPickEdit();
      renderPicks();
      try { await logout; showToast("관리자 모드를 잠갔어요."); }
      catch { showToast("이 기기는 잠겼어요. 서버 연결 실패로 인증은 만료 시 종료돼요."); }
    }

    function showView(view) {
      const record = view === "record";
      els.rouletteView.hidden = record;
      els.recordView.hidden = !record;
      els.rouletteTab.classList.toggle("is-active", !record);
      els.recordTab.classList.toggle("is-active", record);
      els.rouletteTab.setAttribute("aria-pressed", String(!record));
      els.recordTab.setAttribute("aria-pressed", String(record));
      if (record) { renderPicks(); void refreshPicks(); }
    }

    function getCategoryColor(category) {
      if (category === "고기") return "var(--meat)";
      if (category === "국물") return "var(--soup)";
      if (category === "랜덤") return "var(--random)";
      if (category === "졍스팟") return "var(--spot)";
      return "var(--rice)";
    }

    function burstSparks() {
      const colors = ["#f2c84b", "#f05745", "#009a8d", "#cf3f86", "#222222"];
      for (let i = 0; i < 16; i += 1) {
        const spark = document.createElement("span");
        spark.className = "spark";
        spark.style.left = `${42 + Math.random() * 16}%`;
        spark.style.top = `${50 + Math.random() * 14}%`;
        spark.style.background = colors[i % colors.length];
        spark.style.setProperty("--tx", `${-120 + Math.random() * 240}px`);
        spark.style.setProperty("--ty", `${-140 + Math.random() * 210}px`);
        spark.style.animationDelay = `${Math.random() * 80}ms`;
        els.slotArea.appendChild(spark);
        spark.addEventListener("animationend", () => spark.remove(), { once: true });
      }
    }

    async function copyResult() {
      if (!state.currentItem || !state.finalized) {
        showToast("아직 메뉴가 없어요");
        return;
      }
      const text = `${formatDateYYMMDD()} ${state.currentItem.name}`;
      try {
        await copyText(text);
        showToast("복사했어요");
      } catch {
        showToast("복사하지 못했어요. 복사 권한을 확인해 주세요.");
      }
    }

    function showToast(message) {
      els.toast.textContent = message;
      els.toast.classList.add("show");
      clearTimeout(showToast.timer);
      showToast.timer = setTimeout(() => els.toast.classList.remove("show"), 1500);
    }

    function parseMenuLine(line) {
      return { name: line.trim(), note: "" };
    }

    function listToText(list) {
      return list.map((item) => item.name).join("\n");
    }

    function textToList(text, fallbackCategory) {
      const parsed = text.split(/\n+/).map(parseMenuLine).filter((item) => item.name);
      return parsed.length ? parsed : DEFAULT_MENUS[fallbackCategory].map(toMenuItem);
    }

    function openEditor() {
      els.editRice.value = listToText(state.menus["밥"]);
      els.editMeat.value = listToText(state.menus["고기"]);
      els.editSoup.value = listToText(state.menus["국물"]);
      els.editSpot.value = listToText(state.menus["졍스팟"]);
      if (typeof els.editorDialog.showModal === "function") els.editorDialog.showModal();
      else showToast("편집 창을 열 수 없어요");
    }

    async function saveEditor() {
      state.menus["밥"] = textToList(els.editRice.value, "밥");
      state.menus["고기"] = textToList(els.editMeat.value, "고기");
      state.menus["국물"] = textToList(els.editSoup.value, "국물");
      state.menus["졍스팟"] = textToList(els.editSpot.value, "졍스팟");
      await saveMenusToStorage();
      updateMenuCount();
      els.editorDialog.close();
      renderInitial();
      showToast("저장했어요");
    }

    async function resetMenus() {
      state.menus = cloneMenus(DEFAULT_MENUS);
      await saveMenusToStorage();
      els.editRice.value = listToText(state.menus["밥"]);
      els.editMeat.value = listToText(state.menus["고기"]);
      els.editSoup.value = listToText(state.menus["국물"]);
      els.editSpot.value = listToText(state.menus["졍스팟"]);
      updateMenuCount();
      renderInitial();
      showToast("기본 메뉴로 바꿨어요");
    }

    function attachEvents() {
      $("#adminToggle").addEventListener("click", () => isAdmin ? lockAdmin() : requireAdmin());
      $("#cancelPickEdit").addEventListener("click", () => { if (!saving) cancelPickEdit(); });
      $("#cancelAdmin").addEventListener("click", () => $("#adminDialog").close());
      $("#adminDialog").addEventListener("close", () => {
        if (!isAdmin) discardSession();
        $("#adminPassword").value = "";
        $("#adminError").textContent = "";
      });
      $("#adminForm").addEventListener("submit", async event => {
        event.preventDefault();
        if (loginPending) return;
        loginPending = true;
        const submit = $("#adminForm button[type=submit]");
        submit.disabled = true;
        const password = $("#adminPassword").value;
        $("#adminPassword").value = "";
        $("#adminError").textContent = "확인하고 있어요.";
        try {
          if (!await loginAdmin(password)) return;
          isAdmin = true;
          $("#adminDialog").close();
          renderPicks();
          showToast("관리자 인증을 완료했어요. 원하는 작업을 선택해 주세요.");
        } catch (error) {
          $("#adminError").textContent = error.message;
          $("#adminPassword").focus();
        } finally { loginPending = false; submit.disabled = false; }
      });
      window.addEventListener("pagehide", () => {
        discardSession();
        isAdmin = false;
        $("#adminDialog").close();
        cancelPickEdit();
        renderPicks();
      });
      $("#refreshRecords").addEventListener("click", () => {
        if (editingPickId || saving) { showToast("진행 중인 수정을 저장하거나 취소해 주세요."); return; }
        void refreshPicks();
      });
      document.addEventListener("visibilitychange", () => {
        if (!document.hidden && !els.recordView.hidden && Date.now() - lastRefresh > 15000) void refreshPicks();
      });
      $$(".category-button").forEach((button) => button.addEventListener("click", () => spin(button.dataset.category)));
      els.spinAgain.addEventListener("click", () => spin(state.currentCategory || "랜덤"));
      els.copyResult.addEventListener("click", copyResult);
      els.starResult.addEventListener("click", safelySave(toggleCurrentPick));
      els.rouletteTab.addEventListener("click", () => showView("roulette"));
      els.recordTab.addEventListener("click", () => showView("record"));
      els.pickForm.addEventListener("submit", safelySave(addManualPick));
      els.openEditor.addEventListener("click", openEditor);
      els.saveMenus.addEventListener("click", safelySave(saveEditor));
      els.resetMenus.addEventListener("click", safelySave(resetMenus));
      document.addEventListener("keydown", (event) => {
        const target = event.target;
        const typing = target && (["INPUT", "TEXTAREA", "SELECT", "BUTTON"].includes(target.tagName) || target.isContentEditable);
        if (typing || event.repeat || state.spinning || els.editorDialog.open || $("#adminDialog").open) return;
        const map = { "1": "밥", "2": "고기", "3": "국물", "4": "랜덤", "5": "졍스팟", "Enter": state.currentCategory || "랜덤", " ": state.currentCategory || "랜덤" };
        if (map[event.key]) {
          event.preventDefault();
          showView("roulette");
          spin(map[event.key]);
        }
      });
    }

    async function init() {
      const status = document.querySelector("#bootStatus");
      try {
        let localWarning = false;
        try { state.menus = await loadMenus(); }
        catch {
          state.menus = cloneMenus(DEFAULT_MENUS);
          localWarning = true;
        }
        attachEvents();
        els.pickDate.value = todayISO();
        renderPicks();
        renderInitial();
        document.querySelector(".app").inert = false;
        status.hidden = true;
        if (localWarning) showToast("저장된 메뉴를 읽지 못해 기본 메뉴로 시작해요.");
        void refreshPicks();
        // 웹에서는 Escape 키로 열린 편집 창이나 기록 화면을 닫아요.
        let unsubscribe;
        const updateBack = () => {
          const childOpen = $("#adminDialog").open || els.editorDialog.open || !els.recordView.hidden;
          if (childOpen && !unsubscribe) {
            unsubscribe = listenBack(() => {
              if ($("#adminDialog").open) $("#adminDialog").close();
              else if (els.editorDialog.open) els.editorDialog.close();
              else if (!els.recordView.hidden) showView("roulette");
              else closeApp().catch(() => showToast("BOL4 리캡 화면을 선택해 주세요."));
              updateBack();
            }, () => showToast("뒤로가기를 처리하지 못했어요."));
          } else if (!childOpen && unsubscribe) { unsubscribe(); unsubscribe = undefined; }
        };
        new MutationObserver(updateBack).observe(document.querySelector(".app"), { subtree: true, attributes: true, attributeFilter: ["hidden"] });
        new MutationObserver(updateBack).observe(els.editorDialog, { attributes: true, attributeFilter: ["open"] });
        new MutationObserver(updateBack).observe($("#adminDialog"), { attributes: true, attributeFilter: ["open"] });
      } catch (error) {
        status.textContent = "저장된 메뉴를 불러오지 못했어요. 앱을 닫고 다시 열어주세요.";
        console.error("App initialization failed", error);
      }
    }

    if (window.parent !== window) document.documentElement.classList.add("is-embedded");
    init();
