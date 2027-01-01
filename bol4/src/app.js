import { createRenderer } from './recap-renderer.js?v=20270101b';
import { totalDistance } from './geo.js';
import { exportVideo, getExportSupport } from './video-export.js';
import { loadState, saveState, validateBackup } from './storage.js?v=20270101b';
import { loadCities, searchCities, popularCities, onlineSearchCities } from './places.js';

import { reconcileCatalog, TRANSPORTS } from './catalog.js?v=20270101b';

const $ = selector => document.querySelector(selector);
const $$ = selector => [...document.querySelectorAll(selector)];
const YEAR = 2026;
const NEW_STATE = () => ({schemaVersion:1,year:YEAR,title:'볼빨간 순간들',origin:{name:'서울',lat:37.56829,lng:126.99778,country:'South Korea'},options:{tripMode:'roundtrip',aspect:'9:16',duration:30,theme:'coral',showCaptions:true,defaultTransport:'car'},events:[]});
const KIND = {concert:'콘서트',festival:'페스티벌',fanmeeting:'팬미팅',other:'오프 일정'};
const DIMENSIONS = {'9:16':[720,1280],'16:9':[1280,720],'1:1':[1080,1080]};
const MONTHS = ['JAN','FEB','MAR','APR','MAY','JUN','JUL','AUG','SEP','OCT','NOV','DEC'];
let state=NEW_STATE(), seed=null, world=null, renderer=null, progress=0, playing=false, raf=0, playStart=0, playFrom=0;
let previewProject=null, explicitDemo=false, toastTimer=0, saveTimer=0, saveQueue=Promise.resolve(), storageReady=true;
let autosaveBlocked=false, pendingSaves=0, savingEvent=false;
let editingId=null, editingPhoto='', photoPending=false, editToken=0;
let catalogById=new Map(), monthFilter='all', searchFilter='', onlySelected=false, transportTarget=null;
const TRANSPORT_NAMES={car:'자동차',train:'기차',plane:'비행기',walk:'도보'};
let photoToken=0, importing=false;
let placeTarget='origin', placeSearchToken=0, placeAbort=null;
let audioFile=null, exporting=false, exportController=null, resultUrl=null, resultFile=null;
let mealTab='meal', photoImages=new Map(), mapReady=false;
const support=getExportSupport();

function notify(message){const el=$('#toast');el.textContent=message;el.classList.add('visible');clearTimeout(toastTimer);toastTimer=setTimeout(()=>el.classList.remove('visible'),4200);}
function icon(name){const svg=document.createElementNS('http://www.w3.org/2000/svg','svg');const use=document.createElementNS('http://www.w3.org/2000/svg','use');use.setAttribute('href','#i-'+name);svg.append(use);svg.setAttribute('aria-hidden','true');return svg;}
function el(tag,cls,text){const node=document.createElement(tag);if(cls)node.className=cls;if(text!==undefined)node.textContent=text;return node;}
function snapshot(){return JSON.parse(JSON.stringify(state));}
function persist(){
  if(autosaveBlocked){$('#savedStatus').textContent='자동 저장 중지 · 백업 필요';return;}
  $('#savedStatus').textContent='저장 중';clearTimeout(saveTimer);
  saveTimer=setTimeout(()=>{
    saveTimer=0;pendingSaves++;
    const next=snapshot();
    saveQueue=saveQueue.catch(()=>{}).then(()=>saveState(next)).then(()=>{storageReady=true;}).catch(error=>{storageReady=false;$('#savedStatus').textContent='저장 실패';notify(error.message||'기기에 저장하지 못했어요. 기록을 백업해 주세요.');}).finally(()=>{pendingSaves--;if(storageReady&&!pendingSaves&&!saveTimer)$('#savedStatus').textContent='이 기기에 저장됨';});
  },200);
}
function visibleEvents(){return state.events.filter(e=>catalogById.has(e.id)&&e.date.startsWith(String(state.year))).sort((a,b)=>a.date.localeCompare(b.date)||(a.createdAt||0)-(b.createdAt||0));}
function located(e){return !e.locationPending && Number.isFinite(e.lat) && Number.isFinite(e.lng);}
function selectedEvents(){return visibleEvents().filter(e=>e.selected&&located(e));}
function demoEvents(){return [
 {id:'demo-1',title:'부산에서 만난 하루',date:`${state.year}-05-16`,place:'부산 · 예시 장소',city:'부산',country:'South Korea',lat:35.097,lng:129.0081,note:'기다렸던 순간',transport:'car',type:'concert'},
 {id:'demo-2',title:'제주로 떠난 주말',date:`${state.year}-08-15`,place:'제주 · 예시 장소',city:'제주',country:'South Korea',lat:33.4996,lng:126.5312,note:'좋아하는 마음을 따라',transport:'car',type:'festival'},
 {id:'demo-3',title:'도쿄에서의 마지막 밤',date:`${state.year}-11-21`,place:'도쿄 · 예시 장소',city:'도쿄',country:'Japan',lat:35.6762,lng:139.6503,note:'다음에 또 만나요',transport:'car',type:'concert'}];}
function videoEvents(events){return events.map(e=>({...e,note:e.personalNote||e.note||'',...(e.hideVenueInVideo?{lat:Math.round(e.lat*2)/2,lng:Math.round(e.lng*2)/2,place:e.city||'방문 지역',note:''}:{}),photoImage:photoImages.get(e.photo)}));}
function makeProject(){const own=selectedEvents();const demo=explicitDemo||own.length===0;return {year:state.year,title:state.title||'볼빨간 순간들',origin:{...state.origin},options:{...state.options},demo,events:videoEvents(demo?demoEvents():own)};}
function updateYearOptions(){const years=new Set([YEAR-2,YEAR-1,YEAR,YEAR+1,state.year,...state.events.map(e=>Number(e.date.slice(0,4)))]);$('#yearSelect').replaceChildren(...[...years].sort((a,b)=>b-a).map(year=>{const n=el('option',null,String(year));n.value=year;n.selected=year===state.year;return n;}));}
function updateSegment(id,value){$$(id+' button').forEach(button=>{const selected=button.dataset.value===value;button.classList.toggle('active',selected);button.setAttribute('aria-pressed',String(selected));});}
function syncControls(){updateYearOptions();updateMonthOptions();const mode=state.options.defaultTransport||'car';$('#allTransportName').textContent=TRANSPORT_NAMES[mode];$('#allTransportIcon').replaceChildren(icon(mode));$('#recapTitle').value=state.title;$('#originName').textContent=state.origin.name;$('#durationSelect').value=String(state.options.duration);$('#showCaptions').checked=state.options.showCaptions!==false;updateSegment('#tripMode',state.options.tripMode);updateSegment('#aspectOptions',state.options.aspect);updateSegment('#themeOptions',state.options.theme);$('#tripHelp').textContent=state.options.tripMode==='roundtrip'?'출발지와 각 공연장을 왕복하는 여행으로 만들어요.':'출발지에서 시작해 다음 일정으로 이어져요. 마지막 자동 복귀는 없어요.';}
function filteredEvents(){
 const q=searchFilter.trim().toLocaleLowerCase('ko-KR').replace(/\s+/g,'');
 return visibleEvents().filter(e=>(monthFilter==='all'||e.date.slice(5,7)===monthFilter)&&(!onlySelected||e.selected)&&(!q||[e.title,e.city,e.place,e.date,e.date.replaceAll('-',''),e.date.slice(5).replaceAll('-','')].join(' ').toLocaleLowerCase('ko-KR').replace(/\s+/g,'').includes(q)));
}
function updateMonthOptions(){
 const months=[...new Set(visibleEvents().map(e=>e.date.slice(5,7)))].sort();if(!months.includes(monthFilter))monthFilter='all';
 const all=el('option',null,'전체 월');all.value='all';$('#monthFilter').replaceChildren(all,...months.map(month=>{const option=el('option',null,Number(month)+'월');option.value=month;return option;}));$('#monthFilter').value=monthFilter;
}
function renderList(){
 const events=visibleEvents(),shown=filteredEvents(),list=$('#eventList');list.replaceChildren();$('#eventCount').textContent=String(events.length);$('#emptyState').hidden=events.length>0;$('#scheduleTools').hidden=!events.length;$('#noFilteredEvents').hidden=!events.length||shown.length>0;
 const pending=events.filter(e=>!located(e));$('#scheduleTip').hidden=!pending.length;$('#scheduleTip').textContent=`${pending.length}개 일정은 장소 확인 중이에요. 관리자가 위치를 등록하면 선택할 수 있어요.`;
 const available=shown.filter(located),selected=events.filter(e=>located(e)&&e.selected);$('#selectedCount').textContent=`${selected.length}개 선택`;
 $('#selectAll').checked=available.length>0&&available.every(e=>e.selected);$('#selectAll').indeterminate=available.some(e=>e.selected)&&!available.every(e=>e.selected);$('#selectAll').disabled=!available.length;
 $('#selectedOnly').setAttribute('aria-pressed',String(onlySelected));$('#selectedOnly').classList.toggle('active',onlySelected);
 for(const event of shown){
  const row=el('article','event-row'+(event.selected?' is-selected':' unselected')+(!located(event)?' is-pending':''));
  const label=el('label','event-choice'),checkbox=el('input');checkbox.type='checkbox';checkbox.id='select-'+event.id;checkbox.checked=Boolean(event.selected)&&located(event);checkbox.disabled=!located(event);checkbox.setAttribute('aria-label',event.title+' 영상에 포함');
  checkbox.addEventListener('change',()=>{event.selected=checkbox.checked;explicitDemo=false;persist();refresh();document.getElementById(checkbox.id)?.focus({preventScroll:true});});
  const date=el('div','event-date',MONTHS[Number(event.date.slice(5,7))-1]);date.append(el('strong',null,event.date.slice(8,10)));
  const detail=el('div','event-detail');detail.append(el('h3',null,event.title));
  const description=located(event)?(event.hideVenueInVideo?`${event.city||'방문 지역'} · 상세 장소 비공개`:`${event.city||event.place}${event.place&&event.place!==event.city?' · '+event.place:''}`):'장소 확인 중';detail.append(el('p',null,description));
  const note=catalogById.get(event.id)?.note;if(note)detail.append(el('p','event-note',note));label.append(checkbox,date,detail);
  const transport=el('button','transport-button');transport.type='button';transport.id='transport-'+event.id;const mode=TRANSPORTS.includes(event.transport)?event.transport:'car';transport.append(icon(mode));transport.setAttribute('aria-label',`${event.title} 교통수단 ${TRANSPORT_NAMES[mode]} 변경`);transport.title=`${TRANSPORT_NAMES[mode]} · 눌러서 변경`;transport.addEventListener('click',()=>openTransport(event.id));
  const edit=el('button','icon-button event-edit');edit.type='button';edit.setAttribute('aria-label',event.title+' 내 영상 꾸미기');edit.append(icon('edit'));edit.addEventListener('click',()=>openEvent(event.id));row.append(label,transport,edit);list.append(row);
 }
}
function openTransport(id){
 if(id!=='all'&&!catalogById.has(id))return;stopPlayback();transportTarget=id;
 const event=state.events.find(e=>e.id===id),mode=id==='all'?(state.options.defaultTransport||'car'):(event?.transport||'car');
 $('#transportContext').textContent=id==='all'?'현재 연도 목록의 교통수단을 한 번에 바꿔요. 이후 일정별로 다시 고를 수 있어요.':event.title;
 $$('#transportDialog [data-transport]').forEach(button=>{const on=button.dataset.transport===mode;button.setAttribute('aria-pressed',String(on));button.classList.toggle('active',on);});$('#transportDialog').showModal();
}
$$('#transportDialog [data-transport]').forEach(button=>button.addEventListener('click',()=>{
 const mode=button.dataset.transport;if(!TRANSPORTS.includes(mode))return;const id=transportTarget;
 if(id==='all'){visibleEvents().forEach(e=>{e.transport=mode;});state.options.defaultTransport=mode;}else{const event=state.events.find(e=>e.id===id);if(!event||!catalogById.has(id))return;event.transport=mode;}
 explicitDemo=false;$('#transportDialog').close();persist();syncControls();refresh();if(id!=='all')document.getElementById('transport-'+id)?.focus({preventScroll:true});notify(`${TRANSPORT_NAMES[mode]}로 변경했어요.`);
}));
function updatePreview(){
 stopPlayback();previewProject=makeProject();progress=0;
 const [w,h]=DIMENSIONS[state.options.aspect];const canvas=$('#recapCanvas');if(canvas.width!==w||canvas.height!==h){canvas.width=w;canvas.height=h;}
 $('#canvasWrap').classList.toggle('landscape',state.options.aspect==='16:9');$('#canvasWrap').classList.toggle('square',state.options.aspect==='1:1');
 const own=selectedEvents(),isDemo=previewProject.demo;
 $('#previewMode').textContent=isDemo?'예시 미리보기':`${state.year} · 나의 기록`;$('#previewMode').classList.toggle('own',!isDemo);
 $('#statEvents').textContent=own.length;$('#statCities').textContent=new Set(own.map(e=>`${e.country||''}:${(e.city||e.place||'').trim()}`)).size;
 $('#statDistance').replaceChildren(document.createTextNode(Math.round(own.length?totalDistance({...previewProject,events:videoEvents(own)}):0).toLocaleString('ko-KR')+' '),el('small',null,'km'));
 $('#totalTime').textContent=formatTime(state.options.duration);$('#toggleDemo').textContent=explicitDemo?'내 기록으로 돌아가기':'예시 경로 보기';
 const allowed=mapReady&&support.supported&&(own.length>0||explicitDemo);
 $('#mobileSelectionCount').textContent=`${own.length}개 선택`;$('#mobilePreview').disabled=!mapReady||!own.length;
 $('#exportButton').disabled=!allowed;$('#exportButton span').textContent=explicitDemo?'예시 영상 저장':'리캡 영상 저장';
 $('#exportHint').textContent=!support.supported?support.reason:!own.length&&!explicitDemo?'다녀온 일정을 체크하면 저장할 수 있어요.':`${support.preferred?.toUpperCase()||'영상'} · ${w} × ${h} · ${state.options.duration}초${explicitDemo?' · DEMO 표시 포함':''}`;
 renderFrame();
}
function refresh(){renderList();updatePreview();}
function formatTime(seconds){const s=Math.max(0,Math.floor(seconds));return Math.floor(s/60)+':'+String(s%60).padStart(2,'0');}
function renderFrame(){if(renderer&&previewProject){try{renderer.render(progress,previewProject);}catch(error){showBootError('미리보기를 그리지 못했어요. '+error.message);}}$('#timeline').value=String(Math.round(progress*1000));$('#currentTime').textContent=formatTime(progress*state.options.duration);}
function setPlayingUI(){const use=$('#playButton use');use.setAttribute('href',playing?'#i-pause':'#i-play');$('#playButton').setAttribute('aria-label',playing?'일시정지':'재생');$('#canvasWrap').classList.toggle('playing',playing);}
function stopPlayback(){playing=false;cancelAnimationFrame(raf);setPlayingUI();}
function togglePlayback(){if(!mapReady||exporting)return;if(playing){stopPlayback();return;}if(progress>=.999)progress=0;playing=true;playFrom=progress;playStart=performance.now();setPlayingUI();raf=requestAnimationFrame(tick);}
function tick(now){if(!playing)return;progress=Math.min(1,playFrom+(now-playStart)/(1000*state.options.duration));renderFrame();if(progress>=1)stopPlayback();else raf=requestAnimationFrame(tick);}
function showBootError(text){$('#bootError').hidden=false;$('#bootError').textContent=text;}

function openEvent(id){
 const event=state.events.find(e=>e.id===id);if(!event||!catalogById.has(id))return;
 stopPlayback();editToken++;photoToken++;photoPending=false;$('#saveEvent').disabled=false;editingId=id;editingPhoto=event.photo||'';
 $('#eventForm').reset();$('#eventScheduleName').textContent=event.title;$('#eventMeta').textContent=`${event.date.replaceAll('-','.')} · ${event.hideVenueInVideo?`${event.city} · 상세 장소 비공개`:(event.city||'장소 확인 중')}`;
 $('#eventNote').value=event.personalNote||'';$('#eventError').textContent='';$('#eventCaption').value=event.caption||'';$('#eventShowCaption').checked=event.showCaption!==false;
 const forced=catalogById.get(id).hideVenueInVideo===true;$('#hideVenue').checked=event.hideVenueInVideo===true;$('#hideVenue').disabled=forced;$('#venuePrivacyHelp').textContent=forced?'관리자가 비공개로 설정한 일정이에요. 영상에는 넓은 지역만 표시됩니다.':'영상에는 도시와 넓은 지역만 표시해요.';
 const source=$('#eventSource');source.replaceChildren();source.hidden=!event.sourceUrl;if(event.sourceUrl){const link=el('a',null,'공개 일정 자료 보기');link.href=event.sourceUrl;link.target='_blank';link.rel='noreferrer';source.append(link);}
 updatePhotoPreview();$('#eventDialog').showModal();
}
function updatePhotoPreview(){const target=$('#photoPreview');target.replaceChildren();if(editingPhoto){const img=new Image();img.src=editingPhoto;img.alt='선택한 일정 사진';target.append(img);}else target.append(icon('image'));$('#removePhoto').hidden=!editingPhoto;}
async function loadPhoto(data){if(!data||photoImages.has(data))return;const image=new Image();image.src=data;await image.decode();photoImages.set(data,image);}
async function processPhoto(file){
 if(!['image/jpeg','image/png','image/webp'].includes(file.type))throw new Error('JPG, PNG 또는 WebP 사진을 선택해 주세요.');
 if(file.size>25*1024*1024)throw new Error('사진은 25MB 이하로 선택해 주세요.');
 const url=URL.createObjectURL(file);try{const image=new Image();image.src=url;await image.decode();if(!image.naturalWidth||!image.naturalHeight)throw new Error('사진을 읽을 수 없어요.');const scale=Math.min(1,1200/Math.max(image.naturalWidth,image.naturalHeight));const canvas=document.createElement('canvas');canvas.width=Math.round(image.naturalWidth*scale);canvas.height=Math.round(image.naturalHeight*scale);const ctx=canvas.getContext('2d');ctx.fillStyle='#fff';ctx.fillRect(0,0,canvas.width,canvas.height);ctx.drawImage(image,0,0,canvas.width,canvas.height);return canvas.toDataURL('image/jpeg',.84);}finally{URL.revokeObjectURL(url);}
}
$('#eventForm').addEventListener('submit',async event=>{
 event.preventDefault();if(photoPending||savingEvent)return;$('#eventError').textContent='';
 const prior=state.events.find(e=>e.id===editingId),catalog=catalogById.get(editingId);if(!prior||!catalog)return;
 const next={...prior,personalNote:$('#eventNote').value.trim(),photo:editingPhoto,caption:$('#eventCaption').value.trim(),showCaption:$('#eventShowCaption').checked,hideVenueInVideo:catalog.hideVenueInVideo===true||$('#hideVenue').checked};
 const token=editToken;savingEvent=true;$('#saveEvent').disabled=true;
 try{validateBackup({...snapshot(),events:[next]});await loadPhoto(editingPhoto);}catch(error){$('#eventError').textContent=error.message;return;}finally{savingEvent=false;$('#saveEvent').disabled=false;}
 if(token!==editToken)return;
 state.events[state.events.indexOf(prior)]=next;explicitDemo=false;persist();refresh();$('#eventDialog').close();notify('내 영상 설정을 저장했어요.');
});
$('#choosePhoto').addEventListener('click',()=>$('#photoInput').click());
$('#photoInput').addEventListener('change',async event=>{const file=event.target.files?.[0];event.target.value='';if(!file)return;const token=++photoToken;photoPending=true;$('#saveEvent').disabled=true;$('#eventError').textContent='사진을 준비하고 있어요.';try{const data=await processPhoto(file);if(token===photoToken){editingPhoto=data;updatePhotoPreview();$('#eventError').textContent='';}}catch(error){if(token===photoToken)$('#eventError').textContent=error.message;}finally{if(token===photoToken){photoPending=false;$('#saveEvent').disabled=false;}}});
$('#removePhoto').addEventListener('click',()=>{photoToken++;photoPending=false;$('#saveEvent').disabled=false;$('#eventError').textContent='';editingPhoto='';updatePhotoPreview();});

function openPlace(){placeSearchToken++;placeAbort?.abort();$('#placeQuery').value='';$('#placeStatus').textContent='내장된 도시 목록에서 바로 선택할 수 있어요.';$('#placeDialogTitle').textContent='출발지 선택';const current=state.origin;$('#coordinateName').value=current.name||'';$('#coordinateLat').value=current.lat??'';$('#coordinateLng').value=current.lng??'';renderPlaces(popularCities());$('#placeDialog').showModal();}
function choosePlace(place){state.origin={name:place.name,city:place.city||place.name,country:place.country||'',lat:Number(place.lat),lng:Number(place.lng)};persist();syncControls();updatePreview();$('#placeDialog').close();}
function renderPlaces(places){const list=$('#placeResults');list.replaceChildren();if(!places.length){list.append(el('p','field-help','찾는 도시가 없나요? 온라인 검색이나 좌표 입력을 이용해 주세요.'));return;}for(const place of places.slice(0,40)){const button=el('button','place-result');button.type='button';button.append(icon('pin'));const desc=el('div');desc.append(el('strong',null,place.name),el('span',null,place.country||'직접 지정'));button.append(desc,el('div','place-coordinate',`${Number(place.lat).toFixed(3)} / ${Number(place.lng).toFixed(3)}`));button.addEventListener('click',()=>choosePlace(place));list.append(button);}}
$('#placeQuery').addEventListener('input',()=>{placeSearchToken++;placeAbort?.abort();const q=$('#placeQuery').value.trim();renderPlaces(q?searchCities(q):popularCities());$('#placeStatus').textContent=q?'내장 도시 검색 결과':'내장된 도시 목록에서 바로 선택할 수 있어요.';});
$('#placeSearchForm').addEventListener('submit',async event=>{event.preventDefault();const query=$('#placeQuery').value.trim();if(query.length<2){$('#placeStatus').textContent='도시 이름을 두 글자 이상 입력해 주세요.';return;}const token=++placeSearchToken;placeAbort?.abort();placeAbort=new AbortController();$('#onlineSearch').disabled=true;$('#placeStatus').textContent='도시를 찾고 있어요…';try{const results=await onlineSearchCities(query,{signal:placeAbort.signal});if(token===placeSearchToken){renderPlaces(results);$('#placeStatus').textContent=`온라인 검색 결과 ${results.length}개 · GeoNames / Open-Meteo`;}}catch(error){if(token===placeSearchToken)$('#placeStatus').textContent=error.message;}finally{$('#onlineSearch').disabled=false;}});
$('#useCoordinates').addEventListener('click',()=>{const name=$('#coordinateName').value.trim(),latInput=$('#coordinateLat').value.trim(),lngInput=$('#coordinateLng').value.trim(),lat=Number(latInput),lng=Number(lngInput);if(!name||!latInput||!lngInput||!Number.isFinite(lat)||!Number.isFinite(lng)||lat< -90||lat>90||lng< -180||lng>180){$('#placeStatus').textContent='장소 이름과 올바른 위도·경도를 입력해 주세요.';return;}choosePlace({name,city:name,lat,lng,country:''});});

function filename(extension){return `BOL4_${state.year}_${explicitDemo?'DEMO_':''}recap.${extension}`;}
function downloadBlob(blob,name){const url=URL.createObjectURL(blob);const link=document.createElement('a');link.href=url;link.download=name;document.body.append(link);link.click();link.remove();setTimeout(()=>URL.revokeObjectURL(url),60000);}
async function startExport(){
 if(exporting||!mapReady||(!selectedEvents().length&&!explicitDemo))return;
 stopPlayback();exporting=true;exportController=new AbortController();const project=makeProject();const canvas=document.createElement('canvas');[canvas.width,canvas.height]=DIMENSIONS[state.options.aspect];const exportRenderer=createRenderer(canvas,world);
 $('#exportDialogTitle').textContent='영상을 만들고 있어요';$('#exportStatus').textContent='녹화를 준비하고 있어요.';$('#exportProgress').value=0;$('#exportProgress').hidden=false;$('#exportResult').hidden=true;$('#exportInstructions').hidden=false;$('#cancelExport').textContent='만들기 취소';
 let live=$('#exportLive');if(!live){live=el('div','export-live');live.id='exportLive';$('#exportProgress').before(live);}live.hidden=false;live.replaceChildren(canvas);$('#exportDialog').showModal();
 if(resultUrl){URL.revokeObjectURL(resultUrl);resultUrl=null;}$('#resultVideo').removeAttribute('src');resultFile=null;
 try{
  const result=await exportVideo({canvas,render:p=>exportRenderer.render(p,project),duration:state.options.duration,format:'auto',fps:30,bitrate:6000000,signal:exportController.signal,audioFile,onProgress:p=>{$('#exportProgress').value=p;$('#exportStatus').textContent=`${Math.round(p*100)}% · ${formatTime(p*state.options.duration)} / ${formatTime(state.options.duration)}`;}});
  resultFile=new File([result.blob],filename(result.extension),{type:result.mimeType});resultUrl=URL.createObjectURL(result.blob);$('#resultVideo').src=resultUrl;$('#downloadVideo').href=resultUrl;$('#downloadVideo').download=resultFile.name;$('#exportDialogTitle').textContent='우리의 순간이 완성됐어요';$('#exportStatus').textContent=`${result.extension.toUpperCase()} · ${(result.blob.size/1024/1024).toFixed(1)} MB · ${state.options.duration}초`;$('#exportProgress').hidden=true;$('#exportInstructions').hidden=true;$('#exportResult').hidden=false;$('#cancelExport').textContent='닫기';
  let shareable=false;try{shareable=Boolean(navigator.canShare?.({files:[resultFile]}));}catch{}$('#shareVideo').hidden=!shareable;
 }catch(error){$('#exportProgress').hidden=true;$('#exportInstructions').hidden=true;$('#exportDialogTitle').textContent=error.name==='AbortError'?'영상 만들기를 취소했어요':'영상을 저장하지 못했어요';$('#exportStatus').textContent=error.name==='AbortError'?'일정은 그대로 보관되어 있어요.':error.message;$('#cancelExport').textContent='닫기';}
 finally{exporting=false;exportController=null;live.hidden=true;live.replaceChildren();}
}
$('#exportButton').addEventListener('click',startExport);
$('#cancelExport').addEventListener('click',()=>{if(exporting){exportController?.abort();return;}$('#resultVideo').pause();$('#exportDialog').close();});
$('#exportDialog').addEventListener('cancel',event=>{if(exporting){event.preventDefault();exportController?.abort();}else $('#resultVideo').pause();});
$('#shareVideo').addEventListener('click',async()=>{if(!resultFile)return;try{await navigator.share({files:[resultFile],title:`BOL4 ${state.year} recap`});}catch(error){if(error.name!=='AbortError')notify('공유하지 못했어요. 영상 다운로드로 저장해 주세요.');}});
$('#chooseAudio').addEventListener('click',()=>$('#audioInput').click());
$('#audioInput').addEventListener('change',event=>{const file=event.target.files?.[0];event.target.value='';if(!file)return;if(file.size>64*1024*1024){notify('오디오 파일은 64MB 이하로 선택해 주세요.');return;}if(!file.type.startsWith('audio/')&&!/\.(mp3|m4a|wav|aac|ogg|opus|flac)$/i.test(file.name)){notify('오디오 파일을 선택해 주세요.');return;}audioFile=file;$('#audioName').textContent=file.name;$('#audioDescription').textContent='저장 영상에 포함 · 미리보기는 무음';$('#removeAudio').hidden=false;$('#chooseAudio').textContent='변경';});
$('#removeAudio').addEventListener('click',()=>{audioFile=null;$('#audioName').textContent='배경음악';$('#audioDescription').textContent='내 오디오 파일을 넣을 수 있어요.';$('#removeAudio').hidden=true;$('#chooseAudio').textContent='파일 선택';});

$('#backupData').addEventListener('click',()=>{downloadBlob(new Blob([JSON.stringify(snapshot(),null,2)],{type:'application/json'}),`BOL4_${state.year}_backup.json`);notify('일정과 사진을 백업했어요.');});
$('#importData').addEventListener('click',()=>$('#importInput').click());
$('#importInput').addEventListener('change',async event=>{
 const file=event.target.files?.[0];event.target.value='';if(!file||importing)return;importing=true;$('#importData').disabled=true;$('#dataError').textContent='';try{
  if(file.size>64*1024*1024)throw new Error('백업 파일은 64MB 이하로 선택해 주세요.');const imported=validateBackup(JSON.parse(await file.text()));const replaced=imported.events.filter(e=>state.events.some(x=>x.id===e.id)).length;
  if(!confirm(`${imported.events.length}개 기록의 개인 설정을 불러올까요? 현재 공용 스케줄에 맞춰 방문 체크·교통수단·사진·문구를 복원해요. 목록 밖 기록은 백업용으로만 보관됩니다.`))return;
  const merged=new Map(state.events.map(e=>[e.id,e]));imported.events.forEach(e=>merged.set(e.id,e));const next=validateBackup({...imported,events:[...merged.values()]});
  const imageResults=await Promise.allSettled(next.events.filter(e=>e.photo).map(e=>loadPhoto(e.photo)));if(imageResults.some(r=>r.status==='rejected'))throw new Error('백업에 읽을 수 없는 사진이 있어요. 원본 백업 파일을 확인해 주세요.');
  const latest=new Map(state.events.map(e=>[e.id,e]));imported.events.forEach(e=>latest.set(e.id,e));const combined=reconcileCatalog(seed,[...latest.values()]);state=validateBackup({...imported,events:[...combined.events,...combined.unmatchedEvents]});explicitDemo=false;autosaveBlocked=false;persist();syncControls();refresh();$('#dataDialog').close();notify(`${imported.events.length}개 일정을 불러왔어요.`);
 }catch(error){$('#dataError').textContent=error instanceof SyntaxError?'올바른 JSON 백업 파일을 선택해 주세요.':error.message;}finally{importing=false;$('#importData').disabled=false;}
});

function setView(view){stopPlayback();$$('.main-tab').forEach(button=>{const active=button.dataset.view===view;button.classList.toggle('active',active);button.setAttribute('aria-pressed',String(active));});$('#recapView').hidden=view!=='recap';$('#mealView').hidden=view==='recap';$('#mobileSummary').hidden=view!=='recap';if(view!=='recap'){mealTab=view;const frame=$('#mealFrame');if(!frame.getAttribute('src'))frame.src='./jemechu/index.html';else setMealTab();}}
function setMealTab(){try{const doc=$('#mealFrame').contentDocument;doc?.querySelector(mealTab==='records'?'#recordTab':'#rouletteTab')?.click();}catch{}}
$('#mealFrame').addEventListener('load',()=>{setMealTab();try{const doc=$('#mealFrame').contentDocument;const content=doc.querySelector('.app');if(content){const observer=new ResizeObserver(()=>{$('#mealFrame').style.height=Math.max(760,Math.ceil(content.getBoundingClientRect().height)+64)+'px';});observer.observe(content);}}catch{}});
$$('.main-tab').forEach(button=>button.addEventListener('click',()=>setView(button.dataset.view)));
$('#chooseOrigin').addEventListener('click',()=>openPlace());
$('#allTransport').addEventListener('click',()=>openTransport('all'));
$('#scheduleQuery').addEventListener('input',()=>{searchFilter=$('#scheduleQuery').value;renderList();});
$('#monthFilter').addEventListener('change',()=>{monthFilter=$('#monthFilter').value;renderList();});
$('#selectedOnly').addEventListener('click',()=>{onlySelected=!onlySelected;renderList();});
const jumpTo=selector=>$(selector).scrollIntoView({behavior:matchMedia('(prefers-reduced-motion: reduce)').matches?'instant':'smooth',block:'start'});
$('#mobileSettings').addEventListener('click',()=>jumpTo('.route-card'));
$('#mobilePreview').addEventListener('click',()=>jumpTo('.preview-column'));
$('#yearSelect').addEventListener('change',()=>{state.year=Number($('#yearSelect').value);monthFilter='all';explicitDemo=false;persist();syncControls();refresh();});
$('#selectAll').addEventListener('change',()=>{const checked=$('#selectAll').checked;filteredEvents().filter(located).forEach(e=>e.selected=checked);explicitDemo=false;persist();refresh();});
$('#recapTitle').addEventListener('input',()=>{state.title=$('#recapTitle').value;persist();updatePreview();});
$('#showCaptions').addEventListener('change',()=>{state.options.showCaptions=$('#showCaptions').checked;persist();updatePreview();});
for(const [id,key] of [['#tripMode','tripMode'],['#aspectOptions','aspect'],['#themeOptions','theme']])$$(id+' button').forEach(button=>button.addEventListener('click',()=>{state.options[key]=button.dataset.value;persist();syncControls();updatePreview();}));
$('#durationSelect').addEventListener('change',()=>{state.options.duration=Number($('#durationSelect').value);persist();updatePreview();});
$('#playButton').addEventListener('click',togglePlayback);$('#overlayPlay').addEventListener('click',togglePlayback);$('#recapCanvas').addEventListener('click',()=>{if(playing)stopPlayback();});
$('#timeline').addEventListener('input',()=>{stopPlayback();progress=Number($('#timeline').value)/1000;renderFrame();});
$('#restartPreview').addEventListener('click',()=>{stopPlayback();progress=0;renderFrame();togglePlayback();});
$('#toggleDemo').addEventListener('click',()=>{explicitDemo=!explicitDemo;updatePreview();if(explicitDemo)togglePlayback();});
$('#openData').addEventListener('click',()=>{$('#dataError').textContent='';$('#dataDialog').showModal();});$('#openHelp').addEventListener('click',()=>$('#helpDialog').showModal());
$$('[data-close]').forEach(button=>button.addEventListener('click',()=>document.getElementById(button.dataset.close).close()));
$('#placeDialog').addEventListener('close',()=>{placeSearchToken++;placeAbort?.abort();});
$('#eventDialog').addEventListener('close',()=>{editToken++;photoToken++;photoPending=false;});
document.addEventListener('visibilitychange',()=>{if(document.hidden)stopPlayback();});
window.addEventListener('beforeunload',event=>{if(exporting||!storageReady||saveTimer||pendingSaves){event.preventDefault();event.returnValue='';}});

async function initialize(){
 $('#recapView').inert=true;$('#mobilePreview').disabled=true;$('#openData').disabled=true;
 syncControls();renderList();
 const results=await Promise.allSettled([
  loadState(),
  fetch('./assets/world-land.geojson',{signal:AbortSignal.timeout?.(15000)}).then(r=>{if(!r.ok)throw new Error('지도 파일을 불러오지 못했어요.');return r.json();}),
  loadCities(),
  fetch('./assets/schedule-seed.json',{cache:'no-cache',signal:AbortSignal.timeout?.(15000)}).then(r=>r.ok?r.json():null),
 ]);
 const [saved,map,cities,preset]=results;
 if(saved.status==='fulfilled'&&saved.value){try{state=validateBackup(saved.value);}catch(error){showBootError('저장된 기록을 읽지 못해 기존 기록을 보호하려고 자동 저장을 중지했어요. 백업 파일을 불러와 주세요. '+error.message);storageReady=false;autosaveBlocked=true;}}
 else if(saved.status==='rejected'){storageReady=false;autosaveBlocked=true;showBootError('저장된 기록을 읽지 못해 자동 저장을 중지했어요. 지금 만든 내용은 JSON으로 백업할 수 있어요. 정상 백업을 불러오면 자동 저장을 다시 시작해요.');}
 try{if(preset.status!=='fulfilled'||!preset.value)throw new Error('목록 파일을 받지 못했어요.');seed=validateBackup(preset.value);catalogById=new Map(seed.events.map(event=>[event.id,event]));}catch(error){autosaveBlocked=true;showBootError('공용 스케줄을 불러오지 못해 기존 기록을 보호하려고 자동 저장을 중지했어요. 새로고침하거나 기존 기록을 백업해 주세요. '+error.message);}
 if(seed?.events?.length){try{const combined=reconcileCatalog(seed,state);state=validateBackup({...state,events:[...combined.events,...combined.unmatchedEvents]});if(!autosaveBlocked)persist();}catch(error){autosaveBlocked=true;showBootError('공용 일정과 개인 기록을 합치지 못했어요. 기존 기록을 백업해 주세요. '+error.message);}}
 const photos=await Promise.allSettled(state.events.filter(e=>e.photo).map(e=>loadPhoto(e.photo)));if(photos.some(r=>r.status==='rejected'))notify('일부 사진을 읽지 못했어요. 해당 일정의 사진을 다시 선택해 주세요.');
 if(cities.status==='rejected')notify('도시 목록을 불러오지 못했어요. 온라인 검색 또는 좌표 입력을 사용해 주세요.');
 if(map.status==='fulfilled'){try{world=map.value;renderer=createRenderer($('#recapCanvas'),world);mapReady=true;$('#mapLoading').hidden=true;}catch(error){showBootError(error.message);}}
 else{$('#mapLoading').textContent='지도 파일을 불러오지 못했어요. 페이지를 새로고침해 주세요.';showBootError(map.reason.message);}
 if(document.fonts?.ready)await document.fonts.ready;
 syncControls();refresh();$('#recapView').inert=false;$('#openData').disabled=false;
}
initialize().catch(error=>{autosaveBlocked=true;showBootError('앱을 시작하지 못했어요. '+error.message);$('#recapView').inert=false;$('#openData').disabled=false;});
