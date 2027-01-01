import { makeLegs, totalDistance, unwrapLongitude, interpolateRoute } from './geo.js';

const RAD = Math.PI / 180;
const TAU = Math.PI * 2;
const FONT = '"Pretendard", "Apple SD Gothic Neo", "Malgun Gothic", "Noto Sans CJK KR", Arial, sans-serif';
const clamp = (v, min = 0, max = 1) => Math.max(min, Math.min(max, v));
const ease = t => { t = clamp(t); return t * t * (3 - 2 * t); };
const mix = (a, b, t) => a + (b - a) * t;
const merc = lat => Math.log(Math.tan(Math.PI / 4 + clamp(lat, -84, 84) * RAD / 2));
const comma = n => Math.round(n).toLocaleString('en-US');
const palettes = {
  coral: { bg: '#fff', sea: '#fff', land: '#f4f6f7', coast: '#d7dde0', grid: '#f1f3f5', ink: '#252f39', muted: '#748088', accent: '#ed5b65', accentDark: '#c74350', card: 'rgba(255,255,255,.96)', faint: '#fff0f0', line: '#d6dce0' },
  night: { bg: '#13232c', sea: '#172c35', land: '#263e43', coast: '#496162', grid: '#223b44', ink: '#f6f1e9', muted: '#afc1bc', accent: '#ff9398', accentDark: '#ffb5b9', card: 'rgba(29,48,57,.97)', faint: '#39434a', line: '#496b6c' }
};
const cities = [
  ['서울',37.5665,126.978],['부산',35.1796,129.0756],['대구',35.8714,128.6014],['대전',36.3504,127.3845],
  ['광주',35.1595,126.8526],['제주',33.4996,126.5312],['강릉',37.7519,128.8761],
  ['Tokyo',35.6762,139.6503],['Osaka',34.6937,135.5023],['Fukuoka',33.5902,130.4017],
  ['Taipei',25.033,121.5654],['Hong Kong',22.3193,114.1694],['Bangkok',13.7563,100.5018],
  ['Singapore',1.3521,103.8198],['Manila',14.5995,120.9842],['Jakarta',-6.2088,106.8456],
  ['Beijing',39.9042,116.4074],['Shanghai',31.2304,121.4737],['Sydney',-33.8688,151.2093],
  ['London',51.5072,-.1276],['Paris',48.8566,2.3522],['Los Angeles',34.0522,-118.2437],['New York',40.7128,-74.006]
];

function rounded(ctx, x, y, w, h, r) {
  r = Math.min(r, w / 2, h / 2);
  ctx.beginPath();
  if (ctx.roundRect) ctx.roundRect(x, y, w, h, r);
  else { ctx.moveTo(x+r,y); ctx.arcTo(x+w,y,x+w,y+h,r); ctx.arcTo(x+w,y+h,x,y+h,r); ctx.arcTo(x,y+h,x,y,r); ctx.arcTo(x,y,x+w,y,r); }
  ctx.closePath();
}
function fitText(ctx, text, maxWidth, maxSize, weight = 700, minSize = 15) {
  let size = maxSize;
  ctx.font = `${weight} ${size}px ${FONT}`;
  while (size > minSize && ctx.measureText(text).width > maxWidth) { size--; ctx.font = `${weight} ${size}px ${FONT}`; }
  return size;
}
function truncate(ctx, text, maxWidth) {
  if (ctx.measureText(text).width <= maxWidth) return text;
  while (text.length > 0 && ctx.measureText(text + '…').width > maxWidth) text = text.slice(0, -1);
  return text + '…';
}
function lines(ctx, text, maxWidth, maxLines = 2) {
  if(maxLines<=1)return [truncate(ctx,String(text||'').replaceAll('\n',' '),maxWidth)];
  const output = []; let current = '';
  for (const ch of String(text || '')) {
    if (ch === '\n' || (current && ctx.measureText(current + ch).width > maxWidth)) {
      output.push(current); current = ch === '\n' ? '' : ch;
      if (output.length === maxLines - 1) break;
    } else current += ch;
  }
  if (output.length < maxLines - 1) { output.push(current); return output; }
  const used = output.join('').length;
  output.push(truncate(ctx, String(text || '').slice(used).replaceAll('\n', ' '), maxWidth));
  return output;
}
function label(ctx, text, x, y, size, color, weight = 500, align = 'left') {
  ctx.font = `${weight} ${size}px ${FONT}`; ctx.fillStyle = color; ctx.textAlign = align; ctx.textBaseline = 'middle'; ctx.fillText(text, x, y);
}
function dot(ctx, x, y, radius, fill) { ctx.beginPath(); ctx.arc(x, y, radius, 0, TAU); ctx.fillStyle = fill; ctx.fill(); }
function heart(ctx, x, y, s, color) {
  ctx.save(); ctx.translate(x, y); ctx.scale(s, s); ctx.beginPath();
  ctx.moveTo(0, 7); ctx.bezierCurveTo(-13, -1, -10, -11, -3, -8); ctx.bezierCurveTo(-1,-7,0,-5,0,-5); ctx.bezierCurveTo(8,-16,17,-4,0,7);
  ctx.fillStyle = color; ctx.fill(); ctx.restore();
}

// Keep projected coastlines as independent polygons. A single global Path2D can
// make software-backed browser canvases tessellate tens of thousands of invisible
// vertices on every frame, particularly when exporting a zoomed-in view.
function buildLandGeometry(geojson) {
  const polygons = [];
  for (const feature of geojson?.features || []) {
    const geom = feature.geometry;
    const source = geom?.type === 'MultiPolygon' ? geom.coordinates : geom?.type === 'Polygon' ? [geom.coordinates] : [];
    for (const polygon of source) {
      let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
      const rings = [];
      for (const ring of polygon) {
        if (ring.length < 3) continue;
        let reference = Number(ring[0][0]) || 0;
        const points = [];
        for (const [lng, lat] of ring) {
          const unwrapped = unwrapLongitude(lng, reference); reference = unwrapped;
          const x = unwrapped * RAD, y = merc(lat);
          points.push(x, y);
          minX = Math.min(minX, x); maxX = Math.max(maxX, x);
          minY = Math.min(minY, y); maxY = Math.max(maxY, y);
        }
        rings.push(points);
      }
      if (rings.length) polygons.push({ rings, minX, maxX, minY, maxY, lods: new Map() });
    }
  }
  return polygons;
}

// Ramer-Douglas-Peucker in projected coordinates, with subpixel error at the
// current zoom. Closed rings retain their closure and tiny rings stay intact.
function simplifyRing(points, tolerance) {
  const count = points.length / 2;
  if (count < 9) return points;
  const keep = new Uint8Array(count), stack = [0, count - 1], squared = tolerance * tolerance;
  keep[0] = keep[count - 1] = 1;
  while (stack.length) {
    const last = stack.pop(), first = stack.pop();
    const ax = points[first * 2], ay = points[first * 2 + 1];
    const dx = points[last * 2] - ax, dy = points[last * 2 + 1] - ay, length = dx * dx + dy * dy;
    let furthest = squared, index = -1;
    for (let i = first + 1; i < last; i++) {
      const px = points[i * 2] - ax, py = points[i * 2 + 1] - ay;
      const t = length ? clamp((px * dx + py * dy) / length) : 0;
      const ex = px - dx * t, ey = py - dy * t, distance = ex * ex + ey * ey;
      if (distance > furthest) { furthest = distance; index = i; }
    }
    if (index !== -1) { keep[index] = 1; stack.push(first, index, index, last); }
  }
  const result = [];
  for (let i = 0; i < count; i++) if (keep[i]) result.push(points[i * 2], points[i * 2 + 1]);
  return result.length >= 8 ? result : points;
}

function polygonRings(polygon, scale) {
  const level = Math.floor(Math.log2(.35 / Math.max(1, scale)));
  let rings = polygon.lods.get(level);
  if (!rings) {
    rings = polygon.rings.map(points => simplifyRing(points, 2 ** level));
    polygon.lods.set(level, rings);
    if (polygon.lods.size > 5) polygon.lods.delete(polygon.lods.keys().next().value);
  }
  return rings;
}

// Clip before rasterization, not just with ctx.clip(): the latter still sends
// enormous offscreen continent paths to the graphics engine. The clip boundary
// sits beyond the visible map so no artificial coastline edges are visible.
function clipRing(points, minimumX, maximumX, minimumY, maximumY) {
  let output = points;
  for (let edge = 0; edge < 4 && output.length; edge++) {
    const input = output; output = [];
    const axis = edge < 2 ? 0 : 1;
    const boundary = [minimumX, maximumX, minimumY, maximumY][edge];
    const above = edge === 0 || edge === 2;
    let sx = input[input.length - 2], sy = input[input.length - 1];
    let previousInside = above ? (axis ? sy : sx) >= boundary : (axis ? sy : sx) <= boundary;
    for (let i = 0; i < input.length; i += 2) {
      const ex = input[i], ey = input[i + 1];
      const currentInside = above ? (axis ? ey : ex) >= boundary : (axis ? ey : ex) <= boundary;
      if (currentInside !== previousInside) {
        const denominator = axis ? ey - sy : ex - sx;
        const t = denominator ? (boundary - (axis ? sy : sx)) / denominator : 0;
        output.push(axis ? sx + (ex - sx) * t : boundary, axis ? boundary : sy + (ey - sy) * t);
      }
      if (currentInside) output.push(ex, ey);
      sx = ex; sy = ey; previousInside = currentInside;
    }
  }
  return output;
}

function visibleLandPath(polygons, camera, rect, unit) {
  const path = new Path2D(), margin = 32 * unit;
  const halfWidth = (rect.w / 2 + margin) / camera.scale;
  const halfHeight = (rect.h / 2 + 65 * unit + margin) / camera.scale;
  const minimumX = camera.x - halfWidth, maximumX = camera.x + halfWidth;
  const minimumY = camera.y - halfHeight, maximumY = camera.y + halfHeight;
  const cx = rect.x + rect.w / 2, cy = rect.y + rect.h / 2;
  for (const polygon of polygons) {
    if (polygon.maxY < minimumY || polygon.minY > maximumY) continue;
    if ((polygon.maxX - polygon.minX) * camera.scale < .45 * unit
      && (polygon.maxY - polygon.minY) * camera.scale < .45 * unit) continue;
    const firstCopy = Math.ceil((minimumX - polygon.maxX) / TAU);
    const lastCopy = Math.floor((maximumX - polygon.minX) / TAU);
    if (firstCopy > lastCopy) continue;
    const rings = polygonRings(polygon, camera.scale);
    for (let copy = firstCopy; copy <= lastCopy; copy++) {
      const shift = copy * TAU;
      const fullyVisible = polygon.minX + shift >= minimumX && polygon.maxX + shift <= maximumX
        && polygon.minY >= minimumY && polygon.maxY <= maximumY;
      for (const ring of rings) {
        const points = fullyVisible ? ring : clipRing(ring, minimumX - shift, maximumX - shift, minimumY, maximumY);
        if (points.length < 6) continue;
        for (let i = 0; i < points.length; i += 2) {
          const x = cx + (points[i] + shift - camera.x) * camera.scale;
          const y = cy - (points[i + 1] - camera.y) * camera.scale;
          if (!i) path.moveTo(x, y); else path.lineTo(x, y);
        }
        path.closePath();
      }
    }
  }
  return path;
}
function prepareLegs(project) {
  let reference = Number(project.origin?.lng || 126.978);
  return makeLegs(project).map(leg => {
    const from = { ...leg.from, lng: unwrapLongitude(leg.from.lng, reference) };
    const to = { ...leg.to, lng: unwrapLongitude(leg.to.lng, from.lng) };
    reference = to.lng;
    return { ...leg, from, to, transport: transportMode(leg.event?.transport) };
  });
}
function overviewCamera(legs, rect, origin) {
  const points = legs.length ? legs.flatMap(leg => [leg.from, leg.to]) : [origin];
  let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
  points.forEach(p => { const x = p.lng * RAD, y = merc(p.lat); minX = Math.min(minX,x); maxX = Math.max(maxX,x); minY = Math.min(minY,y); maxY = Math.max(maxY,y); });
  const w = Math.max(maxX - minX, .055), h = Math.max(maxY - minY, .055);
  return {x:(minX+maxX)/2,y:(minY+maxY)/2,scale:Math.min(rect.w*.66/w,rect.h*.68/h)};
}
function cameraForLeg(leg, t, rect) {
  const moveT = ease(clamp(t / .76));
  const pos = interpolateRoute(leg.from, leg.to, moveT);
  const focusScale = Math.min(rect.w, rect.h) / .08;
  const bounds = overviewCamera([leg], rect, leg.from);
  const zoomOut = Math.sin(Math.PI * moveT) ** .85;
  return { x: pos.lng * RAD, y: merc(pos.lat), scale: mix(focusScale, Math.min(focusScale, bounds.scale), zoomOut), moveT, pos };
}
function blendCamera(a,b,t) { return {x:mix(a.x,b.x,t),y:mix(a.y,b.y,t),scale:Math.exp(mix(Math.log(a.scale),Math.log(b.scale),t))}; }
function screenPoint(point, camera, rect) {
  const lng = unwrapLongitude(point.lng, camera.x / RAD);
  return {x:rect.x+rect.w/2+(lng*RAD-camera.x)*camera.scale,y:rect.y+rect.h/2-(merc(point.lat)-camera.y)*camera.scale};
}
function projectedPoint(x, y, camera, rect) {
  // Longitude wrapping is arithmetic here; latitude projection was cached.
  x += Math.round((camera.x - x) / TAU) * TAU;
  return { x: rect.x + rect.w / 2 + (x - camera.x) * camera.scale,
    y: rect.y + rect.h / 2 - (y - camera.y) * camera.scale };
}
function routePoints(leg, camera, rect, end = 1) {
  const points = [], count = 64, last = Math.floor(clamp(end) * count);
  for (let i = 0; i <= last; i++) points.push(projectedPoint(leg.mapSamples[i * 2], leg.mapSamples[i * 2 + 1], camera, rect));
  if (end < 1) points.push(screenPoint(interpolateRoute(leg.from, leg.to, clamp(end)), camera, rect));
  return points;
}
function sampleLeg(leg) {
  const samples = new Float64Array(130);
  for (let i = 0; i <= 64; i++) {
    const point = interpolateRoute(leg.from, leg.to, i / 64);
    samples[i * 2] = point.lng * RAD; samples[i * 2 + 1] = merc(point.lat);
  }
  leg.mapSamples = samples;
  return leg;
}
function traceRoute(ctx, points) {
  ctx.beginPath(); let previous;
  for (const p of points) { if (!previous || Math.abs(p.x-previous.x)>3000) ctx.moveTo(p.x,p.y); else ctx.lineTo(p.x,p.y); previous=p; }
}
function transportMode(value) {
  const mode=String(value||'').trim().toLowerCase();
  if(['plane','flight','비행기'].includes(mode))return 'plane';
  if(['train','기차'].includes(mode))return 'train';
  if(['walk','walking','foot','shoe','도보','걷기'].includes(mode))return 'walk';
  return 'car';
}

// All four icons face right before rotating to follow the route. Shapes are
// drawn directly so preview and video export use the same portable artwork.
function vehicle(ctx, x, y, angle, transport, size, palette) {
  ctx.save();ctx.translate(x,y);ctx.rotate(angle);ctx.scale(size,size);
  ctx.lineJoin='round';ctx.lineCap='round';
  ctx.fillStyle=palette.accent;ctx.strokeStyle=palette.card;ctx.lineWidth=2;
  const shadow=()=>{ctx.shadowColor='rgba(31,42,47,.25)';ctx.shadowBlur=10;ctx.shadowOffsetY=3;};
  if(transport==='plane'){
    shadow();
    ctx.beginPath();ctx.moveTo(20,0);ctx.lineTo(1,-5);ctx.lineTo(-8,-18);ctx.lineTo(-14,-18);ctx.lineTo(-8,-3);ctx.lineTo(-20,-6);ctx.lineTo(-23,-2);ctx.lineTo(-13,1);ctx.lineTo(-23,5);ctx.lineTo(-20,9);ctx.lineTo(-7,5);ctx.lineTo(-13,19);ctx.lineTo(-7,19);ctx.lineTo(2,6);ctx.closePath();ctx.fill();ctx.stroke();
  }else if(transport==='train'){
    // Rails and sleepers distinguish the long carriage from the road vehicle.
    ctx.strokeStyle=palette.ink;ctx.lineWidth=1.8;ctx.beginPath();
    ctx.moveTo(-28,-17);ctx.lineTo(28,-17);ctx.moveTo(-28,17);ctx.lineTo(28,17);
    for(let sx=-24;sx<=24;sx+=12){ctx.moveTo(sx,-20);ctx.lineTo(sx,20);}ctx.stroke();
    shadow();ctx.strokeStyle=palette.card;ctx.lineWidth=2;
    rounded(ctx,-25,-12,50,24,10);ctx.fill();ctx.stroke();ctx.shadowColor='transparent';
    ctx.fillStyle=palette.card;
    rounded(ctx,-18,-7,10,14,2);ctx.fill();rounded(ctx,-4,-7,10,14,2);ctx.fill();
    ctx.beginPath();ctx.moveTo(12,-8);ctx.lineTo(18,-6);ctx.quadraticCurveTo(23,0,18,6);ctx.lineTo(12,8);ctx.closePath();ctx.fill();
  }else if(transport==='walk'){
    // A high heel collar, three laces and a contrasting sole read as a sneaker.
    shadow();ctx.beginPath();ctx.moveTo(-21,8);ctx.lineTo(-19,-11);ctx.lineTo(-11,-13);
    ctx.lineTo(-5,-4);ctx.lineTo(4,1);ctx.lineTo(18,4);ctx.quadraticCurveTo(24,6,23,12);
    ctx.lineTo(-22,12);ctx.closePath();ctx.fill();ctx.stroke();ctx.shadowColor='transparent';
    ctx.fillStyle=palette.card;ctx.beginPath();ctx.moveTo(-17,-9);ctx.lineTo(-12,-10);ctx.lineTo(-8,-5);ctx.lineTo(-17,-3);ctx.closePath();ctx.fill();
    ctx.strokeStyle=palette.card;ctx.lineWidth=2.2;ctx.beginPath();
    ctx.moveTo(-7,-2);ctx.lineTo(-10,3);ctx.moveTo(-2,0);ctx.lineTo(-5,5);ctx.moveTo(3,2);ctx.lineTo(0,7);ctx.stroke();
    ctx.strokeStyle=palette.accentDark;ctx.lineWidth=1.5;ctx.beginPath();ctx.moveTo(-22,9);
    ctx.quadraticCurveTo(0,13,23,10);ctx.lineTo(23,15);ctx.quadraticCurveTo(0,17,-23,14);ctx.closePath();ctx.fill();ctx.stroke();
  }else{
    // Four dark tyres and separate front/rear glazing make the default a car.
    ctx.fillStyle=palette.ink;
    for(const tx of [-15,8])for(const ty of [-17,10]){rounded(ctx,tx,ty,8,7,2);ctx.fill();}
    shadow();ctx.fillStyle=palette.accent;rounded(ctx,-22,-12,44,24,8);ctx.fill();ctx.stroke();ctx.shadowColor='transparent';
    ctx.fillStyle=palette.card;rounded(ctx,-15,-7,8,14,2);ctx.fill();
    ctx.beginPath();ctx.moveTo(5,-8);ctx.lineTo(13,-6);ctx.lineTo(15,6);ctx.lineTo(5,8);ctx.closePath();ctx.fill();
    ctx.strokeStyle=palette.card;ctx.lineWidth=2;ctx.beginPath();ctx.moveTo(18,-7);ctx.lineTo(20,-5);ctx.moveTo(18,7);ctx.lineTo(20,5);ctx.stroke();
  }
  ctx.restore();
}
function coverImage(ctx,img,x,y,w,h,r) {
  if (!img || !(img.naturalWidth || img.width)) return false;
  try {
    const iw=img.naturalWidth||img.width, ih=img.naturalHeight||img.height, scale=Math.max(w/iw,h/ih);
    ctx.save();rounded(ctx,x,y,w,h,r);ctx.clip();ctx.drawImage(img,x+(w-iw*scale)/2,y+(h-ih*scale)/2,iw*scale,ih*scale);ctx.restore();return true;
  } catch { return false; }
}

function videoLocation(event) {
  return String(event.hideVenueInVideo ? event.city || '방문지' : event.place || event.city || '');
}

/** Deterministic Canvas renderer: render the same progress for preview and export. */
export function createRenderer(canvas, worldGeoJSON) {
  const ctx = canvas.getContext('2d');
  if (!ctx) throw new Error('이 브라우저는 지도 그리기를 지원하지 않아요.');
  const landGeometry = buildLandGeometry(worldGeoJSON);
  let cachedLandKey = '', cachedLandPath;
  const preparedProjects = new WeakMap();

  function prepareProject(project, origin) {
    const sourceEvents = project.events || [];
    const key = `${origin.lat}|${origin.lng}|${project.options?.tripMode}|${sourceEvents.map(event => `${event.id}:${event.lat}:${event.lng}:${event.transport}:${Boolean(event.locationPending)}:${Boolean(event.hideVenueInVideo)}:${event.showCaption !== false}:${String(event.caption || '')}`).join(';')}`;
    const cached = preparedProjects.get(project);
    if (cached?.key === key && cached.sourceEvents === sourceEvents) return cached;
    const events = sourceEvents.filter(event => !event.locationPending && typeof event.lat === 'number' && typeof event.lng === 'number' && Number.isFinite(event.lat) && Number.isFinite(event.lng));
    const legs = prepareLegs({ ...project, origin, events }).map(sampleLeg);
    const prefix = [0];
    for (const leg of legs) prefix.push(prefix.at(-1) + leg.distance);
    const prepared = { key, sourceEvents, events, legs, prefix, total: prefix.at(-1) };
    preparedProjects.set(project, prepared);
    return prepared;
  }

  function render(progress = 0, project = {}) {
    progress=clamp(Number(progress)||0);
    const W=canvas.width,H=canvas.height,unit=Math.min(W,H)/720;
    const portrait=H>W*1.15,landscape=W>H*1.2;
    const p=palettes[project.options?.theme]||palettes.coral;
    const origin={lat:37.5665,lng:126.978,name:'서울',...project.origin};
    const { events, legs, prefix, total } = prepareProject(project, origin);
    const pad=44*unit;
    const introEnd=.12,outroStart=.88;
    const journey=clamp((progress-introEnd)/(outroStart-introEnd));
    const index=legs.length?Math.min(legs.length-1,Math.floor(journey*legs.length)):0;
    const leg=legs[index];
    const intro=progress<introEnd,outro=progress>=outroStart;
    const showCaptions=project.options?.showCaptions!==false;
    const showCard=intro||outro||!leg||(showCaptions&&leg.event.showCaption!==false);
    const mapRect=portrait?{x:0,y:220*unit,w:W,h:H-525*unit}:landscape?{x:0,y:135*unit,w:W*.69,h:H-200*unit}:{x:0,y:145*unit,w:W,h:H-340*unit};
    if(!showCard){mapRect.w=W;mapRect.h=H-mapRect.y-90*unit;}
    const overview=overviewCamera(legs,mapRect,origin);
    const local=journey===1?1:journey*legs.length-index;
    const activeCam=leg?cameraForLeg(leg,local,mapRect):overview;
    let camera=activeCam;
    if(progress<introEnd&&legs.length)camera=blendCamera(overview,cameraForLeg(legs[0],0,mapRect),ease(progress/introEnd));
    else if(progress>=outroStart&&legs.length)camera=blendCamera(activeCam,overview,ease((progress-outroStart)/(1-outroStart)));
    const currentMove=activeCam.moveT||0;
    const traveled=(prefix[index] || 0)+(leg?leg.distance*(intro?0:outro?1:currentMove):0);

    ctx.save();ctx.setTransform(1,0,0,1,0,0);ctx.clearRect(0,0,W,H);ctx.fillStyle=p.bg;ctx.fillRect(0,0,W,H);
    drawMap(camera,mapRect,p,unit,legs,index,currentMove,intro,outro,origin,progress,showCaptions);
    // Quiet top and bottom fades keep labels readable while the map moves.
    const topFade=ctx.createLinearGradient(0,mapRect.y-50*unit,0,mapRect.y+70*unit);topFade.addColorStop(0,p.bg);topFade.addColorStop(1,palettes[project.options?.theme]===palettes.night?'rgba(19,35,44,0)':'rgba(255,255,255,0)');ctx.fillStyle=topFade;ctx.fillRect(0,0,W,mapRect.y+70*unit);
    const bottomStart=mapRect.y+mapRect.h-55*unit;
    const bottomFade=ctx.createLinearGradient(0,bottomStart,0,bottomStart+100*unit);bottomFade.addColorStop(0,project.options?.theme==='night'?'rgba(19,35,44,0)':'rgba(255,255,255,0)');bottomFade.addColorStop(1,p.bg);ctx.fillStyle=bottomFade;ctx.fillRect(0,bottomStart,W,H-bottomStart);

    const brandY=48*unit;
    heart(ctx,pad+12*unit,brandY,1.5*unit,p.accent);
    label(ctx,'BOL4',pad+38*unit,brandY,25*unit,p.ink,800);
    label(ctx,'MY YEAR IN MOTION',pad+132*unit,brandY+1*unit,12.5*unit,p.muted,700);
    const tag=project.demo?'DEMO':`${project.year||new Date().getFullYear()} RECAP`;
    const tagW=project.demo?87*unit:144*unit;rounded(ctx,W-pad-tagW,brandY-17*unit,tagW,34*unit,17*unit);ctx.fillStyle=p.faint;ctx.fill();label(ctx,tag,W-pad-tagW/2,brandY,13*unit,p.accentDark,800,'center');
    const title=String(project.title||'볼빨간 순간들을 따라');
    const titleX=pad, titleY=portrait?112*unit:103*unit;
    const titleWidth=landscape?W*.65-pad*2:W-pad*2;
    const titleSize=portrait?43*unit:35*unit;
    ctx.font=`800 ${titleSize}px ${FONT}`;
    const titleLines=lines(ctx,title,titleWidth,portrait?2:1);
    titleLines.forEach((str,i)=>label(ctx,str,titleX,titleY+i*(titleSize*1.24),titleSize,p.ink,800));
    if(portrait)label(ctx,`${project.year||new Date().getFullYear()} · ${events.length}개의 순간, 하나의 여행`,pad,titleY+(titleLines.length===2?93:58)*unit,18*unit,p.muted,500);

    const card=portrait?{x:pad,y:H-292*unit,w:W-pad*2,h:204*unit}:landscape?{x:W*.705,y:H*.34,w:W*.295-pad,h:325*unit}:{x:pad,y:H-228*unit,w:W-pad*2,h:155*unit};
    if(showCard)drawCard(card,leg,events,origin,p,unit,{intro,outro,progress,project,total,traveled,portrait,landscape,index,legs});

    const footerY=H-39*unit;
    label(ctx,'Natural Earth · 장소 © OpenStreetMap',pad,footerY,10.5*unit,p.muted,500);
    label(ctx,project.demo?'예시 일정 · 실제 참석 기록이 아닙니다':'소중한 순간까지, 함께 걸어온 길',W-pad,footerY,11.5*unit,p.muted,500,'right');
    const barY=H-12*unit;ctx.fillStyle=p.faint;ctx.fillRect(0,barY,W,3*unit);ctx.fillStyle=p.accent;ctx.fillRect(0,barY,W*progress,3*unit);
    ctx.restore();
    return {phase:intro?'intro':outro?'outro':'travel',eventIndex:leg?.eventIndex??-1,legIndex:index,distance:traveled,totalDistance:total};
  }

  function drawMap(camera,rect,p,u,legs,index,move,intro,outro,origin,progress,showCaptions) {
    ctx.save();ctx.beginPath();ctx.rect(rect.x,rect.y-65*u,rect.w,rect.h+130*u);ctx.clip();ctx.fillStyle=p.sea;ctx.fillRect(rect.x,rect.y-65*u,rect.w,rect.h+130*u);
    const cx=rect.x+rect.w/2,cy=rect.y+rect.h/2;
    const step=camera.scale>7000?1:camera.scale>1800?5:camera.scale>500?10:30;
    ctx.strokeStyle=p.grid;ctx.lineWidth=.7*u;ctx.setLineDash([3*u,7*u]);
    for(let lng=Math.floor((camera.x/RAD-180)/step)*step;lng<camera.x/RAD+180;lng+=step){const x=cx+(lng*RAD-camera.x)*camera.scale;if(x>=rect.x&&x<=rect.x+rect.w){ctx.beginPath();ctx.moveTo(x,rect.y-65*u);ctx.lineTo(x,rect.y+rect.h+65*u);ctx.stroke();}}
    for(let lat=-80;lat<=80;lat+=step){const y=cy-(merc(lat)-camera.y)*camera.scale;if(y>=rect.y-65*u&&y<=rect.y+rect.h+65*u){ctx.beginPath();ctx.moveTo(rect.x,y);ctx.lineTo(rect.x+rect.w,y);ctx.stroke();}}
    ctx.setLineDash([]);
    const landKey = `${camera.x}|${camera.y}|${camera.scale}|${rect.x}|${rect.y}|${rect.w}|${rect.h}|${u}`;
    if (landKey !== cachedLandKey) {
      cachedLandPath = visibleLandPath(landGeometry, camera, rect, u);
      cachedLandKey = landKey;
    }
    ctx.fillStyle = p.land; ctx.strokeStyle = p.coast; ctx.lineWidth = 1.3 * u;
    ctx.fill(cachedLandPath, 'evenodd'); ctx.stroke(cachedLandPath);
    const destinations = legs.map(leg => projectedPoint(leg.mapSamples[128], leg.mapSamples[129], camera, rect));
    const placed=[];
    for(const[name,lat,lng]of cities){const point=screenPoint({lat,lng},camera,rect);if(point.x<30*u||point.x>rect.w-65*u||point.y<rect.y+30*u||point.y>rect.y+rect.h-25*u)continue;if(placed.some(q=>Math.hypot(q.x-point.x,q.y-point.y)<85*u))continue;if(destinations.some(q=>Math.hypot(q.x-point.x,q.y-point.y)<45*u))continue;placed.push(point);dot(ctx,point.x,point.y,2*u,p.muted);label(ctx,name,point.x+8*u,point.y,12*u,p.muted,500);}
    // Completed routes and future routes form a light visual memory of the year.
    legs.forEach((leg,i)=>{const pts=routePoints(leg,camera,rect);traceRoute(ctx,pts);ctx.strokeStyle=(outro||i<index)&&!intro?p.accent:p.line;ctx.globalAlpha=(outro||i<index)&&!intro?.42:.5;ctx.lineWidth=2*u;ctx.setLineDash(i<index||outro?[]:[5*u,7*u]);ctx.stroke();});ctx.globalAlpha=1;ctx.setLineDash([]);
    if(legs.length&&!intro&&!outro){const leg=legs[index],pts=routePoints(leg,camera,rect,move);traceRoute(ctx,pts);ctx.strokeStyle=p.accent;ctx.lineWidth=4*u;ctx.lineCap='round';ctx.stroke();if(pts.length){const end=pts.at(-1),prev=pts.at(-2);const angle=Math.atan2(end.y-prev.y,end.x-prev.x);vehicle(ctx,end.x,end.y,Number.isFinite(angle)?angle:0,leg.transport,.9*u,p);}}
    const seen=new Set();
    legs.forEach((leg,i)=>{if(leg.returning||seen.has(leg.event.id||leg.eventIndex))return;seen.add(leg.event.id||leg.eventIndex);const point=destinations[i];if(point.x<-40*u||point.x>rect.w+40*u||point.y<rect.y-70*u||point.y>rect.y+rect.h+70*u)return;const active=i===index&&!intro&&!outro;const reached=(i<index||active&&move>.98||outro)&&!intro;if(active){dot(ctx,point.x,point.y,(27+Math.sin(progress*150)*3)*u,p.accent+'22');}dot(ctx,point.x,point.y,14*u,reached||active?p.accent:p.card);ctx.beginPath();ctx.arc(point.x,point.y,14*u,0,TAU);ctx.lineWidth=2*u;ctx.strokeStyle=p.accent;ctx.stroke();label(ctx,String(leg.eventIndex+1),point.x,point.y+.5*u,12*u,reached||active?'#fff':p.accent,800,'center');if(showCaptions&&leg.event.showCaption!==false&&(active||outro||intro)){const name=leg.event.hideVenueInVideo?videoLocation(leg.event):String(leg.event.city||leg.to.name||'');ctx.font=`600 ${14*u}px ${FONT}`;const text=truncate(ctx,name,170*u),tw=ctx.measureText(text).width;rounded(ctx,point.x-tw/2-10*u,point.y+23*u,tw+20*u,28*u,10*u);ctx.fillStyle=p.card;ctx.fill();label(ctx,text,point.x,point.y+37*u,14*u,p.ink,600,'center');}});
    const start=screenPoint(origin,camera,rect);if(start.x>-30*u&&start.x<rect.w+30*u&&start.y>rect.y-60*u&&start.y<rect.y+rect.h+60*u){dot(ctx,start.x,start.y,8*u,p.ink);dot(ctx,start.x,start.y,3*u,p.land);label(ctx,String(origin.name||'출발지'),start.x,start.y-23*u,13*u,p.ink,700,'center');}
    // Small compass is decorative navigation, never an interaction target.
    const compassX=rect.w-45*u,compassY=rect.y+55*u;label(ctx,'N',compassX,compassY-18*u,10*u,p.muted,700,'center');ctx.beginPath();ctx.moveTo(compassX,compassY-5*u);ctx.lineTo(compassX-5*u,compassY+10*u);ctx.lineTo(compassX,compassY+6*u);ctx.lineTo(compassX+5*u,compassY+10*u);ctx.closePath();ctx.fillStyle=p.muted;ctx.fill();
    ctx.restore();
  }

  function drawCard(card,leg,events,origin,p,u,state) {
    const {intro,outro,project,total,traveled,portrait,landscape,index,legs}=state;
    ctx.save();ctx.shadowColor=project.options?.theme==='night'?'rgba(0,0,0,.17)':'rgba(57,73,67,.08)';ctx.shadowBlur=34*u;ctx.shadowOffsetY=10*u;rounded(ctx,card.x,card.y,card.w,card.h,24*u);ctx.fillStyle=p.card;ctx.fill();ctx.shadowColor='transparent';
    const x=card.x+27*u,y=card.y+31*u,maxW=card.w-54*u;
    if(!events.length){label(ctx,'YOUR JOURNEY STARTS HERE',x,y,12*u,p.accent,800);label(ctx,'어떤 순간을 담을까요?',x,y+47*u,landscape?22*u:26*u,p.ink,800);ctx.font=`500 ${15*u}px ${FONT}`;lines(ctx,'다녀온 스케줄을 선택하면 지도가 움직여요.',maxW,2).forEach((line,i)=>label(ctx,line,x,y+85*u+i*24*u,15*u,p.muted,500));ctx.restore();return;}
    if(intro||outro){
      label(ctx,outro?'EVERY MOMENT, WITH BOL4':'READY TO RELIVE?',x,y,12*u,p.accent,800);
      const heading=outro?'올해도, 너를 보러 갔어.':'좋아하는 마음이 향한 곳';fitText(ctx,heading,maxW,(landscape?25:29)*u,800,18*u);ctx.fillStyle=p.ink;ctx.textBaseline='middle';ctx.fillText(heading,x,y+(landscape?47:41)*u);
      if(landscape){label(ctx,`${events.length}개의 순간`,x,y+104*u,28*u,p.ink,800);label(ctx,`${comma(total)} km`,x,y+153*u,36*u,p.accent,800);label(ctx,'구면 직선거리 기준 · 이동 경로는 연출',x,y+191*u,11*u,p.muted,500);label(ctx,String(origin.name||'출발지')+'에서 시작한 여행',x,y+239*u,14*u,p.muted,500);}
      else{const statY=y+(portrait?99:77)*u;label(ctx,`${events.length} EVENTS`,x,statY,19*u,p.ink,800);label(ctx,`${comma(total)} km`,card.x+card.w-27*u,statY,24*u,p.accent,800,'right');if(portrait)label(ctx,'구면 직선거리 기준 · 이동 경로는 연출',x,statY+34*u,11.5*u,p.muted,500);}
    }else if(leg){
      const event=leg.event,date=String(event.date||'').replaceAll('-','.');
      label(ctx,`${String(leg.eventIndex+1).padStart(2,'0')} / ${String(events.length).padStart(2,'0')}    ${date}`,x,y,12.5*u,p.accent,800);
      const thumb=event.photoImage;
      const hasPhoto=Boolean(thumb&&(thumb.naturalWidth||thumb.width));
      const photoSize=(landscape?72:portrait?110:76)*u;
      const photoX=card.x+card.w-27*u-photoSize,photoY=landscape?y+162*u:y+28*u;
      const titleW=hasPhoto&&!landscape?maxW-photoSize-18*u:maxW;
      const heading=leg.returning?'마음을 가득 안고, 집으로':String(event.caption||'').trim()||String(event.title||'나의 공연 기록');
      ctx.font=`800 ${(landscape?25:portrait?27:24)*u}px ${FONT}`;const titleLines=lines(ctx,heading,titleW,landscape||portrait?2:1);
      titleLines.forEach((line,i)=>label(ctx,line,x,y+40*u+i*(landscape?33:36)*u,(landscape?25:portrait?27:24)*u,p.ink,800));
      const eventNote=event.hideVenueInVideo?'':String(event.note||'').replaceAll('\n',' ').trim();
      if(eventNote)label(ctx,truncateWithSize(eventNote,titleW,11.5*u),x,y+(portrait?99:landscape?100:59)*u,11.5*u,p.accentDark,500);
      const placeY=y+(portrait?119:landscape?122:78)*u;
      label(ctx,truncateWithSize(leg.returning?String(origin.name||'출발지'):videoLocation(event),titleW,14*u),x,placeY,14*u,p.muted,500);
      if(portrait)label(ctx,`${comma(traveled)} / ${comma(total)} km · 구면 직선거리`,x,placeY+28*u,11.5*u,p.muted,500);
      if(landscape){label(ctx,`${comma(traveled)} km`,x,y+195*u,28*u,p.accent,800);label(ctx,'구면 직선거리 · 이동 경로는 연출',x,y+234*u,10.5*u,p.muted,500);}
      if(hasPhoto)coverImage(ctx,thumb,photoX,photoY,photoSize,photoSize,13*u);
    }
    ctx.restore();
    function truncateWithSize(text,width,size){ctx.font=`500 ${size}px ${FONT}`;return truncate(ctx,text,width);}
  }

  return {
    render,
    getDuration(project = {}) { const d=Number(project.options?.duration);return Number.isFinite(d)?clamp(d,5,180):30; }
  };
}
