const RAD = Math.PI / 180;
const EARTH_KM = 6371.0088;

export function isCoordinate(point) {
  return Number.isFinite(Number(point?.lat)) && Number.isFinite(Number(point?.lng))
    && Math.abs(Number(point.lat)) <= 90 && Math.abs(Number(point.lng)) <= 180;
}

export function haversine(a, b) {
  if (!isCoordinate(a) || !isCoordinate(b)) return 0;
  const lat1 = Number(a.lat) * RAD, lat2 = Number(b.lat) * RAD;
  const dLat = lat2 - lat1, dLng = (Number(b.lng) - Number(a.lng)) * RAD;
  const h = Math.sin(dLat / 2) ** 2 + Math.cos(lat1) * Math.cos(lat2) * Math.sin(dLng / 2) ** 2;
  return 2 * EARTH_KM * Math.asin(Math.sqrt(Math.max(0, Math.min(1, h))));
}

function pointOf(value, fallbackName = '') {
  return { ...value, lat: Number(value.lat), lng: Number(value.lng), name: value.name || value.place || value.city || fallbackName };
}

/** Events are already selected and ordered by the calling application. */
export function makeLegs(project = {}) {
  if (!isCoordinate(project.origin)) return [];
  const origin = pointOf(project.origin, '출발지');
  const events = (project.events || []).filter(isCoordinate);
  const legs = [];
  let previous = origin;
  events.forEach((event, eventIndex) => {
    const destination = pointOf(event, event.title || '공연장');
    legs.push({ from: previous, to: destination, event, eventIndex, returning: false,
      distance: haversine(previous, destination), transport: event.transport || 'plane', index: legs.length });
    if (project.options?.tripMode === 'roundtrip') {
      legs.push({ from: destination, to: origin, event, eventIndex, returning: true,
        distance: haversine(destination, origin), transport: event.transport || 'plane', index: legs.length });
      previous = origin;
    } else previous = destination;
  });
  return legs;
}

export function totalDistance(project) {
  return makeLegs(project).reduce((sum, leg) => sum + leg.distance, 0);
}

export function unwrapLongitude(lng, reference) {
  return reference + ((((Number(lng) - reference) + 180) % 360 + 360) % 360 - 180);
}

/** Spherical shortest-path interpolation, with a continuous longitude. */
export function interpolateRoute(a, b, t) {
  t = Math.max(0, Math.min(1, t));
  const latA = a.lat * RAD, latB = b.lat * RAD;
  const lngA = a.lng * RAD, lngB = b.lng * RAD;
  const va = [Math.cos(latA) * Math.cos(lngA), Math.cos(latA) * Math.sin(lngA), Math.sin(latA)];
  const vb = [Math.cos(latB) * Math.cos(lngB), Math.cos(latB) * Math.sin(lngB), Math.sin(latB)];
  const dot = Math.max(-1, Math.min(1, va.reduce((s, v, i) => s + v * vb[i], 0)));
  const angle = Math.acos(dot), sin = Math.sin(angle);
  const reference = a.lng + (unwrapLongitude(b.lng, a.lng) - a.lng) * t;
  if (Math.abs(sin) < 1e-6) return {lat: a.lat + (b.lat - a.lat) * t, lng: reference};
  const wa = Math.sin((1 - t) * angle) / sin, wb = Math.sin(t * angle) / sin;
  const v = va.map((n, i) => n * wa + vb[i] * wb);
  return {lat: Math.atan2(v[2], Math.hypot(v[0], v[1])) / RAD,
    lng: unwrapLongitude(Math.atan2(v[1], v[0]) / RAD, reference)};
}
