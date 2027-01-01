/** Public schedule metadata and personal recap choices have separate owners. */
export const DEFAULT_TRANSPORT = 'car';
export const TRANSPORTS = Object.freeze(['car', 'train', 'plane', 'walk']);

function eventsOf(value, label) {
  if (value === undefined || value === null) return [];
  const events = Array.isArray(value) ? value : value.events;
  if (!Array.isArray(events)) throw new Error(`${label}의 일정 목록을 확인해 주세요.`);
  const ids = new Set();
  for (const event of events) {
    if (!event || typeof event !== 'object' || typeof event.id !== 'string' || !event.id.trim()) {
      throw new Error(`${label}의 일정 ID를 확인해 주세요.`);
    }
    if (ids.has(event.id)) throw new Error(`${label}에 중복된 일정 ID가 있어요.`);
    ids.add(event.id);
  }
  return events;
}

function isLocated(event) {
  return event.locationPending !== true
    && Number.isFinite(event.lat) && event.lat >= -90 && event.lat <= 90
    && Number.isFinite(event.lng) && event.lng >= -180 && event.lng <= 180;
}

/**
 * Combine a validated admin catalog with validated, locally saved choices.
 * Either argument may be an event array or an object with an `events` array.
 * Call validateBackup before using untrusted files; this is not its replacement.
 *
 * Only selection, transport, photo and caption settings come from the person.
 * Metadata and factual notices come from the catalog. A personal privacy flag
 * may hide another venue, but cannot reveal a venue hidden by the catalog.
 * New entries start unselected, with a car and no personal media or text.
 * Missing coordinates make an entry unavailable for selection.
 *
 * No input is mutated and no storage is written. Only `events` belongs in the
 * shared schedule list. `unmatchedEvents` preserves older personal entries for
 * a private backup; callers may save them alongside events while filtering the
 * visible list by catalog IDs. `requiresMigration` signals their presence, not
 * permission to discard them. Keep the original state until it is preserved.
 */
export function reconcileCatalog(catalog, saved = []) {
  const entries = eventsOf(catalog, '공개 일정');
  const personalEvents = eventsOf(saved, '개인 기록');
  const personalById = new Map(personalEvents.map(event => [event.id, event]));
  const catalogIds = new Set(entries.map(event => event.id));

  const events = entries.map(entry => {
    const personal = personalById.get(entry.id);
    const result = {
      id: entry.id,
      title: entry.title,
      date: entry.date,
      place: entry.place || '',
      city: entry.city || '',
      country: entry.country || '',
      lat: entry.lat,
      lng: entry.lng,
      locationPending: entry.locationPending === true,
      hideVenueInVideo: entry.hideVenueInVideo === true || personal?.hideVenueInVideo === true,
      sourceUrl: entry.sourceUrl || '',
      verification: entry.verification || 'draft',
      note: entry.note || '',
      type: entry.type || 'concert',
      createdAt: entry.createdAt || 0,
      selected: isLocated(entry) && personal?.selected === true,
      transport: TRANSPORTS.includes(personal?.transport) ? personal.transport : DEFAULT_TRANSPORT,
      caption: typeof personal?.caption === 'string' ? personal.caption : '',
      personalNote: typeof personal?.personalNote === 'string' ? personal.personalNote : (typeof personal?.note === 'string' && personal.note !== (entry.note || '') ? personal.note : ''),
      showCaption: personal?.showCaption !== false,
    };
    if (typeof personal?.photo === 'string' && personal.photo) result.photo = personal.photo;
    return result;
  });

  const unmatchedEvents = personalEvents
    .filter(event => !catalogIds.has(event.id))
    .map(event => ({ ...event }));

  return { events, unmatchedEvents, requiresMigration: unmatchedEvents.length > 0 };
}
