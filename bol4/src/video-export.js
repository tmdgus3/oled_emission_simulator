/**
 * Browser-only, real-time video export. No uploads, remote encoder, or music library.
 * Call exportVideo() directly from a user gesture when audioFile is provided.
 * The caller owns the canvas size and renderer; this module owns all capture resources.
 */

const MP4_VIDEO = [
  'video/mp4;codecs=avc1.42E01F',
  'video/mp4;codecs=avc1.42001F',
  'video/mp4;codecs=avc1.424028',
  'video/mp4;codecs=avc1',
];
const MP4_AUDIO = MP4_VIDEO.map(type => `${type},mp4a.40.2`);
// A bare video/mp4 can select VP9, so it is deliberately not an MP4 fallback.
// Request AVC (and AAC when needed), then prefer the lighter VP8 WebM encoder.
const WEBM_VIDEO = ['video/webm;codecs=vp8', 'video/webm;codecs=vp9', 'video/webm'];
const WEBM_AUDIO = ['video/webm;codecs=vp8,opus', 'video/webm;codecs=vp9,opus', 'video/webm'];

function containerForMime(type) {
  const container = String(type || '').split(';', 1)[0].trim().toLowerCase();
  return container === 'video/mp4' ? 'mp4' : container === 'video/webm' ? 'webm' : null;
}

function videoCodecForMime(type) {
  const match = String(type || '').match(/(?:^|;)\s*codecs\s*=\s*(?:"([^"]+)"|([^;]+))/i);
  const codecs = (match?.[1] || match?.[2] || '').toLowerCase().split(',').map(codec => codec.trim());
  for (const codec of codecs) {
    if (/^(avc1|avc3|h264)(\.|$)/.test(codec)) return 'h264';
    if (/^(vp8|vp08)(\.|$)/.test(codec)) return 'vp8';
    if (/^(vp9|vp09)(\.|$)/.test(codec)) return 'vp9';
    if (/^av01(\.|$)/.test(codec)) return 'av1';
    if (/^(hvc1|hev1)(\.|$)/.test(codec)) return 'hevc';
  }
  return null;
}

function matchesRequestedMime(reported, requested) {
  if (!String(reported || '').trim()) return true;
  if (containerForMime(reported) !== containerForMime(requested)) return false;
  const actualCodec = videoCodecForMime(reported), requestedCodec = videoCodecForMime(requested);
  // Some engines omit codec parameters from their returned MIME type. Retain
  // their actual type, but reject a known codec substitution when one is reported.
  return !actualCodec || !requestedCodec || actualCodec === requestedCodec;
}

export class VideoExportError extends Error {
  constructor(message, code = 'export_failed') {
    super(message);
    this.name = 'VideoExportError';
    this.code = code;
  }
}

function supportedType(type) {
  try {
    return typeof MediaRecorder !== 'undefined' && MediaRecorder.isTypeSupported(type);
  } catch {
    return false;
  }
}

function mimeCandidates(withAudio = false) {
  return {
    mp4: (withAudio ? MP4_AUDIO : MP4_VIDEO).filter(supportedType),
    webm: (withAudio ? WEBM_AUDIO : WEBM_VIDEO).filter(supportedType),
  };
}

export function getExportSupport() {
  const recorderAvailable = typeof MediaRecorder !== 'undefined';
  const canvasAvailable = typeof HTMLCanvasElement !== 'undefined'
    && typeof HTMLCanvasElement.prototype.captureStream === 'function';
  const mimeTypes = mimeCandidates();
  const formats = ['mp4', 'webm'].filter((format) => mimeTypes[format].length > 0);
  const supported = recorderAvailable && canvasAvailable && formats.length > 0;
  return {
    supported,
    formats,
    preferred: formats[0] || null,
    mimeTypes,
    audioSupported: typeof globalThis.AudioContext === 'function'
      || typeof globalThis.webkitAudioContext === 'function',
    reason: supported ? '' : '이 브라우저에서는 영상 저장을 지원하지 않아요. 최신 Chrome 또는 Safari에서 다시 열어 주세요.',
  };
}

function abortError() {
  return new DOMException('영상 저장을 취소했어요.', 'AbortError');
}

function hiddenError() {
  return new VideoExportError(
    '다른 탭으로 이동하거나 화면을 잠가 녹화를 중단했어요. 이 탭을 켜 둔 상태에서 다시 저장해 주세요.',
    'page_hidden',
  );
}

function checkActive(signal) {
  if (signal?.aborted) throw abortError();
  if (typeof document !== 'undefined' && document.visibilityState === 'hidden') throw hiddenError();
}

function waitFor(promise, { signal, timeout = 15000, message }) {
  return new Promise((resolve, reject) => {
    let done = false;
    const complete = (fn, value) => {
      if (done) return;
      done = true;
      clearTimeout(timer);
      signal?.removeEventListener('abort', onAbort);
      fn(value);
    };
    const onAbort = () => complete(reject, abortError());
    const timer = setTimeout(() => complete(reject, new VideoExportError(message, 'timeout')), timeout);
    signal?.addEventListener('abort', onAbort, { once: true });
    if (signal?.aborted) onAbort();
    Promise.resolve(promise).then(
      (value) => complete(resolve, value),
      (error) => complete(reject, error),
    );
  });
}

function safeProgress(callback, value) {
  // A UI callback must not strand a running encoder.
  try { callback?.(value); } catch { /* The caller handles its own UI. */ }
}

/**
 * @param {object} options
 * @param {HTMLCanvasElement} options.canvas Dedicated canvas at the export resolution.
 * @param {(progress:number)=>void} options.render Synchronous renderer, from 0 through 1.
 * @param {number} [options.duration=30] Seconds, 2–180.
 * @param {'auto'|'mp4'|'webm'} [options.format='auto'] Explicit unsupported formats fail.
 * @param {number} [options.fps=30]
 * @param {number} [options.bitrate=6000000]
 * @param {AbortSignal} [options.signal]
 * @param {(progress:number)=>void} [options.onProgress]
 * @param {File|Blob} [options.audioFile] Only user-supplied audio; never looped or extended.
 * @returns {Promise<{blob:Blob,extension:string,mimeType:string,duration:number}>}
 */
export async function exportVideo({
  canvas,
  render,
  duration = 30,
  format = 'auto',
  fps = 30,
  bitrate = 6000000,
  signal,
  onProgress,
  audioFile,
} = {}) {
  checkActive(signal);
  if (!canvas || typeof canvas.captureStream !== 'function' || typeof render !== 'function') {
    throw new VideoExportError('영상 화면을 준비하지 못했어요. 페이지를 새로고침한 뒤 다시 시도해 주세요.', 'invalid_canvas');
  }
  if (!Number.isFinite(duration) || duration < 2 || duration > 180) {
    throw new VideoExportError('영상 길이는 2초부터 180초까지 설정할 수 있어요.', 'invalid_duration');
  }
  if (!['auto', 'mp4', 'webm'].includes(format)) {
    throw new VideoExportError('지원하지 않는 영상 형식이에요.', 'invalid_format');
  }
  if (!canvas.width || !canvas.height) {
    throw new VideoExportError('영상 화면 크기가 설정되지 않았어요.', 'invalid_canvas');
  }
  if (!getExportSupport().supported) {
    throw new VideoExportError(getExportSupport().reason, 'unsupported');
  }
  fps = Math.round(Math.min(60, Math.max(1, Number(fps) || 30)));
  bitrate = Math.round(Math.min(20000000, Math.max(1000000, Number(bitrate) || 6000000)));
  const useAudio = Boolean(audioFile);
  if (useAudio && (typeof audioFile.arrayBuffer !== 'function' || !audioFile.size)) {
    throw new VideoExportError('선택한 오디오 파일을 읽을 수 없어요. 파일을 다시 선택해 주세요.', 'invalid_audio');
  }
  if (useAudio && audioFile.size > 64 * 1024 * 1024) {
    throw new VideoExportError('오디오 파일은 64MB 이하로 선택해 주세요.', 'audio_too_large');
  }

  let audioContext;
  let audioSource;
  let audioGain;
  let audioDestination;
  let audioBuffer;
  let capture;
  let combined;
  let recorder;
  let wakeLock;
  const ownedTracks = new Set();

  const stopResources = () => {
    if (recorder) {
      recorder.onstart = null;
      recorder.ondataavailable = null;
      recorder.onstop = null;
      recorder.onerror = null;
      try { if (recorder.state !== 'inactive') recorder.stop(); } catch { /* Already stopped. */ }
    }
    for (const track of ownedTracks) {
      try { track.stop(); } catch { /* Already stopped. */ }
    }
    try { audioSource?.stop(); } catch { /* Not started, or already ended. */ }
    try { audioSource?.disconnect(); } catch { /* Already disconnected. */ }
    try { audioGain?.disconnect(); } catch { /* Already disconnected. */ }
    try { audioDestination?.disconnect(); } catch { /* Already disconnected. */ }
    if (audioContext && audioContext.state !== 'closed') void audioContext.close().catch(() => {});
    if (wakeLock) void wakeLock.release().catch(() => {});
  };

  try {
    // Resume is invoked synchronously, while the export button's user activation is live.
    // Nothing is fetched, synthesized, reconstructed, or sent to a server.
    if (useAudio) {
      const Context = globalThis.AudioContext || globalThis.webkitAudioContext;
      if (!Context) {
        throw new VideoExportError('이 브라우저에서는 오디오를 넣을 수 없어요. Chrome 또는 Safari에서 다시 시도해 주세요.', 'audio_unsupported');
      }
      audioContext = new Context();
      const resumePromise = audioContext.resume();
      await waitFor(resumePromise, {
        signal,
        timeout: 5000,
        message: '오디오를 시작하지 못했어요. 저장 버튼을 다시 눌러 주세요.',
      });
      checkActive(signal);
      if (audioContext.state !== 'running') {
        throw new VideoExportError('오디오를 시작하지 못했어요. 저장 버튼을 다시 눌러 주세요.', 'audio_blocked');
      }
      try {
        const data = await waitFor(audioFile.arrayBuffer(), {
          signal, message: '오디오 파일을 읽는 데 시간이 오래 걸려요. 작은 파일로 다시 시도해 주세요.',
        });
        checkActive(signal);
        audioBuffer = await waitFor(audioContext.decodeAudioData(data), {
          signal, timeout: 30000, message: '오디오를 변환하는 데 시간이 오래 걸려요. 짧은 MP3 또는 WAV 파일로 다시 시도해 주세요.',
        });
      } catch (error) {
        if (error.name === 'AbortError' || error instanceof VideoExportError) throw error;
        throw new VideoExportError('이 오디오 파일을 재생할 수 없어요. MP3, WAV 또는 AAC 파일을 다시 선택해 주세요.', 'audio_decode');
      }
      checkActive(signal);
      if (!audioBuffer?.length || !Number.isFinite(audioBuffer.duration) || audioBuffer.duration <= 0) {
        throw new VideoExportError('오디오 파일에 재생할 내용이 없어요.', 'audio_decode');
      }
      audioDestination = audioContext.createMediaStreamDestination();
      audioGain = audioContext.createGain();
      audioSource = audioContext.createBufferSource();
      audioSource.buffer = audioBuffer;
      audioSource.loop = false;
      audioSource.connect(audioGain);
      audioGain.connect(audioDestination);
      for (const track of audioDestination.stream.getTracks()) ownedTracks.add(track);
    }

    checkActive(signal);
    render(0);
    try {
      capture = canvas.captureStream(fps);
    } catch (error) {
      if (error.name === 'SecurityError') {
        throw new VideoExportError('외부 이미지 때문에 영상을 저장할 수 없어요. 사진을 기기에서 직접 업로드해 주세요.', 'canvas_tainted');
      }
      throw new VideoExportError('화면 녹화를 시작하지 못했어요. 다른 브라우저에서 다시 시도해 주세요.', 'capture_failed');
    }
    for (const track of capture.getTracks()) ownedTracks.add(track);
    const videoTrack = capture.getVideoTracks()[0];
    if (!videoTrack) throw new VideoExportError('영상 트랙을 만들지 못했어요.', 'capture_failed');
    const requestFrame = typeof videoTrack.requestFrame === 'function'
      ? () => videoTrack.requestFrame()
      : () => {};
    combined = new MediaStream([
      ...capture.getVideoTracks(),
      ...(audioDestination?.stream.getAudioTracks() || []),
    ]);

    const available = mimeCandidates(useAudio);
    const candidates = format === 'auto'
      ? [...available.mp4, ...available.webm]
      : available[format];
    if (!candidates.length) {
      throw new VideoExportError(
        format === 'auto'
          ? '현재 브라우저에서 이 영상을 저장할 수 없어요. 오디오 없이 저장하거나 다른 브라우저를 이용해 주세요.'
          : `현재 브라우저에서 ${format.toUpperCase()} 저장을 지원하지 않아요. 영상 형식을 자동으로 바꾸거나 다른 브라우저를 이용해 주세요.`,
        'format_unsupported',
      );
    }
    let selectedMimeType = '';
    for (const mimeType of candidates) {
      try {
        const candidate = new MediaRecorder(combined, {
          mimeType,
          videoBitsPerSecond: bitrate,
          ...(useAudio ? { audioBitsPerSecond: 192000 } : {}),
        });
        if (!matchesRequestedMime(candidate.mimeType, mimeType)) continue;
        recorder = candidate;
        selectedMimeType = mimeType;
        break;
      } catch { /* A codec may be advertised but unavailable at this resolution. */ }
    }
    if (!recorder) {
      throw new VideoExportError('영상 인코더를 시작할 수 없어요. 다른 앱을 닫거나 해상도를 낮춰 다시 시도해 주세요.', 'encoder_unavailable');
    }

    // Wake Lock is optional; denial must never block export.
    if (typeof navigator !== 'undefined' && navigator.wakeLock?.request) {
      void navigator.wakeLock.request('screen').then((lock) => {
        // The request can resolve after a quick cancellation.
        if (recorder?.state === 'inactive') void lock.release().catch(() => {});
        else wakeLock = lock;
      }).catch(() => {});
    }
    const result = await new Promise((resolve, reject) => {
      const chunks = [];
      let done = false;
      let stopping = false;
      let frameTimer = 0;
      let startTimer = 0;
      let endTimer = 0;
      let stopTimer = 0;
      let watchdog = 0;
      let startedAt = 0;
      let stoppedAt = 0;
      let nextFrameAt = 0;
      const frameMs = 1000 / fps;
      const durationMs = duration * 1000;

      const removeListeners = () => {
        clearTimeout(frameTimer);
        clearTimeout(startTimer);
        clearTimeout(endTimer);
        clearTimeout(stopTimer);
        clearTimeout(watchdog);
        signal?.removeEventListener('abort', onAbort);
        if (typeof document !== 'undefined') document.removeEventListener('visibilitychange', onVisibility);
        globalThis.removeEventListener?.('pagehide', onPageHide);
        videoTrack.removeEventListener('ended', onTrackEnd);
        audioContext?.removeEventListener('statechange', onAudioState);
      };
      const fail = (error) => {
        if (done) return;
        done = true;
        removeListeners();
        reject(error);
      };
      const onAbort = () => fail(abortError());
      const onVisibility = () => {
        if (document.visibilityState === 'hidden') fail(hiddenError());
      };
      const onPageHide = () => fail(hiddenError());
      const onTrackEnd = () => {
        if (!stopping) fail(new VideoExportError('화면 녹화가 중단됐어요. 탭을 켜 둔 상태에서 다시 저장해 주세요.', 'capture_ended'));
      };
      const onAudioState = () => {
        if (!stopping && audioContext.state !== 'running') {
          fail(new VideoExportError('오디오 재생이 중단됐어요. 이 탭을 켜 둔 상태에서 다시 저장해 주세요.', 'audio_interrupted'));
        }
      };
      const stop = () => {
        if (done || stopping) return;
        stopping = true;
        stoppedAt = performance.now();
        clearTimeout(frameTimer);
        clearTimeout(startTimer);
        clearTimeout(endTimer);
        clearTimeout(watchdog);
        try { audioSource?.stop(); } catch { /* Already ended. */ }
        stopTimer = setTimeout(() => fail(new VideoExportError(
          '영상 파일을 마무리하지 못했어요. 해상도나 영상 길이를 줄여 다시 시도해 주세요.', 'finalize_timeout',
        )), 20000);
        try { recorder.stop(); }
        catch { fail(new VideoExportError('영상 파일을 마무리하지 못했어요. 다시 시도해 주세요.', 'record_failed')); }
      };
      const scheduleFrame = () => {
        if (done || stopping) return;
        const now = performance.now();
        // Keep the original frame grid instead of adding each draw's cost to it.
        // Skip missed slots so a stalled encoder cannot trigger a catch-up burst.
        if (nextFrameAt <= now) {
          nextFrameAt = startedAt + (Math.floor((now - startedAt) / frameMs) + 1) * frameMs;
        }
        frameTimer = setTimeout(tick, Math.max(1, Math.ceil(nextFrameAt - now)));
      };
      const tick = () => {
        frameTimer = 0;
        if (done || stopping) return;
        if (signal?.aborted) return onAbort();
        const now = performance.now();
        const elapsed = Math.max(0, now - startedAt);
        if (elapsed >= durationMs) return stop();
        try {
          // Hold the final frame during the last frame interval instead of adding time.
          render(Math.min(1, elapsed / Math.max(frameMs, durationMs - frameMs)));
          requestFrame();
        } catch (error) {
          return fail(new VideoExportError(
            error?.name === 'SecurityError'
              ? '외부 이미지 때문에 녹화를 계속할 수 없어요. 사진을 기기에서 직접 업로드해 주세요.'
              : '영상 화면을 그리다가 문제가 생겼어요. 사진이나 일정을 확인하고 다시 시도해 주세요.',
            'render_failed',
          ));
        }
        safeProgress(onProgress, Math.min(0.995, elapsed / durationMs));
        // A slow draw/capture must not add another delayed callback to the tail.
        if (performance.now() - startedAt >= durationMs) return stop();
        nextFrameAt += frameMs;
        scheduleFrame();
      };

      signal?.addEventListener('abort', onAbort, { once: true });
      if (typeof document !== 'undefined') document.addEventListener('visibilitychange', onVisibility);
      globalThis.addEventListener?.('pagehide', onPageHide);
      videoTrack.addEventListener('ended', onTrackEnd);
      audioContext?.addEventListener('statechange', onAudioState);
      recorder.ondataavailable = (event) => {
        if (!done && event.data?.size > 0) chunks.push(event.data);
      };
      recorder.onerror = () => fail(new VideoExportError(
        '영상 저장 중 오류가 발생했어요. 해상도를 낮추거나 다른 브라우저에서 다시 시도해 주세요.', 'record_failed',
      ));
      recorder.onstop = () => {
        if (done) return;
        if (!stopping) return fail(new VideoExportError('녹화가 예상보다 일찍 중단됐어요. 다시 시도해 주세요.', 'record_interrupted'));
        const chunkTypes = chunks.map(chunk => chunk.type).filter(Boolean);
        const mimeType = recorder.mimeType || chunkTypes[0] || selectedMimeType;
        const extension = containerForMime(mimeType);
        if (!extension || !chunks.length) {
          return fail(new VideoExportError('저장된 영상이 비어 있어요. 최신 Chrome 또는 Safari에서 다시 시도해 주세요.', 'empty_video'));
        }
        if (![mimeType, ...chunkTypes].every(type => matchesRequestedMime(type, selectedMimeType))) {
          return fail(new VideoExportError(
            '브라우저가 요청한 영상 코덱과 다른 형식으로 저장했어요. WebM 형식이나 다른 브라우저로 다시 시도해 주세요.',
            'record_format_mismatch',
          ));
        }
        const blob = new Blob(chunks, { type: mimeType });
        if (!blob.size) return fail(new VideoExportError('저장된 영상이 비어 있어요.', 'empty_video'));
        done = true;
        removeListeners();
        safeProgress(onProgress, 1);
        resolve({ blob, extension, mimeType, duration: (stoppedAt - startedAt) / 1000 });
      };
      recorder.onstart = () => {
        if (done || stopping) return;
        clearTimeout(startTimer);
      };
      startTimer = setTimeout(() => fail(new VideoExportError(
        '녹화를 시작하지 못했어요. 최신 브라우저에서 다시 시도해 주세요.', 'start_timeout',
      )), 8000);
      if (signal?.aborted) return onAbort();
      try {
        // Start events and chunk delivery can be delayed by encoder initialization.
        // Use the start() call as the clock origin and an independent end deadline.
        startedAt = performance.now();
        nextFrameAt = startedAt + frameMs;
        endTimer = setTimeout(stop, durationMs);
        watchdog = setTimeout(() => fail(new VideoExportError(
          '녹화가 지연되어 중단했어요. 이 탭을 켜 둔 상태에서 다시 시도해 주세요.', 'record_timeout',
        )), durationMs + 10000);
        // Chunks bound native buffering. Only the final assembled Blob is offered to the user.
        recorder.start(1000);
        if (audioSource) {
          const audioStart = audioContext.currentTime;
          const remaining = duration - (performance.now() - startedAt) / 1000;
          if (remaining <= 0) throw new Error('Encoder start took too long.');
          const audioLength = Math.min(remaining, audioBuffer.duration);
          const fade = Math.min(1, audioLength / 3);
          audioGain.gain.setValueAtTime(1, audioStart);
          audioGain.gain.setValueAtTime(1, audioStart + audioLength - fade);
          audioGain.gain.linearRampToValueAtTime(0, audioStart + audioLength);
          audioSource.start(audioStart, 0, audioLength);
        }
        // Some engines wait for the first captured frame before dispatching `start`.
        render(0);
        requestFrame();
        safeProgress(onProgress, 0);
        // Recording can throttle RAF even in a visible tab. Drive export draws
        // with a drift-corrected foreground timer; preview RAF stays with the caller.
        scheduleFrame();
      } catch {
        fail(new VideoExportError('녹화를 시작하지 못했어요. 영상 형식을 자동으로 바꾸거나 다시 시도해 주세요.', 'start_failed'));
      }
    });
    return result;
  } finally {
    stopResources();
  }
}
