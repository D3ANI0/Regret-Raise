(() => {
  const intro = document.getElementById('cinema-intro');
  const video = document.getElementById('intro-video');
  const site = document.getElementById('site-content');
  const title = document.getElementById('table-title');
  const original = document.getElementById('intro-original');
  const soundHint = document.getElementById('intro-sound-hint');
  const replay = document.getElementById('intro-replay');
  const source = intro.dataset.localClip;
  const seenKey = 'bluffnet.intro.seenInTab';
  const fadeTime = 6.5;
  const endTime = 10;
  let clock;
  let loadDeadline;
  let attempt = 0;
  let clipUrl;
  let download;

  function shouldPlayIntro() {
    if (location.search === '?from=arena') return false;
    try {
      if (sessionStorage.getItem(seenKey) === '1') return false;
    } catch {
      // Same-site navigation still works when storage is blocked.
    }
    return !document.referrer || new URL(document.referrer).origin !== location.origin;
  }

  function rememberIntro() {
    try {
      sessionStorage.setItem(seenKey, '1');
    } catch {
      // Playback can continue when storage is blocked.
    }
  }

  function revealTable() {
    site.inert = false;
    document.body.classList.remove('cinema-active');
    if (intro.contains(document.activeElement)) title.focus({ preventScroll: true });
  }

  function finish(reason = 'complete') {
    if (intro.hidden) return;
    clearInterval(clock);
    clock = undefined;
    clearTimeout(loadDeadline);
    attempt++;
    download?.abort();
    download = undefined;
    video.pause();
    if (reason === 'complete' || reason === 'skipped') rememberIntro();
    revealTable();
    intro.hidden = true;
    intro.dataset.outcome = reason;
    replay.hidden = false;
    original.hidden = reason !== 'unavailable';
  }

  function update() {
    if (video.currentTime >= endTime) return finish();
    if (video.currentTime >= fadeTime && !intro.classList.contains('is-fading')) {
      rememberIntro();
      intro.classList.add('is-fading');
      soundHint.hidden = true;
      revealTable();
      intro.inert = true;
    }
  }

  async function start() {
    const playbackAttempt = ++attempt;
    try {
      await video.play();
    } catch (error) {
      if (intro.hidden || playbackAttempt !== attempt) return;
      if (error.name !== 'NotAllowedError') return recoverPlayback();
      video.muted = true;
      soundHint.hidden = false;
      intro.setAttribute('aria-describedby', soundHint.id);
      try {
        await video.play();
      } catch (mutedError) {
        if (intro.hidden || playbackAttempt !== attempt) return;
        if (mutedError.name === 'NotAllowedError') finish('unavailable');
        else recoverPlayback();
      }
    }
  }

  async function recoverPlayback() {
    if (intro.hidden || download) return;
    if (clipUrl || clock) return finish('unavailable');
    attempt++;
    clearTimeout(loadDeadline);
    const controller = new AbortController();
    download = controller;
    soundHint.hidden = true;
    intro.removeAttribute('aria-describedby');
    video.pause();
    loadDeadline = setTimeout(() => finish('unavailable'), 7000);
    try {
      const response = await fetch(source, { signal: controller.signal });
      if (!response.ok) throw new Error('Could not load intro');
      const clip = await response.blob();
      if (controller.signal.aborted) return;
      clipUrl = URL.createObjectURL(clip);
      download = undefined;
      video.muted = false;
      video.src = clipUrl;
      start();
    } catch {
      if (!controller.signal.aborted) finish('unavailable');
    }
  }

  function enableSound() {
    if (soundHint.hidden || intro.hidden) return;
    soundHint.hidden = true;
    intro.removeAttribute('aria-describedby');
    video.muted = false;
    video.currentTime = 0;
    start();
  }

  function showIntro() {
    soundHint.hidden = true;
    intro.removeAttribute('aria-describedby');
    intro.classList.remove('is-fading');
    intro.inert = false;
    intro.hidden = false;
    replay.hidden = true;
    original.hidden = true;
    site.inert = true;
    document.body.classList.add('cinema-active');
    intro.focus({ preventScroll: true });
    video.muted = false;
    if (!video.hasAttribute('src')) video.src = source;
    video.currentTime = 0;
    loadDeadline = setTimeout(recoverPlayback, 4500);
    start();
  }

  if (!source) return;
  intro.addEventListener('click', enableSound);
  replay.addEventListener('click', event => {
    event.preventDefault();
    showIntro();
  });
  intro.addEventListener('keydown', event => {
    if (event.key === 'Escape') finish('skipped');
    if (event.key === 'Enter' || event.key === ' ') {
      event.preventDefault();
      enableSound();
    }
  });
  video.addEventListener('playing', () => {
    if (intro.hidden || download) return;
    clearTimeout(loadDeadline);
    if (!clock) clock = setInterval(update, 80);
  });
  video.addEventListener('ended', () => finish());
  video.addEventListener('error', recoverPlayback);
  if (shouldPlayIntro()) showIntro();
  else replay.hidden = false;
})();
