(() => {
  const key = 'bluffnet.intro.seen';
  let firstVisit;
  for (const name of ['localStorage', 'sessionStorage']) {
    try {
      const storage = window[name];
      firstVisit = storage.getItem(key) !== '1';
      storage.setItem(key, '1');
      break;
    } catch {
      // Some browsers disable persistent storage for local files or private contexts.
    }
  }
  if (firstVisit === undefined) {
    firstVisit = !document.referrer || new URL(document.referrer).origin !== location.origin;
  }
  globalThis.BluffVisit = { firstVisit };
})();
