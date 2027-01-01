'use strict';
// The language is independent of the game save. Links from each guide can
// select it even when storage is disabled or the browser uses another locale.
const language = (() => {
  const key = 'lazanboard.language';
  const requested = new URLSearchParams(location.search).get('lang');
  let selected = requested;
  try {
    if (requested === 'en' || requested === 'th') localStorage.setItem(key, requested);
    else selected = localStorage.getItem(key);
  } catch { /* Per-page language selection still works. */ }
  return selected === 'en' ? 'en' : 'th';
})();
const EN = language === 'en';
const tr = (thai, english) => EN ? english : thai;
document.documentElement.lang = language;

function bindLanguageSwitch(button) {
  const target = EN ? 'th' : 'en';
  button.lang = target;
  button.textContent = EN ? 'ไทย' : 'English';
  button.title = EN ? 'เปลี่ยนเป็นภาษาไทย' : 'Switch to English';
  button.onclick = () => {
    const url = new URL(location.href);
    url.searchParams.set('lang', target);
    location.replace(url);
  };
}
