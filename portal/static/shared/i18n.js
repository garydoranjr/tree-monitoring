/* Languages of the BCI crown portal: English and Spanish.
 *
 * The strings are in strings.en.js and strings.es.js, loaded right after
 * this file. Every page loads the three in <head>, before shell.js.
 *
 * The language is settled here, before anything is drawn:
 *   1. the choice made in this browser (localStorage 'portal.lang'), if any;
 *   2. otherwise the first of the browser's languages that the portal has;
 *   3. otherwise English.
 * Signed in, a choice saved on the account replaces the browser's
 * (Shell.init). The `portal_lang` cookie tells the server which language
 * its error messages should be in.
 *
 * In HTML, an element is translated by key:
 *   data-i18n="key"             its text
 *   data-i18n-html="key"        its markup (strings with tags)
 *   data-i18n-title, data-i18n-placeholder, data-i18n-aria-label
 * The English text stays in the HTML as well, so a missing key shows English.
 */
'use strict';

const I18n = (() => {
  const LANGS = ['en', 'es'];
  const NAMES = {en: 'English', es: 'Español'};      // always in their own language
  const LOCALES = {en: 'en-US', es: 'es-PA'};
  const STORE = 'portal.lang', COOKIE = 'portal_lang';
  const strings = {en: {}, es: {}};
  const ATTRS = ['title', 'placeholder', 'aria-label'];

  function saved() {
    try {
      const v = localStorage.getItem(STORE);
      return LANGS.includes(v) ? v : 'auto';
    } catch (e) { return 'auto'; }
  }
  function detect() {
    for (const tag of navigator.languages || [navigator.language || '']) {
      const base = String(tag).toLowerCase().split('-')[0];
      if (LANGS.includes(base)) return base;
    }
    return 'en';
  }

  const I = {
    LANGS, NAMES, strings,
    pref: 'auto',          // what was chosen: 'auto', 'en' or 'es'
    lang: 'en',            // what is shown
    locale: 'en-US',       // for numbers and dates

    /* Add strings for a language (the strings.<lang>.js files call this). */
    add(lang, table) { Object.assign(strings[lang], table); },

    /* Show `pref` ('auto', 'en', 'es') from now on and remember it in this
       browser. The page is not redrawn: call apply(), or reload. */
    use(pref) {
      I.pref = LANGS.includes(pref) ? pref : 'auto';
      I.lang = I.pref === 'auto' ? detect() : I.pref;
      I.locale = LOCALES[I.lang];
      document.documentElement.lang = I.lang;
      try {
        if (I.pref === 'auto') localStorage.removeItem(STORE);
        else localStorage.setItem(STORE, I.pref);
      } catch (e) { /* private browsing: this page still follows the choice */ }
      document.cookie = `${COOKIE}=${I.lang}; Path=/; Max-Age=31536000; SameSite=Lax`
        + (location.protocol === 'https:' ? '; Secure' : '');
    },

    /* The string for `key` in the current language (English if it has none;
       the key itself if English has none either). {name} is replaced by
       vars.name. A string given as {one, other} is chosen by vars.n. */
    t(key, vars) {
      let s = strings[I.lang][key];
      if (s == null) s = strings.en[key];
      if (s == null) return key;
      if (typeof s === 'object') {
        const n = vars && vars.n;
        s = s[new Intl.PluralRules(I.locale).select(n)] ?? s.other;
      }
      if (!vars) return s;
      return s.replace(/\{(\w+)\}/g, (m, k) => (k in vars ? String(vars[k]) : m));
    },

    /* A number written the local way (1,234 / 1.234). */
    num(n) { return Number(n).toLocaleString(I.locale); },

    /* Translate the data-i18n* attributes under `root`. */
    apply(root = document) {
      for (const el of root.querySelectorAll('[data-i18n]')) el.textContent = I.t(el.dataset.i18n);
      for (const el of root.querySelectorAll('[data-i18n-html]')) el.innerHTML = I.t(el.dataset.i18nHtml);
      for (const a of ATTRS) {
        for (const el of root.querySelectorAll(`[data-i18n-${a}]`)) {
          el.setAttribute(a, I.t(el.getAttribute(`data-i18n-${a}`)));
        }
      }
    },
  };
  I.use(saved());
  document.addEventListener('DOMContentLoaded', () => I.apply());
  return I;
})();

const t = I18n.t;
