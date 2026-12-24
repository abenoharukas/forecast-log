// Shared path-based bilingual helper (/zh/... and /en/...).
// Loaded synchronously in <head> so page scripts can read window.fcI18n immediately.
(function () {
  const SUPPORTED = ["zh", "en"];
  const COOKIE_NAME = "fc_lang";
  const DEFAULT_LANG = "zh";

  function readCookie(name) {
    try {
      const m = document.cookie.match(new RegExp("(?:^|;\\s*)" + name + "=([^;]+)"));
      return m ? decodeURIComponent(m[1]) : "";
    } catch {
      return "";
    }
  }

  function setCookie(lang) {
    if (!SUPPORTED.includes(lang)) return;
    try {
      document.cookie = `${COOKIE_NAME}=${lang}; path=/; max-age=31536000; SameSite=Lax`;
      localStorage.setItem(COOKIE_NAME, lang);
    } catch {
      // ignore storage errors in restricted contexts
    }
  }

  function detectLang() {
    const seg = (window.location.pathname.split("/")[1] || "").toLowerCase();
    if (SUPPORTED.includes(seg)) return seg;
    const saved = readCookie(COOKIE_NAME).toLowerCase();
    if (SUPPORTED.includes(saved)) return saved;
    try {
      const ls = (localStorage.getItem(COOKIE_NAME) || "").toLowerCase();
      if (SUPPORTED.includes(ls)) return ls;
    } catch {
      // ignore
    }
    const nav = (navigator.language || "").toLowerCase();
    if (nav.startsWith("zh")) return "zh";
    if (nav.startsWith("en")) return "en";
    return DEFAULT_LANG;
  }

  const lang = detectLang();
  const isZh = lang === "zh";
  const prefix = "/" + lang;

  try {
    document.documentElement.lang = isZh ? "zh-CN" : "en";
    document.documentElement.dataset.lang = lang;
    const seg = (window.location.pathname.split("/")[1] || "").toLowerCase();
    if (SUPPORTED.includes(seg)) setCookie(seg);
  } catch {
    // ignore
  }

  function stripPrefix(pathname) {
    const p = String(pathname || "/");
    const m = p.match(/^\/(zh|en)(\/.*)?$/i);
    if (m) return m[2] || "/";
    return p || "/";
  }

  function href(targetPath, targetLang) {
    const code = SUPPORTED.includes(targetLang) ? targetLang : lang;
    const raw = String(targetPath || "/");
    if (/^(?:[a-z]+:|\/\/|#)/i.test(raw)) return raw;
    const match = raw.match(/^([^?#]*)(.*)$/);
    const pathPart = match ? match[1] : raw;
    const rest = match ? match[2] : "";
    if (
      pathPart.startsWith("/api/") ||
      pathPart.startsWith("/fonts/") ||
      pathPart.startsWith("/vendor/") ||
      /\.(css|js|woff2|png|svg|ico|json)$/i.test(pathPart)
    ) {
      return raw;
    }
    const stripped = stripPrefix(pathPart || "/");
    const normalized = stripped === "/" ? "/" : stripped.replace(/\/+$/, "");
    return normalized === "/" ? `/${code}/` + rest : `/${code}${normalized}${rest}`;
  }

  function switchUrl(targetLang) {
    const code = SUPPORTED.includes(targetLang) ? targetLang : lang;
    return href(window.location.pathname + window.location.search + window.location.hash, code);
  }

  function t(zh, en) {
    return isZh ? zh : en;
  }

  function applyLinks(root) {
    const scope = root || document;
    scope.querySelectorAll("a[href^='/']").forEach((a) => {
      if (a.closest(".lang-switch") || a.dataset.noI18n === "1") return;
      const raw = a.getAttribute("href");
      if (!raw || raw.startsWith("//")) return;
      const next = href(raw);
      if (next !== raw) a.setAttribute("href", next);
    });
  }

  function mountSwitcher(target, opts) {
    const el = typeof target === "string" ? document.querySelector(target) : target;
    if (!el || el.querySelector(".lang-switch")) return null;
    const nav = document.createElement("nav");
    nav.className = "lang-switch" + (opts && opts.compact ? " compact" : "");
    nav.setAttribute("aria-label", t("语言切换", "Language switcher"));

    const items = [
      { code: "zh", label: "中文" },
      { code: "en", label: "EN" },
    ];
    items.forEach((item) => {
      const a = document.createElement("a");
      a.className = "lang-opt" + (lang === item.code ? " active" : "");
      a.href = switchUrl(item.code);
      a.hreflang = item.code === "zh" ? "zh-CN" : "en";
      a.dataset.lang = item.code;
      a.textContent = item.label;
      if (lang === item.code) a.setAttribute("aria-current", "true");
      a.addEventListener("click", () => {
        setCookie(item.code);
        a.href = switchUrl(item.code);
      });
      nav.appendChild(a);
    });

    if (opts && opts.prepend) el.prepend(nav);
    else el.appendChild(nav);
    return nav;
  }

  function refreshSwitcherLinks() {
    document.querySelectorAll(".lang-switch a[data-lang]").forEach((a) => {
      a.href = switchUrl(a.dataset.lang);
    });
  }

  window.fcI18n = {
    lang,
    isZh,
    prefix,
    supported: SUPPORTED,
    t,
    href,
    stripPrefix,
    switchUrl,
    setCookie,
    applyLinks,
    mountSwitcher,
    refreshSwitcherLinks,
  };
})();
