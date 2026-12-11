/* LatinCy Learn — live-site client (inlined only when the site is built
 * with --api). The pre-baked banks stay the default; this adds:
 *   ↻ on each text page   — ask the API for a fresh bank of that text
 *   the "your text" page  — paste Latin, get drills
 * Both POST {text, types, count_per_type} to
 * {__API__.url}/api/v1/banks/generate (latincy-learn-site, routers/producer.py)
 * and mount the returned exercises. Errors show as data in the status line.
 */
(function () {
  "use strict";
  const API = window.__API__;
  if (!API || !API.url) return;

  async function generate(text) {
    const r = await fetch(API.url + "/api/v1/banks/generate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text: text, types: API.types, count_per_type: API.count }),
    });
    if (!r.ok) throw new Error(`${r.status} ${await r.text()}`);
    return (await r.json()).exercises || [];
  }

  function remount(id, bank, key) {
    // Generated cards are marked as such in the log and in reports; an id
    // (from the card's content) can match a baked card's when the card is the same.
    bank.forEach(e => { e.bank = "api:" + key; });
    window.__BANKS__[key] = bank;
    const sec = document.getElementById("page-" + id);
    const filter = sec && sec.querySelector(".filter");
    if (filter) filter.length = 1;              // drop the old bank's type options
    window.__remount(id);
    window.__showPage(id);
  }

  async function run(button, statusEl, id, key, text) {
    if (!text.trim()) return;
    button.disabled = true;
    if (statusEl) statusEl.textContent = "…";
    try {
      const bank = await generate(text);
      remount(id, bank, key);
      if (statusEl) statusEl.textContent = String(bank.length);
    } catch (err) {
      if (statusEl) statusEl.textContent = String(err.message || err);
    } finally {
      button.disabled = false;
    }
  }

  // ↻ on every text page: regenerate from the text the page was built from.
  document.querySelectorAll("section.page .regen").forEach(btn => {
    const sec = btn.closest("section.page");
    const id = sec.id.replace(/^page-/, "");
    const slug = id.replace(/^t-/, "");
    btn.onclick = () => run(btn, sec.querySelector(".progress"), id, slug, (API.texts || {})[slug] || "");
  });

  // The "your text" page.
  const mine = document.getElementById("page-mine");
  if (mine) {
    const btn = mine.querySelector(".gen");
    const box = mine.querySelector(".mine-text");
    btn.onclick = () => run(btn, mine.querySelector(".status"), "mine", "__mine", box.value);
  }
})();
