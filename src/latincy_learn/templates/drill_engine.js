/* LatinCy Learn — drill engine.
 *
 * Self-contained, dependency-free exercise runner over a pre-baked bank
 * (the JSON list produced by latincy_learn.bank.serialize_exercises).
 * One namespaced global:
 *
 *   window.LatincyDrills.mount(slotEl, bank, {progressEl, filterEl, skipEl, reportEl, source, logKey, memory, schedule})
 *
 * slotEl     — container the current drill card renders into (required)
 * bank       — array of exercise dicts (required)
 * progressEl — element for "drill N of M" text (optional)
 * filterEl   — <select> to populate with type filters (optional)
 * skipEl     — button wired to skip to the next drill (optional)
 * reportEl   — button that opens a report on the card shown: question,
 *              answer or both. Logged with the card's bank, id, stem and
 *              Latin; the card's attempt leaves the score and the schedule,
 *              and every card of its stem leaves later rounds in this
 *              browser (optional)
 * source     — label stored with each logged result, e.g. a text slug (optional)
 * logKey     — localStorage key for the result log (optional)
 * memory     — memory mode: wh_question / dep_click show the sentence for a
 *              study time, then answer from a shuffled word bank (optional)
 *
 * schedule   — true, or {stateKey, maxPerType}: pick each round by what the
 *              learner has due and has not met, not at random, and keep a
 *              memory state per component in localStorage (optional; see
 *              "Scheduling" at the bottom of this file)
 *
 * Results: LatincyDrills.log() / summary() / exportCSV() / clearLog() read
 * the per-browser log of finished cards (see the bottom of this file).
 *
 * Hooks, for a host page that keeps history elsewhere:
 *   LatincyDrills.useStore(s)  — s has localStorage's getItem / setItem /
 *                                removeItem (synchronous); the log and the
 *                                schedule state are read and written through
 *                                it. useStore(null) goes back to localStorage.
 *   LatincyDrills.onRecord(fn) — fn(row) after each log row is kept: every
 *                                finished card and every report. Returns a
 *                                function that removes fn.
 * Log rows carry `v` and the state `version` (both 1) for later migrations.
 *
 * Styling comes from drill.css; every color reads a --ld-* custom property,
 * so a host page can retheme by overriding those on the container.
 */
(function () {
  "use strict";

  const el = (t, c, h) => { const e = document.createElement(t); if (c) e.className = c; if (h != null) e.innerHTML = h; return e; };
  const textEl = (t, c, s) => { const e = el(t, c); e.textContent = s; return e; };
  const norm = s => String(s || "").trim().toLowerCase();
  const esc = s => String(s).replace(/[&<>]/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;" }[c]));
  const shuffle = a => { a = a.slice(); for (let i = a.length - 1; i > 0; i--) { const j = Math.random() * (i + 1) | 0; [a[i], a[j]] = [a[j], a[i]]; } return a; };
  const uniq = a => [...new Set(a)];

  // Friendly labels — the internal type names aren't learner-facing.
  const TAG = {
    mc_cloze: "fill in the blank", cloze_mc: "fill in the blank",
    // Match drills may be Latin→English (glosses) or form→lemma (fallback) —
    // the per-card instruction states the direction, so keep labels neutral.
    column_match: "vocabulary · match", match_madness: "vocabulary · timed",
    morph_parse: "parse the form",
    double_cloze: "fill in two blanks",
    dep_click: "find the word",
    who_is_who: "who is who",
    odd_one_out: "odd one out",
    wh_question: "answer the question",
    case_function: "name the use",
    word_order: "word order",
    form_production: "supply the form",
    transform: "change the form",
    ending_cloze: "choose the ending",
    principal_parts: "principal parts",
    paradigm_sort: "paradigm · sort",
    free_response_cloze: "fill in the blank · typed",
    recall: "write from memory",
    free_translation: "vocabulary · type the Latin",
    relative_pronoun: "relative pronoun",
    decline_typed: "paradigm · decline",
    synopsis: "paradigm · synopsis",
    relative_rewrite: "rewrite · relative clause",
    participle_rewrite: "rewrite · participle",
    sentence_tiles: "rebuild the sentence",
    collocation_pair: "collocation",
    semantic_pair_cloze: "paired words",
  };

  // Tenses by their traditional names (the ones LatinCy's remorpher uses),
  // whatever abbreviation the data carries. Display only: keys stay as they are.
  const TENSE = { Pres: "present", Imp: "imperfect", Fut: "future", Past: "perfect", Pqp: "pluperfect", FutPerf: "future perfect" };
  const shown = (feature, value) => feature === "Tense"
    ? String(value).split(" → ").map(v => TENSE[v] || v).join(" → ") : value;
  // Tense=Fut + Aspect=Perf is one tense to a learner; Aspect is never shown on its own.
  const foldTense = feats => {
    const f = Object.assign({}, feats);
    if (f.Tense === "Fut" && f.Aspect === "Perf") f.Tense = "FutPerf";
    delete f.Aspect;
    return f;
  };

  const ROUND_SIZE = 10;            // cap each round at 10 items
  // Grid cards: they carry their own "show answer key" (renderParadigm).
  const PARADIGM_TYPES = new Set(["paradigm_sort", "decline_typed", "synopsis"]);

  function mount(slot, bank, opts) {
    opts = opts || {};
    // Accept either the raw exercise list or a full bank dict ({exercises: [...]}).
    const ALL = Array.isArray(bank) ? bank : (bank && bank.exercises) || [];
    const progressEl = opts.progressEl || null;
    const filterEl = opts.filterEl || null;
    const skipEl = opts.skipEl || null;
    const reportEl = opts.reportEl || null;

    slot.classList.add("latincy-drills");

    let round = [], idx = 0, filterType = "", clean = 0, reported = 0;
    let current = null;               // the card on screen: {ex, answered, perfect, before, reported}
    const sched = opts.schedule ? Object.assign({ maxPerType: 3 }, opts.schedule === true ? {} : opts.schedule) : null;

    const setProgress = t => { if (progressEl) progressEl.textContent = t; };
    // Cards reported in this browser stay out of later rounds.
    const pool = () => {
      const gone = reportedKeys(opts.logKey);
      return (filterType ? ALL.filter(e => e.type === filterType) : ALL).filter(e => !gone.has(itemKey(e)));
    };

    function startRound() {
      const p = pool();
      round = sched && p.length ? scheduledRound(p) : shuffle(p).slice(0, ROUND_SIZE); idx = 0; clean = 0; reported = 0;
      if (!round.length) { slot.innerHTML = "<div class='card'>No exercises of this type.</div>"; setProgress(""); return; }
      nextDrill();
    }

    // Due and unmet components first; one type takes at most maxPerType cards
    // unless the pool is one type (a filter, a type page) or too small for that.
    function scheduledRound(p) {
      const model = loadState(sched.stateKey), now = Date.now() / 1000, n = Math.min(ROUND_SIZE, p.length);
      const picked = select(p, model, n, now, filterType ? null : sched.maxPerType);
      return picked.length < n ? select(p, model, n, now, null) : picked;
    }

    function nextDrill() {
      if (idx >= round.length) { showComplete(); return; }
      const ex = round[idx]; idx++;
      setProgress(`drill ${idx} of ${round.length}`);
      const started = Date.now();
      const cur = current = { ex: ex, answered: false, perfect: false, before: null, reported: false };
      const card = renderExercise(ex, (perfect, mistakes) => {
        if (cur.reported) return;
        cur.answered = true; cur.perfect = perfect;
        if (perfect) clean++;
        record(opts.logKey, { t: new Date().toISOString(), source: opts.source || "", bank: ex.bank || "",
                              id: ex.id || "", stem: ex.stem || "", type: ex.type, clean: perfect, mistakes: mistakes, ms: Date.now() - started });
        if (sched) {
          const model = loadState(sched.stateKey);
          cur.before = JSON.stringify(plainState(model));
          saveState(sched.stateKey, recordAttempt(model, ex.components, perfect, mistakes, Date.now() / 1000));
        }
      });
      slot.innerHTML = ""; slot.appendChild(card);
      window.scrollTo({ top: 0, behavior: "smooth" });
    }

    // Report: the learner says the question, the answer, or both are wrong.
    // The report goes in the log (and the CSV); an attempt already made on the
    // card is taken back out of the score and the schedule.
    function openReport() {
      const cur = current, card = slot.children[0];
      if (!cur || cur.reported || !card) return;
      const open = card.querySelector(".report-panel");
      if (open) { open.remove(); return; }
      const panel = el("div", "report-panel");
      panel.appendChild(textEl("span", "report-prompt", REPORT_PROMPT));
      REPORT_CHOICES.forEach(([what, label]) => {
        const b = textEl("button", "ghost", label);
        b.dataset.report = what;
        b.onclick = () => fileReport(cur, what);
        panel.appendChild(b);
      });
      card.appendChild(panel);
    }

    function fileReport(cur, what) {
      cur.reported = true; current = null; reported++;
      record(opts.logKey, { t: new Date().toISOString(), source: opts.source || "", bank: cur.ex.bank || "",
                            id: cur.ex.id || "", stem: cur.ex.stem || "", type: cur.ex.type, report: what, text: itemText(cur.ex) });
      if (cur.answered && cur.perfect) clean--;
      if (sched && cur.before) saveState(sched.stateKey, fromPlain(JSON.parse(cur.before)));
      const card = el("div", "card active");
      card.appendChild(textEl("div", "prompt", REPORT_THANKS));
      card.appendChild(nextButton());
      slot.innerHTML = ""; slot.appendChild(card);
    }

    function showComplete() {
      current = null;
      setProgress("set complete");
      const n = round.length - reported;
      const card = el("div", "card active");
      card.appendChild(el("div", "tag", "set complete"));
      card.appendChild(el("div", "done-score", `${clean} / ${n}`));
      card.appendChild(el("div", "prompt", `clean answers (first try, no mistakes) across this set of ${n} drills.`));
      const b = el("button", "act", "Start over →"); b.onclick = startRound;
      card.appendChild(b);
      slot.innerHTML = ""; slot.appendChild(card);
    }

    function nextButton() { const b = el("button", "act", "Next →"); b.style.marginTop = "1rem"; b.onclick = nextDrill; return b; }

    function highlightTarget(sentence, form) {
      const s = esc(sentence || ""), f = esc(form || "");
      if (!f) return s;
      return s.replace(f, `<span class="target">${f}</span>`);  // first occurrence
    }

    function renderExercise(ex, onComplete) {
      const card = el("div", "card active");
      card.appendChild(el("div", "tag", esc(TAG[ex.type] || ex.type.replace(/_/g, " "))));
      const fb = el("div", "feedback");
      let mistakes = 0, over = false, giveUp = null;
      // The feedback line joins the card at the first miss (it used to be
      // attached only on completion, so "try again" was set but never seen).
      const miss = () => { if (over) return; mistakes++; card.appendChild(fb); };
      // Once only: after "Show answer" a late click in the card cannot finish it again.
      const finish = () => {
        if (over) return;
        over = true; if (giveUp) giveUp.remove();
        card.appendChild(fb); card.appendChild(nextButton()); card.appendChild(keyDetails(ex)); onComplete(mistakes === 0, mistakes);
      };

      if (ex.type === "cloze_mc" || ex.type === "mc_cloze" || ex.type === "who_is_who" || ex.type === "odd_one_out") renderCloze(ex, card, fb, finish, miss);
      else if (ex.type === "column_match" || ex.type === "match_madness") renderMatch(ex, card, fb, finish, miss);
      else if (ex.type === "morph_parse") renderMorph(ex, card, fb, finish, miss);
      else if (ex.type === "double_cloze" || ex.type === "collocation_pair" || ex.type === "semantic_pair_cloze") renderDoubleCloze(ex, card, fb, finish, miss);
      else if (ex.type === "dep_click" || ex.type === "wh_question" || ex.type === "word_order") renderDepClick(ex, card, fb, finish, miss);
      else if (ex.type === "case_function" || ex.type === "transform" || ex.type === "ending_cloze" || (/^principal_parts/.test(ex.type) && (ex.display || {}).options) || ex.type === "relative_pronoun" || ex.type === "participle_rewrite") renderPick(ex, card, fb, finish, miss);
      else if (ex.type === "form_production" || /^principal_parts/.test(ex.type) || ex.type === "free_response" || ex.type === "free_response_cloze" || ex.type === "free_translation" || ex.type === "relative_rewrite") renderType(ex, card, fb, finish, miss);
      else if (ex.type === "paradigm_sort" || ex.type === "decline_typed" || ex.type === "synopsis") renderParadigm(ex, card, fb, finish, miss);
      else if (ex.type === "recall") renderRecall(ex, card, fb, finish, miss);
      else if (ex.type === "sentence_tiles") renderTiles(ex, card, fb, finish, miss);
      else { card.appendChild(el("div", "prompt", (ex.display || {}).instruction || "")); finish(); }
      // A way out of a card the learner cannot answer (a typo in a typed
      // answer otherwise loops on "try again"). Paradigm grids have their own
      // "show answer key". Showing the answer counts as a mistake, like a miss.
      if (!over && !PARADIGM_TYPES.has(ex.type)) {
        giveUp = el("button", "give-up", "Show answer");
        giveUp.type = "button";
        giveUp.onclick = () => {
          (card.studyEnds || []).forEach(end => end());        // a study phase stops: no controls are built after
          card.querySelectorAll("button, input, textarea, select").forEach(x => { if (x !== giveUp) x.disabled = true; });
          miss();
          fb.className = "feedback shown";
          fb.innerHTML = `Answer: <span class="key">${esc(answerText(ex))}</span>`;
          finish();
        };
        card.appendChild(giveUp);
      }
      return card;
    }

    // The answer as the learner reads it, for "Show answer".
    function answerText(ex) {
      if (Array.isArray(ex.pairs) && ex.pairs.length) return ex.pairs.map(p => `${p.form} = ${p.lemma}`).join(" · ");
      if (ex.expected_morph && typeof ex.expected_morph === "object")
        return Object.entries(foldTense(ex.expected_morph)).map(([k, v]) => `${k}: ${shown(k, v)}`).join(", ");
      if (ex.correct_answer == null && (ex.correct_answer_a != null || ex.correct_answer_b != null))   // semantic_pair_cloze
        return [ex.correct_answer_a, ex.correct_answer_b].filter(x => x != null).join(" · ");
      return String(ex.correct_answer == null ? "" : ex.correct_answer).split("|").join(" · ");
    }

    // --- cloze: wide blank in the sentence, click the right Latin word --------
    // (also who_is_who — the name is the blank — and odd_one_out, which has
    // no sentence at all: just the options)
    function renderCloze(ex, card, fb, finish, miss) {
      const d = ex.display || {};
      const sent = esc(d.sentence || "").replace(/_{3,}/, '<span class="blank"></span>');
      if (sent) card.appendChild(el("div", "sentence", sent));
      card.appendChild(el("div", "prompt", esc(d.instruction || "Choose the word that completes the sentence.")));
      if (d.hint) card.appendChild(el("div", "hint", esc(d.hint)));   // who-is-who: optional KB description
      const opts = el("div", "opts");
      let done = false;
      shuffle(uniq(d.options || [ex.correct_answer])).forEach(o => {
        const b = el("button", "opt", esc(o));
        b.onclick = () => {
          if (done) return;
          const ok = norm(o) === norm(ex.correct_answer);
          b.classList.add(ok ? "ok" : "bad");
          if (ok) {
            done = true; [...opts.children].forEach(c => c.disabled = true);
            fb.className = "feedback ok"; fb.textContent = "Correct!"; finish();
          }
          else { miss(); fb.className = "feedback bad"; fb.textContent = "Not quite — try again."; }
        };
        opts.appendChild(b);
      });
      card.appendChild(opts);
    }

    // --- vocab: real two-column matching — tap a Latin word, tap its meaning --
    function renderMatch(ex, card, fb, finish, miss) {
      const d = ex.display || {};
      const pairs = ex.pairs || [];
      const answer = {}; pairs.forEach(p => answer[p.form] = p.lemma);
      card.appendChild(el("div", "prompt", esc(d.instruction || "Match each Latin word to its meaning.")));

      const grid = el("div", "match-grid");
      const left = el("div", "match-col");   // Latin forms
      const right = el("div", "match-col");  // English meanings (shuffled)
      shuffle(pairs.map(p => p.form)).forEach(f => { const b = el("button", "opt match", esc(f)); b.dataset.form = f; b.onclick = () => pick("form", f, b); left.appendChild(b); });
      shuffle(pairs.map(p => p.lemma)).forEach(g => { const b = el("button", "opt match", esc(g)); b.dataset.gloss = g; b.onclick = () => pick("gloss", g, b); right.appendChild(b); });
      grid.append(left, right);
      card.appendChild(grid);

      let sel = null, matched = 0;   // sel = {type, val, btn}
      function pick(type, val, btn) {
        if (btn.disabled) return;
        if (sel && sel.type === type) {            // re-pick within the same column
          sel.btn.classList.remove("sel");
          if (sel.btn === btn) { sel = null; return; }
          sel = { type, val, btn }; btn.classList.add("sel"); return;
        }
        if (!sel) { sel = { type, val, btn }; btn.classList.add("sel"); return; }
        // one of each column chosen -> evaluate
        const form = type === "form" ? val : sel.val;
        const gloss = type === "gloss" ? val : sel.val;
        const a = sel.btn, b2 = btn;
        sel.btn.classList.remove("sel"); sel = null;
        if (norm(answer[form]) === norm(gloss)) {
          [a, b2].forEach(x => { x.classList.add("ok"); x.disabled = true; });
          if (++matched === pairs.length) { fb.className = "feedback ok"; fb.textContent = "All matched!"; finish(); }
        } else {
          miss();
          [a, b2].forEach(x => x.classList.add("bad"));
          setTimeout(() => [a, b2].forEach(x => x.classList.remove("bad")), 550);
        }
      }
    }

    // --- morph: highlight the target word, click value chips per feature ------
    function renderMorph(ex, card, fb, finish, miss) {
      const d = ex.display || {};
      card.appendChild(el("div", "sentence", highlightTarget(d.sentence || d.form || "", d.form)));
      card.appendChild(el("div", "prompt", esc(d.instruction || `Parse ${d.form}.`)));
      const key = ex.expected_morph || {};
      const feats = d.features || Object.keys(key);
      let remaining = feats.length;
      feats.forEach(f => {
        const row = el("div", "feat");
        row.appendChild(el("span", "label", f));
        const opts = el("div", "opts");
        let solved = false;
        ((d.options || {})[f] || []).forEach(v => {
          const b = el("button", "opt", esc(v));
          b.onclick = () => {
            if (solved) return;
            const ok = norm(v) === norm(key[f]);
            if (ok) {
              solved = true; b.classList.add("ok"); [...opts.children].forEach(c => c.disabled = true);
              if (--remaining === 0) { fb.className = "feedback ok"; fb.textContent = "Correct parse!"; finish(); }
            }
            else { miss(); b.classList.add("bad"); b.disabled = true; }
          };
          opts.appendChild(b);
        });
        row.appendChild(opts);
        card.appendChild(row);
      });
    }

    // --- double cloze: two blanks in contrast (e.g. two cases); solve each ---
    function renderDoubleCloze(ex, card, fb, finish, miss) {
      const d = ex.display || {};
      const sent = esc(d.sentence || "")
        .replace(/___A___/, '<span class="blank" data-blank="A">A</span>')
        .replace(/___B___/, '<span class="blank" data-blank="B">B</span>');
      card.appendChild(el("div", "sentence", sent));
      card.appendChild(el("div", "prompt", esc(d.instruction || "Choose the correct word for each blank.")));
      const key = { A: ex.correct_answer_a, B: ex.correct_answer_b };
      const options = { A: d.options_a || [], B: d.options_b || [] };
      let remaining = 2;
      ["A", "B"].forEach(k => {
        const row = el("div", "feat");
        row.appendChild(el("span", "label", k));
        const opts = el("div", "opts");
        let solved = false;
        shuffle(uniq(options[k])).forEach(v => {
          const b = el("button", "opt", esc(v));
          b.onclick = () => {
            if (solved) return;
            if (norm(v) === norm(key[k])) {
              solved = true; b.classList.add("ok"); [...opts.children].forEach(c => c.disabled = true);
              const gap = card.querySelector(`.blank[data-blank="${k}"]`);
              if (gap) { gap.textContent = v; gap.classList.add("filled"); }
              if (--remaining === 0) { fb.className = "feedback ok"; fb.textContent = "Correct!"; finish(); }
            }
            else { miss(); b.classList.add("bad"); b.disabled = true; fb.className = "feedback bad"; fb.textContent = "Not quite — try again."; }
          };
          opts.appendChild(b);
        });
        row.appendChild(opts);
        card.appendChild(row);
      });
    }

    // --- click a word in the sentence (dep_click, wh_question, word_order) ------
    // dep_click highlights a prompt word; wh_question adds a Latin question and
    // accepts any word of the answer phrase (correct_indices).
    function renderDepClick(ex, card, fb, finish, miss) {
      const d = ex.display || {};
      if (d.question) card.appendChild(el("div", "question", esc(d.question)));
      card.appendChild(el("div", "prompt", esc(d.instruction || "")));
      const row = el("div", "words");
      const right = new Set(ex.correct_indices || [ex.correct_index]);
      const near = new Set(ex.near_indices || []);            // right referent, wrong role: no mistake, not done
      const glue = new Set(d.glue || []);                     // enclitics written onto the word before
      let done = false;
      let endStudy = () => {};                                // memory mode: retire the replay button
      let last = null;                                        // the word button an enclitic joins
      (d.tokens || []).forEach((w, i) => {
        // An enclitic is part of its word's button unless it is itself an answer.
        if (glue.has(i) && last && !right.has(i) && !near.has(i) && i !== d.prompt_index) { last.innerHTML += esc(w); return; }
        if (!/[\p{L}\p{N}]/u.test(w)) { last = null; row.appendChild(el("span", "punct", esc(w))); return; }   // punctuation: not clickable
        const b = el("button", "opt word" + (i === d.prompt_index ? " target" : ""), esc(w));
        last = b;
        b.dataset.i = i;
        if (i === d.prompt_index) b.disabled = true;
        b.onclick = () => {
          if (done) return;
          if (right.has(i)) {
            done = true;
            [...row.querySelectorAll("button")].forEach((c, k) => { c.disabled = true; });
            row.querySelectorAll("button").forEach(c => { if (right.has(+c.dataset.i)) c.classList.add("ok"); });
            b.classList.add("ok");
            endStudy();
            fb.className = "feedback ok"; fb.textContent = "Correct!"; finish();
          }
          else if (near.has(i)) { b.classList.add("near"); b.disabled = true; card.appendChild(fb); fb.className = "feedback near"; fb.textContent = d.near_feedback || ""; }
          else { miss(); b.classList.add("bad"); b.disabled = true; fb.className = "feedback bad"; fb.textContent = "Not quite — try again."; }
        };
        row.appendChild(b);
      });
      // Memory mode (opts.memory; Initium §II "sine libris respondete"): study
      // the sentence, then answer from a shuffled word bank — no position cue.
      // Not for word_order, where position is the point.
      if (opts.memory && ex.type !== "word_order") {
        const words = (d.tokens || []).filter(w => /[\p{L}\p{N}]/u.test(w)).length;
        const secs = Math.round(3 + 0.6 * words);
        endStudy = studyThenHide(card, markSentence(d.tokens || [], d.prompt_index, -1, null, d.glue), secs, replay => {
          shuffle([...row.children].filter(c => c.tagName === "BUTTON")).forEach(c => row.appendChild(c));
          [...row.children].filter(c => c.tagName !== "BUTTON").forEach(c => c.remove());   // punctuation adds nothing to a word bank
          card.append(row, replay);
          return [row, replay];
        }, miss);
        return;
      }
      card.appendChild(row);
    }

    // --- pick one option about a highlighted word in the sentence -----------
    // (case_function; also reused by the morphology types that highlight a
    // target and offer choices)
    function renderPick(ex, card, fb, finish, miss) {
      const d = ex.display || {};
      const toks = d.tokens || [];
      // participle_rewrite: the passage's sentence first, its clause underlined
      if (d.source) card.appendChild(el("div", "sentence source", markSentence(d.source, -1, -1, d.source_span, d.source_glue)));
      if (toks.length) card.appendChild(el("div", "sentence", markSentence(toks, d.target_index, d.head_index, null, d.glue)));
      if (d.entry) card.appendChild(el("div", "entry", esc(d.entry).replace(/_{3,}/, '<span class="blank"></span>')));   // principal parts: the dictionary line, its gap one rule
      if (d.features) card.appendChild(featureChips(d.features));
      card.appendChild(el("div", "prompt", esc(d.instruction || "")));
      const opts = el("div", "opts");
      let done = false;
      shuffle(uniq(d.options || [])).forEach(o => {
        const b = el("button", "opt", esc(o));
        b.onclick = () => {
          if (done) return;
          if (norm(o) === norm(ex.correct_answer)) {
            done = true; b.classList.add("ok"); [...opts.children].forEach(c => c.disabled = true);
            fb.className = "feedback ok"; fb.textContent = "Correct!"; finish();
          } else { miss(); b.classList.add("bad"); b.disabled = true; fb.className = "feedback bad"; fb.textContent = "Not quite — try again."; }
        };
        opts.appendChild(b);
      });
      card.appendChild(opts);
    }

    // A sentence from tokens: the target highlighted, an agreement head
    // underlined, punctuation and the `glue` indices (enclitics: d.glue)
    // attached to the word before them.
    function markSentence(toks, target, head, span, glue) {
      const attached = new Set(glue || []);
      let out = "";
      toks.forEach((w, i) => {
        let h = esc(w);
        if (i === target) h = `<span class="target">${h}</span>`;
        else if (i === head) h = `<span class="head">${h}</span>`;
        else if (span && i >= span[0] && i <= span[1]) h = `<span class="head">${h}</span>`;
        out += (i === 0 || /^[.,;:?!]$/.test(w) || attached.has(i) ? "" : " ") + h;
      });
      return out;
    }

    // Folded comparison key: macrons, case, i/j, u/v ignored (mirrors text.fold).
    const fold = s => String(s || "").normalize("NFD").replace(/[̀-ͯ]/g, "")
      .toLowerCase().replace(/j/g, "i").replace(/v/g, "u").trim().replace(/\s+/g, " ");

    // --- type the answer (form_production, free_response) -------------------
    // A wrong answer that is a real form of the lemma (ex.analyses) is shown
    // as a feature diff: "Case: Nom ≠ Acc" — data, not prose.
    function renderType(ex, card, fb, finish, miss) {
      const d = ex.display || {};
      const toks = d.tokens;
      if (toks && toks.length) card.appendChild(el("div", "sentence", markSentence(toks, d.target_index, d.head_index, null, d.glue)));
      // free_response: the cue (lemma or gloss) beside the blank, as form_production shows its lemma
      else if (d.sentence) card.appendChild(el("div", "sentence", esc(d.sentence).replace(/_{3,}/,
        '<span class="blank"></span>' + (d.cue && d.cue.text ? ` (${esc(d.cue.text)})` : ""))));
      if (d.entry) card.appendChild(el("div", "entry", esc(d.entry).replace(/_{3,}/, '<span class="blank"></span>')));   // principal parts, typed
      if (d.features) card.appendChild(featureChips(d.features));
      card.appendChild(el("div", "prompt", esc(d.instruction || "")));
      const row = el("div", "type-row");
      const input = el("input", "answer");
      input.type = "text"; input.autocomplete = "off"; input.spellcheck = false;
      input.setAttribute("autocapitalize", "off"); input.setAttribute("aria-label", "answer");
      const go = el("button", "act", "✓");
      row.append(input, go);
      card.appendChild(row);
      const diag = el("div", "chips diag");
      card.appendChild(diag);
      // ex.loose (whole-sentence answers): graded on the words, punctuation ignored
      const key_ = s => ex.loose ? fold(String(s).replace(/[^\p{L}\p{N}\s]/gu, " ")) : fold(s);
      const accepted = (ex.accepted || [ex.correct_answer]).map(key_);
      let done = false;
      const check = () => {
        if (done || !input.value.trim()) return;
        const key = key_(input.value);
        diag.innerHTML = "";
        if (accepted.includes(key)) {
          done = true; input.disabled = true; go.disabled = true; input.classList.add("ok");
          fb.className = "feedback ok"; fb.textContent = "Correct!"; finish();
          return;
        }
        miss(); input.classList.add("bad"); setTimeout(() => input.classList.remove("bad"), 550);
        fb.className = "feedback bad"; fb.textContent = "Not quite — try again.";
        // a whole-sentence answer: diagnose the first word that has readings
        const an = ex.analyses || {};
        const readings = an[key] || (ex.loose ? an[key.split(" ").find(w => an[w]) || ""] : null);
        const target = foldTense(d.features || ex.target_features || {});
        if (readings && readings.length) {
          // the reading closest to the target, then show what differs
          const parse = r => foldTense(Object.fromEntries(r.split("|").filter(Boolean).map(kv => kv.split("="))));
          const best = readings.map(parse).sort((a, b) => diffCount(a, target) - diffCount(b, target))[0];
          Object.entries(target).forEach(([k, v]) => {
            if (best[k] && best[k] !== v) diag.appendChild(el("span", "chip bad", `${esc(k)}: ${esc(shown(k, best[k]))} ≠ ${esc(shown(k, v))}`));
          });
        }
      };
      const diffCount = (a, t) => Object.entries(t).filter(([k, v]) => a[k] && a[k] !== v).length;
      go.onclick = check;
      input.onkeydown = e => { if (e.key === "Enter") check(); };
      setTimeout(() => input.focus(), 0);
    }

    // --- paradigm board: tap a form chip, then its cell ----------------------
    // Graded by spelling, so syncretic forms are right in every cell they fill.
    function renderParadigm(ex, card, fb, finish, miss) {
      const d = ex.display || {};
      const answer = ex.answer_cells || {};
      // The grid only finishes when every cell is right, so a stuck learner
      // needs the key now, not after. Opening it early counts as a mistake
      // (same as any wrong answer: the card is no longer "clean"); once the
      // card finishes it is replaced by the usual keyDetails.
      const rowLabel = r => shown(d.row_feature, r);          // a synopsis's rows are tenses
      // A cell's form, or another spelling of it the card accepts (ex.accepted_cells: consili / consilii)
      const cellRight = (key, form) => [answer[key], ...((ex.accepted_cells || {})[key] || [])].some(f => fold(f) === fold(form));
      const keyEl = el("details", "reveal");
      keyEl.appendChild(el("summary", null, "show answer key"));
      let peeked = false;
      keyEl.ontoggle = () => { if (keyEl.open && !peeked) { peeked = true; miss(); } };
      (d.rows || []).forEach(r => {
        const parts = (d.cols || []).filter(c => answer[`${r}|${c}`]).map(c => `${esc(c)} ${esc(answer[`${r}|${c}`])}`);
        if (parts.length) keyEl.appendChild(el("div", null, "")).appendChild(el("span", "key", `${esc(rowLabel(r))}: ${parts.join(" · ")}`));
      });
      const done0 = finish;
      finish = () => { keyEl.remove(); done0(); };
      card.appendChild(el("div", "entry", esc(d.lemma || "")));
      if (d.fixed && Object.keys(d.fixed).length) card.appendChild(featureChips(d.fixed));
      card.appendChild(el("div", "prompt", esc(d.instruction || "")));
      const table = el("table", "paradigm");
      const head = el("tr");
      head.appendChild(el("th", null, ""));
      (d.cols || []).forEach(c => head.appendChild(el("th", null, esc(c))));
      table.appendChild(head);
      const cellEls = {};
      (d.rows || []).forEach(r => {
        const tr = el("tr");
        tr.appendChild(el("th", null, esc(rowLabel(r))));
        (d.cols || []).forEach(c => {
          const key = `${r}|${c}`;
          const td = el("td", answer[key] ? "cell" : "cell none");
          if ((d.attested || []).includes(key)) td.classList.add("attested");
          if (answer[key]) { td.onclick = () => place(key, td); cellEls[key] = td; }
          tr.appendChild(td);
        });
        table.appendChild(tr);
      });
      card.appendChild(table);
      card.appendChild(keyEl);
      if (d.mode === "type") { typeCells(cellEls); return; }
      const tray = el("div", "opts chips-tray");
      let sel = null;
      (d.chips || Object.values(answer)).forEach(form => {
        const b = el("button", "opt", esc(form));
        b.dataset.form = form;
        b.onclick = () => {
          if (b.disabled) return;
          if (sel) sel.classList.remove("sel");
          sel = sel === b ? null : b;
          if (sel) sel.classList.add("sel");
        };
        tray.appendChild(b);
      });
      card.appendChild(tray);
      // Typed mode (decline_typed, synopsis): write every cell; attested
      // cells come pre-filled as anchors; one check grades the whole chart.
      function typeCells(cells) {
        const inputs = {};
        Object.entries(cells).forEach(([key, td]) => {
          td.onclick = null;
          if ((d.attested || []).includes(key)) { td.textContent = answer[key]; td.classList.add("ok", "given"); return; }
          const inp = el("input", "answer cell-input");
          inp.type = "text"; inp.autocomplete = "off"; inp.spellcheck = false;
          inp.setAttribute("autocapitalize", "off"); inp.setAttribute("aria-label", key);
          td.appendChild(inp); inputs[key] = inp;
        });
        const go = el("button", "act", "✓");
        card.appendChild(go);
        let done = false;
        go.onclick = () => {
          if (done) return;
          let wrong = 0;
          Object.entries(inputs).forEach(([key, inp]) => {
            const ok = cellRight(key, inp.value);
            inp.classList.toggle("ok", ok); inp.classList.toggle("bad", !ok);
            if (ok) inp.disabled = true; else wrong++;
          });
          if (!wrong) { done = true; go.disabled = true; fb.className = "feedback ok"; fb.textContent = "Correct!"; finish(); }
          else { miss(); fb.className = "feedback bad"; fb.textContent = "Not quite — try again."; }
        };
        const first = Object.values(inputs)[0];
        if (first) setTimeout(() => first.focus(), 0);
      }

      let filled = 0;
      const total = Object.keys(cellEls).length;
      function place(key, td) {
        if (!sel || td.classList.contains("ok")) return;
        if (cellRight(key, sel.dataset.form)) {
          td.textContent = sel.dataset.form; td.classList.add("ok");
          sel.disabled = true; sel.classList.remove("sel"); sel.classList.add("ok"); sel = null;
          if (++filled === total) { fb.className = "feedback ok"; fb.textContent = "Correct!"; finish(); }
        } else {
          miss(); td.classList.add("bad"); setTimeout(() => td.classList.remove("bad"), 550);
        }
      }
    }

    // --- recall: study the sentence, it hides, write it back ----------------
    // Word-by-word marking (LCS on folded words): kept / missing / extra.
    function renderRecall(ex, card, fb, finish, miss) {
      const d = ex.display || {};
      const words = ex.words || (d.tokens || []).filter(w => /[\p{L}\p{N}]/u.test(w));
      card.appendChild(el("div", "prompt", esc(d.instruction || "")));
      const area = el("textarea", "answer recall-input");
      area.rows = 2; area.spellcheck = false; area.setAttribute("aria-label", "answer");
      const go = el("button", "act", "✓");
      const marks = el("div", "sentence recall-marks");
      const secs = Number(d.study_seconds) || 6;
      let done = false;
      const endStudy = studyThenHide(card, markSentence(d.tokens || []), secs, replay => {
        card.append(area, go, replay, marks); area.focus();
        return [area, go, replay, marks];
      }, miss);
      const lcs = (a, b) => {
        const m = a.map(() => Array(b.length + 1).fill(0)); m.push(Array(b.length + 1).fill(0));
        for (let i = a.length - 1; i >= 0; i--) for (let j = b.length - 1; j >= 0; j--)
          m[i][j] = a[i] === b[j] ? m[i + 1][j + 1] + 1 : Math.max(m[i + 1][j], m[i][j + 1]);
        const out = []; let i = 0, j = 0;
        while (i < a.length || j < b.length) {
          if (i < a.length && j < b.length && a[i] === b[j]) { out.push(["ok", i]); i++; j++; }
          else if (j < b.length && (i === a.length || m[i][j + 1] >= m[i + 1][j])) { out.push(["extra", j]); j++; }
          else { out.push(["missing", i]); i++; }
        }
        return out;
      };
      go.onclick = () => {
        if (done || !area.value.trim()) return;
        const given = area.value.split(/\s+/).map(w => w.replace(/[^\p{L}\p{N}]/gu, "")).filter(Boolean);
        const steps = lcs(words.map(fold), given.map(fold));
        marks.innerHTML = steps.map(([k, i]) =>
          k === "ok" ? `<span class="w-ok">${esc(words[i])}</span>` :
          k === "missing" ? `<span class="w-missing">${esc(words[i])}</span>` :
          `<span class="w-extra">${esc(given[i])}</span>`).join(" ");
        if (steps.every(([k]) => k === "ok")) {
          done = true; area.disabled = true; go.disabled = true; endStudy();
          fb.className = "feedback ok"; fb.textContent = "Correct!"; finish();
        } else { miss(); fb.className = "feedback bad"; fb.textContent = "Not quite — try again."; }
      };
    }

    // --- sentence tiles: study the sentence, then tap its words back in order --
    // Latin order is free, so the answer is the author's order, from memory:
    // each tap is checked against the next word (repeated words are fine).
    function renderTiles(ex, card, fb, finish, miss) {
      const d = ex.display || {};
      const words = ex.words || [];
      card.appendChild(el("div", "prompt", esc(d.instruction || "")));
      const secs = Number(d.study_seconds) || 6;
      let endStudy = () => {};
      const built = el("div", "sentence tiles-built");
      const bank = el("div", "opts tiles");
      let pos = 0;
      (d.tiles || []).forEach(w => {
        const b = el("button", "opt", esc(w));
        b.onclick = () => {
          if (pos >= words.length) return;
          if (fold(w) === fold(words[pos])) {
            b.disabled = true; b.classList.add("ok");
            built.innerHTML += (pos ? " " : "") + `<span class="w-ok">${esc(w)}</span>`;
            if (++pos === words.length) { endStudy(); fb.className = "feedback ok"; fb.textContent = "Correct!"; finish(); }
          } else {
            miss(); b.classList.add("bad"); setTimeout(() => b.classList.remove("bad"), 550);
            fb.className = "feedback bad"; fb.textContent = "Not quite — try again.";
          }
        };
        bank.appendChild(b);
      });
      endStudy = studyThenHide(card, markSentence(d.tokens || []), secs, replay => {
        card.append(built, bank, replay);
        return [built, bank, replay];
      }, miss);
    }

    // Study, then hide (recall, sentence tiles, memory mode): the sentence
    // with a draining bar, hidden when the time runs out or on a tap when
    // ready early. `build(replay)` then adds the answering controls, places
    // the replay button among them, and returns the controls. Replay hides
    // the controls and shows the sentence again for the same time; a second
    // look counts as a mistake, so the card is no longer "clean". Returns
    // end(), to call when the card is finished.
    function studyThenHide(card, html, secs, build, miss) {
      const shown = el("div", "sentence", html);
      const bar = el("div", "study-bar");
      const replay = el("button", "opt replay", "↻");
      replay.type = "button"; replay.title = "replay"; replay.setAttribute("aria-label", "replay");
      let controls = null, timer = 0, visible = false, ended = false;
      const hide = () => {
        if (!visible || ended) return;
        visible = false; clearTimeout(timer);
        shown.style.display = "none"; bar.style.display = "none";
        if (controls) controls.forEach(c => { c.style.display = ""; });
        else controls = build(replay) || [];
      };
      const show = () => {
        visible = true;
        bar.innerHTML = "";                                   // a fresh fill restarts the drain
        const fill = el("div", "study-fill"); fill.style.animationDuration = `${secs}s`; bar.appendChild(fill);
        shown.style.display = ""; bar.style.display = "";
        if (controls) controls.forEach(c => { c.style.display = "none"; });
        timer = setTimeout(hide, secs * 1000);
      };
      shown.onclick = hide;                                   // ready early: tap the sentence
      replay.onclick = () => { if (ended || visible) return; miss(); show(); };
      card.append(shown, bar);
      show();
      const end = () => { ended = true; clearTimeout(timer); shown.onclick = null; bar.style.display = "none"; replay.style.display = "none"; };
      (card.studyEnds = card.studyEnds || []).push(end);
      return end;
    }

    // Feature/value chips (data, not prose): {"Tense": "Imp → Past"} etc.
    function featureChips(features) {
      const row = el("div", "chips");
      Object.entries(foldTense(features)).forEach(([k, v]) => row.appendChild(el("span", "chip", `${esc(k)}: ${esc(shown(k, v))}`)));
      return row;
    }

    function keyDetails(ex) {
      const det = el("details", "reveal");
      det.appendChild(el("summary", null, "show answer key"));
      det.appendChild(el("div", null, "")).appendChild(el("span", "key",
        JSON.stringify({
          answer: ex.correct_answer, cells: ex.answer_cells, expected_morph: ex.expected_morph,
          pairs: ex.pairs, contrast: (ex.display || {}).contrast_feature,
          relation: (ex.display || {}).relation, collocation: (ex.metadata || {}).canonical,
          definition: (ex.metadata || {}).definition, id: ex.id
        }, (k, v) => v === undefined ? undefined : v)));
      return det;
    }

    if (filterEl) {
      uniq(ALL.map(e => e.type)).sort().forEach(t => filterEl.appendChild(el("option", null, esc(TAG[t] || t))).value = t);
      filterEl.onchange = e => { filterType = e.target.value; startRound(); };
    }
    if (skipEl) skipEl.onclick = () => nextDrill();
    if (reportEl) reportEl.onclick = openReport;
    startRound();
  }

  // --- interaction log: one row per finished card, in this browser only ----
  // The research-dataset idea (InteractionRecord) on a static page: no
  // server, no tracking — the learner (or teacher) exports a CSV. Storage
  // can be absent (private windows, blocked site data): every access is
  // guarded and the drills work without it.
  const LOG_KEY = "latincy-drills-log";
  const LOG_MAX = 5000;
  const LOG_VERSION = 1, STATE_VERSION = 1;
  const LOG_FIELDS = ["t", "source", "bank", "id", "stem", "type", "clean", "mistakes", "ms", "report", "text", "v"];

  // Where the log and the state are kept: localStorage unless a host page
  // passes its own store. A store that throws is treated as no storage.
  const localStore = {
    getItem: k => window.localStorage.getItem(k),
    setItem: (k, v) => window.localStorage.setItem(k, v),
    removeItem: k => window.localStorage.removeItem(k),
  };
  let store = localStore;
  function useStore(s) { store = s || localStore; }
  const listeners = [];
  function onRecord(fn) {
    listeners.push(fn);
    return () => { const i = listeners.indexOf(fn); if (i >= 0) listeners.splice(i, 1); };
  }

  // Report choices: what the learner says is wrong with a card.
  // [value logged in `report`, button label]
  const REPORT_CHOICES = [["question", "the question"], ["answer", "the answer"], ["both", "both"]];
  const REPORT_PROMPT = "What's wrong?";
  const REPORT_THANKS = "reported";

  // A report is about the exercise, so it reaches every card drawn from the
  // same stem (other options, a regenerated bank); a card without a stem is
  // known by its bank (a text, on a built site) and its id there.
  const itemKey = ex => ex.stem ? `stem:${ex.stem}` : `${ex.bank || ""}|${ex.id || ""}`;
  const rowKey = r => r.stem ? `stem:${r.stem}` : `${r.bank || ""}|${r.id || ""}`;
  // The Latin a reported card showed, so a report reads without the bank.
  function itemText(ex) {
    const d = ex.display || {};
    return d.sentence || (Array.isArray(d.tokens) ? d.tokens.join(" ") : "") || d.lemma || "";
  }
  function reportedKeys(key) {
    return new Set(readLog(key).filter(r => r.report && (r.stem || r.id)).map(rowKey));
  }

  function readLog(key) {
    try { return JSON.parse(store.getItem(key || LOG_KEY) || "[]"); } catch (e) { return []; }
  }
  function record(key, row) {
    row = Object.assign({}, row, { v: LOG_VERSION });
    try {
      const rows = readLog(key); rows.push(row);
      store.setItem(key || LOG_KEY, JSON.stringify(rows.slice(-LOG_MAX)));
    } catch (e) { /* no storage: drills still work */ }
    listeners.slice().forEach(fn => { try { fn(row); } catch (e) { /* a hook never stops the drills */ } });
  }
  function clearLog(key) { try { store.removeItem(key || LOG_KEY); } catch (e) { /* ignore */ } }

  // Per-type totals: {type: {n, clean, ms}} (ms = mean time to finish a card).
  // Reports, and attempts on cards later reported, are left out.
  function summary(key) {
    const out = {}, rows = readLog(key), gone = reportedKeys(key);
    rows.filter(r => !r.report && !gone.has(rowKey(r))).forEach(r => {
      const s = out[r.type] || (out[r.type] = { n: 0, clean: 0, ms: 0 });
      s.n++; if (r.clean) s.clean++; s.ms += Number(r.ms) || 0;
    });
    Object.values(out).forEach(s => { s.ms = s.n ? Math.round(s.ms / s.n) : 0; });
    return out;
  }

  function toCSV(rows) {
    const cell = v => { const s = String(v == null ? "" : v); return /[",\n]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s; };
    return [LOG_FIELDS.join(","), ...rows.map(r => LOG_FIELDS.map(f => cell(r[f])).join(","))].join("\n") + "\n";
  }
  function exportCSV(key, filename) {
    const blob = new Blob([toCSV(readLog(key))], { type: "text/csv" });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob); a.download = filename || "latincy-drills.csv";
    document.body.appendChild(a); a.click(); a.remove();
    setTimeout(() => URL.revokeObjectURL(a.href), 1000);
  }

  // ---- Scheduling -------------------------------------------------------------
  // The browser half of latincy_learn.dynamics: the same grade scale, Leitner
  // rule and selection order as the Python, which tests/test_engine_schedule.py
  // checks by running one history through both. The stored state has the shape
  // of LearnerModel.to_dict() — {scheduler, kinds, states: [...]}, times in
  // epoch seconds — so LatincyDrills.state() loads with LearnerModel.from_dict().
  // Keys come from each item's `components` list, written by the bank's
  // producer; nothing is derived here, and an item without the list moves no state.
  const STATE_KEY = "latincy-drills-state";
  const DAY = 86400;
  const LEITNER = { intervals: [1, 2, 4, 8, 16], passing: 4 };   // days per box
  const TRACKED = ["lemma", "form", "feat", "rel", "function", "collocation"];
  const volatile = {};              // the state, when there is no storage to keep it in

  // 0–5: 5 clean, 3 one mistake, 2 two, 1 otherwise.
  const grade = (clean, mistakes) => (clean && !mistakes) ? 5 : ({ 1: 3, 2: 2 }[mistakes] || 1);
  const kindOf = key => String(key).split(":", 1)[0];
  const tracks = (model, key) => model.kinds === null || model.kinds.indexOf(kindOf(key)) >= 0;
  const newState = key => ({ key: key, seen: 0, reps: 0, lapses: 0, box: 0, ease: 2.5, interval: 0, last: 0, due: 0 });

  // A clean answer moves a key up one box; anything else sends it back to the first.
  function leitner(state, g, now) {
    const ok = g >= LEITNER.passing;
    const box = ok ? Math.min(state.box + 1, LEITNER.intervals.length - 1) : 0;
    const interval = LEITNER.intervals[box];
    return Object.assign({}, state, {
      seen: state.seen + 1, reps: ok ? state.reps + 1 : 0, lapses: state.lapses + (ok || !state.reps ? 0 : 1),
      box: box, interval: interval, last: now, due: now + interval * DAY,
    });
  }

  function loadState(key) {
    key = key || STATE_KEY;
    let data = volatile[key];
    try { const raw = store.getItem(key); if (raw) data = JSON.parse(raw); } catch (e) { /* no storage */ }
    return fromPlain(data);
  }
  function fromPlain(data) {
    const states = new Map();
    ((data && data.states) || []).forEach(s => states.set(s.key, s));
    return { scheduler: "Leitner", kinds: data && "kinds" in data ? data.kinds : TRACKED, states: states };
  }
  const plainState = model => ({ version: STATE_VERSION, scheduler: model.scheduler, kinds: model.kinds,
                                  states: [...model.states.values()] });
  function saveState(key, model) {
    const data = plainState(model);
    volatile[key || STATE_KEY] = data;
    try { store.setItem(key || STATE_KEY, JSON.stringify(data)); } catch (e) { /* no storage */ }
  }
  function clearState(key) {
    delete volatile[key || STATE_KEY];
    try { store.removeItem(key || STATE_KEY); } catch (e) { /* ignore */ }
  }

  // The log says whether a card went cleanly, not which part went wrong, so
  // every tracked key of the card moves together.
  function recordAttempt(model, keys, clean, mistakes, now) {
    const g = grade(clean, mistakes);
    (keys || []).forEach(key => {
      if (tracks(model, key)) model.states.set(key, leitner(model.states.get(key) || newState(key), g, now));
    });
    return model;
  }

  // States due at `now`, most overdue first.
  const dueStates = (model, now) => [...model.states.values()].filter(s => s.due <= now).sort((a, b) => a.due - b.due);

  // The next n cards: due keys first (most overdue first), then keys not yet
  // met, then the rest; `rand` only breaks ties.
  function select(items, model, n, now, maxPerType, rand) {
    rand = rand || Math.random;
    const due = new Map(dueStates(model, now).map(s => [s.key, (now - s.due) / DAY]));
    const scored = items.map(item => {
      let overdue = 0, fresh = 0;
      (item.components || []).forEach(k => {
        if (!tracks(model, k)) return;
        if (due.has(k)) overdue += 1 + due.get(k);
        else if (!model.states.has(k)) fresh++;
      });
      return { item: item, s: [overdue, fresh, rand()] };
    });
    scored.sort((a, b) => b.s[0] - a.s[0] || b.s[1] - a.s[1] || b.s[2] - a.s[2]);
    const chosen = [], perType = {};
    for (const row of scored) {
      const kind = String(row.item.type || "");
      if (maxPerType != null && (perType[kind] || 0) >= maxPerType) continue;
      chosen.push(row.item); perType[kind] = (perType[kind] || 0) + 1;
      if (chosen.length === n) break;
    }
    return interleave(chosen);
  }

  // Keep the ranking, but put no two cards of one type side by side when an
  // order without that exists: the next card is the best-ranked one of another
  // type than the last, unless some type now makes up more than half of what
  // is left — then it has to go next, or two of it will meet later.
  function interleave(items) {
    const out = [], waiting = items.slice();
    while (waiting.length) {
      const first = !out.length, last = first ? null : out[out.length - 1].type;
      const counts = new Map();
      waiting.forEach(item => counts.set(item.type, (counts.get(item.type) || 0) + 1));
      const crowded = [...counts].filter(([t, c]) => c > Math.floor(waiting.length / 2) && (first || t !== last));
      const at = crowded.length ? waiting.findIndex(item => item.type === crowded[0][0])
                                : waiting.findIndex(item => first || item.type !== last);
      out.push(waiting.splice(at < 0 ? 0 : at, 1)[0]);
    }
    return out;
  }

  window.LatincyDrills = {
    mount: mount, TAG: TAG,
    log: readLog, summary: summary, toCSV: toCSV, exportCSV: exportCSV, clearLog: clearLog,
    useStore: useStore, onRecord: onRecord,
    state: key => plainState(loadState(key)), clearState: clearState,
    dynamics: { grade: grade, leitner: leitner, newState: newState, load: loadState, save: saveState,
                record: recordAttempt, due: dueStates, select: select, interleave: interleave },
  };
})();
