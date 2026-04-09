/**
 * BehaviorLens Browser SDK — bl-tracker.js
 * Drop-in script for demo store. Captures DOM events, batches,
 * and flushes to the BehaviorLens ingestion service.
 */
(function () {
  "use strict";

  // ── Utilities ──────────────────────────────────────────────────────────────

  function generateId() {
    return Date.now().toString(36) + "-" + Math.random().toString(36).slice(2, 9);
  }

  function cssSelector(el) {
    if (!el) return "unknown";
    if (el.id) return "#" + el.id;
    const tag = el.tagName ? el.tagName.toLowerCase() : "unknown";
    const cls = Array.from(el.classList || []).slice(0, 2).join(".");
    return cls ? tag + "." + cls : tag;
  }

  const PII_SELECTORS = [
    'input[type="password"]', 'input[type="email"]',
    'input[name*="card"]', 'input[name*="cvv"]', 'input[name*="ssn"]',
  ];

  function isMasked(el) {
    return el && PII_SELECTORS.some(function (sel) {
      try { return el.matches(sel); } catch (_) { return false; }
    });
  }

  // ── SyncManager ────────────────────────────────────────────────────────────

  function SyncManager(sessionId, ingestionUrl) {
    this.sessionId = sessionId;
    this.ingestionUrl = ingestionUrl;
    this.offset = 0;
    this.syncState = "sync_verified";
    this.monotonicCounter = 0;
    this.cumulativeDrift = 0;
    this._heartbeatTimer = null;
  }

  SyncManager.prototype.calibrate = async function () {
    try {
      const res = await fetch(this.ingestionUrl + "/calibrate", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          session_id: this.sessionId,
          client_timestamp_ms: Date.now(),
          sdk_version: "1.0.0",
        }),
      });
      if (res.ok) {
        const data = await res.json();
        this.offset = data.client_clock_offset_ms || 0;
        console.debug("[BL SDK] Calibrated. offset=" + this.offset + "ms");
      }
    } catch (e) {
      console.warn("[BL SDK] Calibration failed:", e);
    }
  };

  SyncManager.prototype.correctedNow = function () {
    return Date.now() + this.offset;
  };

  SyncManager.prototype.startHeartbeat = function (intervalMs) {
    const self = this;
    this._heartbeatTimer = setInterval(async function () {
      self.monotonicCounter++;
      try {
        const res = await fetch(self.ingestionUrl + "/heartbeat", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            session_id: self.sessionId,
            corrected_timestamp_ms: self.correctedNow(),
            monotonic_counter: self.monotonicCounter,
            cumulative_drift_ms: self.cumulativeDrift,
            sync_state: self.syncState,
          }),
        });
        if (res.ok) {
          const updated = await res.json();
          self.syncState = updated.sync_state || self.syncState;
          self.cumulativeDrift = updated.cumulative_drift_ms || self.cumulativeDrift;
          if (self.syncState === "sync_degraded" || self.syncState === "sync_failed") {
            console.warn("[BL SDK] Sync " + self.syncState + " drift=" + self.cumulativeDrift + "ms");
          }
        }
      } catch (_) { /* non-fatal */ }
    }, intervalMs || 30000);
  };

  SyncManager.prototype.stopHeartbeat = function () {
    if (this._heartbeatTimer) clearInterval(this._heartbeatTimer);
  };

  // ── RageClickDetector ──────────────────────────────────────────────────────

  function RageClickDetector(threshold, windowMs) {
    this.threshold = threshold || 3;
    this.windowMs = windowMs || 1000;
    this.clicks = {};
  }

  RageClickDetector.prototype.record = function (selector) {
    const now = Date.now();
    if (!this.clicks[selector]) this.clicks[selector] = [];
    this.clicks[selector] = this.clicks[selector].filter(function (t) {
      return now - t < 1000;
    });
    this.clicks[selector].push(now);
    return this.clicks[selector].length >= this.threshold;
  };

  RageClickDetector.prototype.count = function (selector) {
    return (this.clicks[selector] || []).length;
  };

  // ── BLTracker ──────────────────────────────────────────────────────────────

  function BLTracker(config) {
    this.cfg = Object.assign({
      ingestionUrl: "http://localhost:8000",
      heartbeatIntervalMs: 30000,
      batchFlushIntervalMs: 2000,
      batchMaxSize: 50,
    }, config);
    this.sessionId = config.sessionId || generateId();
    this.sync = new SyncManager(this.sessionId, this.cfg.ingestionUrl);
    this.rageDetector = new RageClickDetector(3, 1000);
    this.queue = [];
    this._flushTimer = null;
    this._scrollTimer = null;
    this.active = false;

    // Bound handlers
    this._onClick = this._onClick.bind(this);
    this._onScroll = this._onScroll.bind(this);
    this._onSubmit = this._onSubmit.bind(this);
    this._onBlur = this._onBlur.bind(this);
    this._onError = this._onError.bind(this);
    this._onUnhandledRejection = this._onUnhandledRejection.bind(this);
  }

  BLTracker.prototype.init = async function () {
    await this.sync.calibrate();
    this._attachListeners();
    this.sync.startHeartbeat(this.cfg.heartbeatIntervalMs);
    const self = this;
    this._flushTimer = setInterval(function () { self.flush(); }, this.cfg.batchFlushIntervalMs);
    this.active = true;
    this._push("on_page_load", document.documentElement, {
      title: document.title,
      referrer: document.referrer,
      url: window.location.href,
    });
    console.debug("[BL SDK] Tracker initialised", { sessionId: this.sessionId });
  };

  BLTracker.prototype.destroy = function () {
    this.active = false;
    this._detachListeners();
    this.sync.stopHeartbeat();
    if (this._flushTimer) clearInterval(this._flushTimer);
    this.flush();
  };

  BLTracker.prototype._push = function (eventType, el, metadata) {
    if (!this.active) return;
    const masked = el && isMasked(el);
    const event = {
      event_id: generateId(),
      session_id: this.sessionId,
      event_type: eventType,
      client_timestamp_ms: this.sync.correctedNow(),
      url: window.location.href,
      element_selector: el && !masked ? cssSelector(el) : undefined,
      element_text: el && !masked ? ((el.innerText || "").slice(0, 100) || undefined) : undefined,
      metadata: metadata || {},
    };
    this.queue.push(event);
    if (this.queue.length >= this.cfg.batchMaxSize) this.flush();
  };

  BLTracker.prototype.flush = async function () {
    if (!this.queue.length) return;
    const batch = this.queue.splice(0);
    try {
      await fetch(this.cfg.ingestionUrl + "/ingest/events", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(batch),
        keepalive: true,
      });
    } catch (_) {
      this.queue.unshift.apply(this.queue, batch);
    }
  };

  BLTracker.prototype._onClick = function (e) {
    const el = e.target;
    const selector = cssSelector(el);
    const isRage = this.rageDetector.record(selector);
    if (isRage) {
      this._push("on_rage_click", el, { click_count: this.rageDetector.count(selector) });
    } else {
      this._push("on_click", el, { x: e.clientX, y: e.clientY });
    }
  };

  BLTracker.prototype._onScroll = function () {
    if (this._scrollTimer) clearTimeout(this._scrollTimer);
    const self = this;
    this._scrollTimer = setTimeout(function () {
      const scrollH = document.documentElement.scrollHeight - window.innerHeight;
      self._push("on_scroll_stop", document.documentElement, {
        scroll_y: window.scrollY,
        scroll_pct: scrollH > 0 ? Math.round((window.scrollY / scrollH) * 100) : 0,
      });
    }, 300);
  };

  BLTracker.prototype._onSubmit = function (e) {
    const form = e.target;
    this._push("on_form_submit", form, { action: form.action, method: form.method });
  };

  BLTracker.prototype._onBlur = function (e) {
    const el = e.target;
    if (el.tagName === "INPUT" || el.tagName === "TEXTAREA" || el.tagName === "SELECT") {
      this._push("on_input_blur", el, {});
    }
  };

  BLTracker.prototype._onError = function (e) {
    this._push("on_error", null, { message: e.message, filename: e.filename, lineno: e.lineno });
  };

  BLTracker.prototype._onUnhandledRejection = function (e) {
    this._push("on_error", null, { message: String(e.reason), type: "unhandled_promise_rejection" });
  };

  BLTracker.prototype._attachListeners = function () {
    document.addEventListener("click", this._onClick, { capture: true });
    window.addEventListener("scroll", this._onScroll, { passive: true });
    document.addEventListener("submit", this._onSubmit, { capture: true });
    document.addEventListener("blur", this._onBlur, { capture: true, passive: true });
    window.addEventListener("error", this._onError);
    window.addEventListener("unhandledrejection", this._onUnhandledRejection);
  };

  BLTracker.prototype._detachListeners = function () {
    document.removeEventListener("click", this._onClick, { capture: true });
    window.removeEventListener("scroll", this._onScroll);
    document.removeEventListener("submit", this._onSubmit, { capture: true });
    document.removeEventListener("blur", this._onBlur, { capture: true });
    window.removeEventListener("error", this._onError);
    window.removeEventListener("unhandledrejection", this._onUnhandledRejection);
  };

  // ── Export ─────────────────────────────────────────────────────────────────
  window.BLTracker = BLTracker;
})();
