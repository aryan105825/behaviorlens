// sdk/src/tracker.ts
// ───────────────────
// BehaviorLens Browser SDK — Main Tracker
//
// Captures DOM events, rage clicks, scroll stops, form submits,
// JS errors, and page loads. Batches events and flushes to the
// ingestion service. Masks PII fields before transmission.

import { SyncManager } from "./sync";
import type { SDKEvent, TrackerConfig, TriggerEvent } from "./types";

const DEFAULT_CONFIG: Required<TrackerConfig> = {
  sessionId: "",
  ingestionUrl: "http://localhost:8000",
  sdkVersion: "1.0.0",
  heartbeatIntervalMs: 30_000,
  batchFlushIntervalMs: 2_000,
  batchMaxSize: 50,
  enableVideoCapture: false,
  enableConsoleCapture: true,
  rageClickThreshold: 3,
  rageClickWindowMs: 1_000,
};

// PII field selectors — masked before any event leaves the browser
const PII_SELECTORS = [
  'input[type="password"]',
  'input[type="email"]',
  'input[name*="card"]',
  'input[name*="cvv"]',
  'input[name*="ssn"]',
  'input[autocomplete="cc-number"]',
];

function generateId(): string {
  return `${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 9)}`;
}

function isMasked(el: Element): boolean {
  return PII_SELECTORS.some((sel) => el.matches(sel));
}

function cssSelector(el: Element): string {
  if (el.id) return `#${el.id}`;
  const tag = el.tagName.toLowerCase();
  const cls = Array.from(el.classList).slice(0, 2).join(".");
  return cls ? `${tag}.${cls}` : tag;
}

// ─────────────────────────────────────────────
// Rage click tracker
// ─────────────────────────────────────────────

interface ClickRecord {
  selector: string;
  times: number[];
}

class RageClickDetector {
  private clicks: Map<string, ClickRecord> = new Map();
  private threshold: number;
  private windowMs: number;

  constructor(threshold: number, windowMs: number) {
    this.threshold = threshold;
    this.windowMs = windowMs;
  }

  record(selector: string): boolean {
    const now = Date.now();
    let rec = this.clicks.get(selector);
    if (!rec) {
      rec = { selector, times: [] };
      this.clicks.set(selector, rec);
    }
    rec.times = rec.times.filter((t) => now - t < this.windowMs);
    rec.times.push(now);
    return rec.times.length >= this.threshold;
  }

  count(selector: string): number {
    return this.clicks.get(selector)?.times.length ?? 0;
  }
}

// ─────────────────────────────────────────────
// Main Tracker
// ─────────────────────────────────────────────

export class BLTracker {
  private cfg: Required<TrackerConfig>;
  private sessionId: string;
  private sync: SyncManager;
  private queue: SDKEvent[] = [];
  private flushTimer: ReturnType<typeof setInterval> | null = null;
  private rageDetector: RageClickDetector;
  private lastScrollStop: ReturnType<typeof setTimeout> | null = null;
  private mediaRecorder: MediaRecorder | null = null;
  private chunkIndex = 0;
  private active = false;

  constructor(config: TrackerConfig) {
    this.cfg = { ...DEFAULT_CONFIG, ...config };
    this.sessionId = this.cfg.sessionId || generateId();
    this.sync = new SyncManager(
      this.sessionId,
      this.cfg.ingestionUrl,
      this.cfg.sdkVersion
    );
    this.rageDetector = new RageClickDetector(
      this.cfg.rageClickThreshold,
      this.cfg.rageClickWindowMs
    );
  }

  // ── Lifecycle ──────────────────────────────────────────────────────────────

  async init(): Promise<void> {
    await this.sync.calibrate();
    this.attachListeners();
    this.sync.startHeartbeat(this.cfg.heartbeatIntervalMs);
    this.flushTimer = setInterval(
      () => this.flush(),
      this.cfg.batchFlushIntervalMs
    );
    if (this.cfg.enableVideoCapture) {
      await this.startVideoCapture();
    }
    this.active = true;
    this.push("on_page_load", document.documentElement, {
      title: document.title,
      referrer: document.referrer,
    });
    console.debug("[BL SDK] Tracker initialised", { sessionId: this.sessionId });
  }

  destroy(): void {
    this.active = false;
    this.detachListeners();
    this.sync.stopHeartbeat();
    if (this.flushTimer) clearInterval(this.flushTimer);
    this.flush();
    this.stopVideoCapture();
  }

  get session(): string {
    return this.sessionId;
  }

  // ── Event construction ─────────────────────────────────────────────────────

  private push(
    eventType: TriggerEvent,
    el: Element | null,
    metadata: Record<string, unknown> = {}
  ): void {
    if (!this.active) return;

    const masked = el && isMasked(el);
    const event: SDKEvent = {
      event_id: generateId(),
      session_id: this.sessionId,
      event_type: eventType,
      client_timestamp_ms: this.sync.correctedNow(),
      url: window.location.href,
      element_selector: el && !masked ? cssSelector(el) : undefined,
      element_text:
        el && !masked
          ? (el as HTMLElement).innerText?.slice(0, 100) || undefined
          : undefined,
      metadata,
    };

    this.queue.push(event);
    if (this.queue.length >= this.cfg.batchMaxSize) {
      this.flush();
    }
  }

  // ── Flush ──────────────────────────────────────────────────────────────────

  private async flush(): Promise<void> {
    if (!this.queue.length) return;
    const batch = this.queue.splice(0);
    try {
      await fetch(`${this.cfg.ingestionUrl}/ingest/events`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(batch),
        keepalive: true,
      });
    } catch {
      // Re-queue on failure (once)
      this.queue.unshift(...batch);
    }
  }

  // ── DOM listeners ──────────────────────────────────────────────────────────

  private _onClick = (e: MouseEvent): void => {
    const el = e.target as Element;
    const selector = cssSelector(el);
    const isRage = this.rageDetector.record(selector);
    if (isRage) {
      this.push("on_rage_click", el, {
        click_count: this.rageDetector.count(selector),
      });
    } else {
      this.push("on_click", el, { x: e.clientX, y: e.clientY });
    }
  };

  private _onScroll = (): void => {
    if (this.lastScrollStop) clearTimeout(this.lastScrollStop);
    this.lastScrollStop = setTimeout(() => {
      this.push("on_scroll_stop", document.documentElement, {
        scroll_y: window.scrollY,
        scroll_pct: Math.round(
          (window.scrollY /
            (document.documentElement.scrollHeight - window.innerHeight)) *
            100
        ),
      });
    }, 300);
  };

  private _onSubmit = (e: SubmitEvent): void => {
    const form = e.target as HTMLFormElement;
    this.push("on_form_submit", form, { action: form.action, method: form.method });
  };

  private _onBlur = (e: FocusEvent): void => {
    const el = e.target as Element;
    if (el.tagName === "INPUT" || el.tagName === "TEXTAREA") {
      this.push("on_input_blur", el, {});
    }
  };

  private _onError = (e: ErrorEvent): void => {
    this.push("on_error", null, {
      message: e.message,
      filename: e.filename,
      lineno: e.lineno,
      colno: e.colno,
    });
  };

  private _onUnhandledRejection = (e: PromiseRejectionEvent): void => {
    this.push("on_error", null, {
      message: String(e.reason),
      type: "unhandled_promise_rejection",
    });
  };

  private attachListeners(): void {
    document.addEventListener("click", this._onClick, { capture: true });
    window.addEventListener("scroll", this._onScroll, { passive: true });
    document.addEventListener("submit", this._onSubmit, { capture: true });
    document.addEventListener("blur", this._onBlur, {
      capture: true,
      passive: true,
    });
    window.addEventListener("error", this._onError);
    window.addEventListener("unhandledrejection", this._onUnhandledRejection);
  }

  private detachListeners(): void {
    document.removeEventListener("click", this._onClick, { capture: true });
    window.removeEventListener("scroll", this._onScroll);
    document.removeEventListener("submit", this._onSubmit, { capture: true });
    document.removeEventListener("blur", this._onBlur, { capture: true });
    window.removeEventListener("error", this._onError);
    window.removeEventListener(
      "unhandledrejection",
      this._onUnhandledRejection
    );
  }

  // ── Video capture (optional) ───────────────────────────────────────────────

  private async startVideoCapture(): Promise<void> {
    try {
      const stream = await navigator.mediaDevices.getDisplayMedia({
        video: { frameRate: 5 },
        audio: false,
      });
      this.mediaRecorder = new MediaRecorder(stream, {
        mimeType: "video/webm;codecs=vp8",
      });
      this.mediaRecorder.ondataavailable = async (e) => {
        if (e.data.size > 0) {
          const form = new FormData();
          form.append("file", e.data, `chunk_${String(this.chunkIndex).padStart(5,'0')}.webm`);
          await fetch(
            `${this.cfg.ingestionUrl}/ingest/video/${this.sessionId}?chunk_index=${this.chunkIndex}`,
            { method: "POST", body: form }
          ).catch(() => {});
          this.chunkIndex++;
        }
      };
      this.mediaRecorder.start(10_000); // 10s chunks
    } catch (err) {
      console.warn("[BL SDK] Video capture unavailable:", err);
    }
  }

  private stopVideoCapture(): void {
    this.mediaRecorder?.stop();
    this.mediaRecorder = null;
  }
}
