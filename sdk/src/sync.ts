// sdk/src/sync.ts
// ─────────────────
// ADR-004: Timestamp Synchronisation — client-side
//
// Phase 1: Calibration handshake on session init.
//          Computes client_clock_offset_ms = server_time - client_time.
// Phase 3: Periodic heartbeats to detect cumulative drift.

import type {
  CalibrationRequest,
  CalibrationResponse,
  HeartbeatPayload,
} from "./types";

export class SyncManager {
  private sessionId: string;
  private ingestionUrl: string;
  private sdkVersion: string;

  private clientClockOffsetMs: number = 0;
  private syncState: HeartbeatPayload["sync_state"] = "sync_verified";
  private monotonicCounter: number = 0;
  private cumulativeDriftMs: number = 0;

  private heartbeatInterval: ReturnType<typeof setInterval> | null = null;

  constructor(
    sessionId: string,
    ingestionUrl: string,
    sdkVersion: string = "1.0.0"
  ) {
    this.sessionId = sessionId;
    this.ingestionUrl = ingestionUrl;
    this.sdkVersion = sdkVersion;
  }

  // ── Phase 1: Initial calibration ───────────────────────────────────────────

  async calibrate(): Promise<void> {
    const payload: CalibrationRequest = {
      session_id: this.sessionId,
      client_timestamp_ms: Date.now(),
      sdk_version: this.sdkVersion,
    };

    try {
      const res = await fetch(`${this.ingestionUrl}/calibrate`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });

      if (!res.ok) {
        console.warn("[BL SDK] Clock calibration failed:", res.status);
        return;
      }

      const data: CalibrationResponse = await res.json();
      this.clientClockOffsetMs = data.client_clock_offset_ms;
      console.debug(
        `[BL SDK] Clock calibrated. offset=${this.clientClockOffsetMs}ms`
      );
    } catch (err) {
      console.warn("[BL SDK] Calibration request failed:", err);
    }
  }

  // ── Corrected timestamp ────────────────────────────────────────────────────

  correctedNow(): number {
    return Date.now() + this.clientClockOffsetMs;
  }

  // ── Phase 3: Heartbeat ─────────────────────────────────────────────────────

  startHeartbeat(intervalMs: number = 30_000): void {
    this.heartbeatInterval = setInterval(
      () => this.sendHeartbeat(),
      intervalMs
    );
  }

  stopHeartbeat(): void {
    if (this.heartbeatInterval) {
      clearInterval(this.heartbeatInterval);
      this.heartbeatInterval = null;
    }
  }

  private async sendHeartbeat(): Promise<void> {
    this.monotonicCounter += 1;
    const payload: HeartbeatPayload = {
      session_id: this.sessionId,
      corrected_timestamp_ms: this.correctedNow(),
      monotonic_counter: this.monotonicCounter,
      cumulative_drift_ms: this.cumulativeDriftMs,
      sync_state: this.syncState,
    };

    try {
      const res = await fetch(`${this.ingestionUrl}/heartbeat`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });

      if (res.ok) {
        const updated: HeartbeatPayload = await res.json();
        this.syncState = updated.sync_state;
        this.cumulativeDriftMs = updated.cumulative_drift_ms;

        if (
          updated.sync_state === "sync_degraded" ||
          updated.sync_state === "sync_failed"
        ) {
          console.warn(
            `[BL SDK] Sync degraded: state=${updated.sync_state} drift=${updated.cumulative_drift_ms}ms`
          );
        }
      }
    } catch {
      // Heartbeat failures are non-fatal
    }
  }

  get offset(): number {
    return this.clientClockOffsetMs;
  }

  get state(): HeartbeatPayload["sync_state"] {
    return this.syncState;
  }
}
