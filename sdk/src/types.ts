// sdk/src/types.ts
// ─────────────────
// Shared TypeScript types for the BehaviorLens browser SDK.
// These types are serialised to JSON and sent to the ingestion service.

export type TriggerEvent =
  | "on_error"
  | "on_rage_click"
  | "on_form_submit"
  | "on_page_load"
  | "on_click"
  | "on_scroll_stop"
  | "on_input_blur"
  | "heartbeat";

export interface SDKEvent {
  event_id: string;
  session_id: string;
  event_type: TriggerEvent;
  client_timestamp_ms: number;
  url: string;
  element_selector?: string;
  element_text?: string;
  x?: number;
  y?: number;
  metadata: Record<string, unknown>;
}

export interface CalibrationRequest {
  session_id: string;
  client_timestamp_ms: number;
  sdk_version: string;
}

export interface CalibrationResponse {
  session_id: string;
  server_timestamp_ms: number;
  client_clock_offset_ms: number;
  sync_tolerance_ms: number;
}

export interface HeartbeatPayload {
  session_id: string;
  corrected_timestamp_ms: number;
  monotonic_counter: number;
  cumulative_drift_ms: number;
  sync_state: "sync_verified" | "sync_acceptable" | "sync_degraded" | "sync_failed";
}

export interface TrackerConfig {
  sessionId?: string;
  ingestionUrl: string;
  sdkVersion?: string;
  heartbeatIntervalMs?: number;
  batchFlushIntervalMs?: number;
  batchMaxSize?: number;
  enableVideoCapture?: boolean;
  enableConsoleCapture?: boolean;
  rageClickThreshold?: number;    // clicks within rageClickWindowMs
  rageClickWindowMs?: number;
}
