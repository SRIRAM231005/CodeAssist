import WebSocket from "ws";
import { WsEnvelope } from "./types";

export class BackendWsClient {
  private ws: WebSocket | null = null;
  private connecting: Promise<void> | null = null;

  constructor(
    private readonly getBaseUrl: () => string,
    private readonly sessionId: string,
    private readonly onEnvelope: (env: WsEnvelope) => void,
    private readonly onDisconnect: () => void
  ) {}

  async ensureConnected(): Promise<void> {
    if (this.ws && this.ws.readyState === WebSocket.OPEN) {
      return;
    }
    if (this.connecting) {
      return this.connecting;
    }
    const base = this.getBaseUrl().replace(/\/+$/, "");
    const url = `${base}/ws/analyze/${encodeURIComponent(this.sessionId)}`;
    this.connecting = new Promise<void>((resolve, reject) => {
      const socket = new WebSocket(url);
      this.ws = socket;

      socket.once("open", () => {
        this.connecting = null;
        resolve();
      });

      socket.once("error", (err) => {
        this.connecting = null;
        reject(err);
      });

      socket.on("message", (data) => {
        try {
          const parsed = JSON.parse(data.toString()) as WsEnvelope;
          this.onEnvelope(parsed);
        } catch {
          // Ignore malformed frames
        }
      });

      socket.on("close", () => {
        this.ws = null;
        this.connecting = null;
        this.onDisconnect();
      });
    });
    return this.connecting;
  }

  send(type: string, analysisId: string | null, payload: Record<string, unknown>): void {
    if (!this.ws || this.ws.readyState !== WebSocket.OPEN) {
      throw new Error("WebSocket is not connected.");
    }
    const envelope: WsEnvelope = {
      type,
      session_id: this.sessionId,
      analysis_id: analysisId,
      timestamp: new Date().toISOString(),
      payload,
    };
    this.ws.send(JSON.stringify(envelope));
  }

  dispose(): void {
    if (this.ws) {
      this.ws.close();
      this.ws = null;
    }
  }
}
