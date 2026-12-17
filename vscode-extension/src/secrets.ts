import * as vscode from "vscode";

const GEMINI_KEY_SECRET = "codeassist.geminiApiKey";

export class SecretKeyManager {
  constructor(private readonly secrets: vscode.SecretStorage) {}

  async saveGeminiKey(apiKey: string): Promise<boolean> {
    const trimmed = apiKey.trim();
    if (!trimmed) {
      return false;
    }
    await this.secrets.store(GEMINI_KEY_SECRET, trimmed);
    return true;
  }

  async getGeminiKey(): Promise<string | undefined> {
    const val = await this.secrets.get(GEMINI_KEY_SECRET);
    return val?.trim() || undefined;
  }

  async hasGeminiKey(): Promise<boolean> {
    const val = await this.getGeminiKey();
    return Boolean(val);
  }

  async clearGeminiKey(): Promise<void> {
    await this.secrets.delete(GEMINI_KEY_SECRET);
  }
}
