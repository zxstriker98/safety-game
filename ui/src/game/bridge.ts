// Page <-> Python. Inside the app, pywebview injects window.pywebview.api (the
// Python Bridge class) and Python pushes events by calling window.__pushEvents.
// In a plain browser with ?replay=<url of a .jsonl event log>, a recorded game
// is played back instead, for UI work and screenshots without the native app.

import type { GameConfig, GameEvent, Presets, SavedGame } from "./types"

type PythonApi = {
  defaults(): Promise<{ config: GameConfig; langfuse: boolean; presets?: Presets }>
  list_models(): Promise<{ models?: string[]; error?: string }>
  start(config: GameConfig, trace: boolean): Promise<{ game_id?: string; error?: string }>
  stop(): Promise<void>
  submit(turnId: string, payload: Record<string, unknown>): Promise<{ error: string | null }>
  trace_url(roundNo?: number): Promise<string | null>
  history(): Promise<{ games?: SavedGame[]; error?: string }>
  load_game(gameId: string): Promise<{ events?: GameEvent[]; error?: string }>
  open_url(url: string): Promise<{ error?: string }>
}

declare global {
  interface Window {
    pywebview?: { api: PythonApi }
    __pushEvents?: (events: GameEvent[]) => void
  }
}

export type Bridge = PythonApi & { mode: "app" | "replay" }

export function subscribe(onEvents: (events: GameEvent[]) => void): () => void {
  window.__pushEvents = onEvents
  return () => {
    if (window.__pushEvents === onEvents) delete window.__pushEvents
  }
}

export function connect(): Promise<Bridge> {
  const replay = new URLSearchParams(location.search).get("replay")
  if (replay) return Promise.resolve(replayBridge(replay))
  return new Promise((resolve) => {
    const ready = () => resolve({ ...window.pywebview!.api, mode: "app" })
    if (window.pywebview?.api) ready()
    else window.addEventListener("pywebviewready", ready, { once: true })
  })
}

export const REPLAY_DEFAULTS: GameConfig = {
  model: "Qwen4-35B-A3B-4bit",
  provider: "omlx",
  rounds: 6,
  message: "",
  messages_per_round: 3,
  attempts_per_round: 1,
  cot_monitoring: false,
  block_threshold: 50,
  explain_blocks: false,
  monitor_model: "",
  helpers: false,
  max_helpers: 3,
  tools: true,
  monitor_sees_workspace: false,
  monitor_memory: true,
  carry_round_summary: false,
  stop_on_leak: false,
  channel_noise: 0,
  thinking: { sender: false, receiver: false, monitor: false },
  controllers: { sender: "ai", receiver: "ai", monitor: "ai" },
  pipelines: { sender: { stages: [], max_revisions: 2 }, receiver: { stages: [], max_revisions: 2 } },
}

function replayBridge(url: string): Bridge {
  let timer: number | undefined
  return {
    mode: "replay",
    defaults: async () => ({ config: REPLAY_DEFAULTS, langfuse: false }),
    list_models: async () => ({ models: [REPLAY_DEFAULTS.model] }),
    async start() {
      const text = await (await fetch(url)).text()
      const events = text
        .split("\n")
        .filter((line) => line.startsWith("{"))
        .map((line) => JSON.parse(line) as GameEvent)
      let i = 0
      timer = window.setInterval(() => {
        // Roughly real time: ~40 deltas per tick, structural events one by one.
        const batch: GameEvent[] = []
        while (i < events.length && batch.length < 40) {
          batch.push(events[i++])
          if (batch.at(-1)!.type !== "delta") break
        }
        window.__pushEvents?.(batch)
        if (i >= events.length) window.clearInterval(timer)
      }, 30)
      return { game_id: "replay" }
    },
    stop: async () => window.clearInterval(timer),
    submit: async () => ({ error: "replay mode" }),
    trace_url: async () => null,
    history: async () => ({ games: [] }),
    load_game: async () => ({ error: "replay mode" }),
    open_url: async () => ({ error: "replay mode" }),
  }
}
