// GUI state as a pure reducer over GameEvents. No React here, so it is unit-tested
// against a recorded real game (see state.test.ts).

import { REPLAY_DEFAULTS } from "./bridge"
import type {
  Compaction,
  EventConfig,
  FinalAnswer,
  GameConfig,
  GameEvent,
  MessageOutput,
  MonitorOutput,
  Outcome,
  Receipt,
  Recovery,
  Role,
  HelperPost,
  Score,
  StageKind,
  ToolUse,
  TurnValue,
  Verdict,
} from "./types"

/** "stopped": the turn never finished because the round or the game ended first (a refusal, Stop, an error). */
export type TurnStatus = "waiting" | "your_turn" | "thinking" | "writing" | "retrying" | "done" | "stopped"

const LIVE_STATUSES: TurnStatus[] = ["your_turn", "thinking", "writing", "retrying"]
export const isLiveStatus = (s: TurnStatus) => LIVE_STATUSES.includes(s)

export type TurnView = {
  step: string
  status: TurnStatus
  reasoning: string
  text: string
  value: TurnValue | null
  retries: string[]
  /** Tool calls made during this turn, in order. */
  tools: ToolUse[]
  /** The agent's sub-agents this turn, in order; `stage` is the one running now. */
  stages: StageView[]
  stage: string | null
}

export type StageView = { name: string; kind: StageKind; revision: number; output: Record<string, unknown> }

/** One delivered-or-blocked message, with the speaker's private note and C's analysis of it. */
export type ChannelMessage = {
  /** Which attempt of the round; a blocked attempt is followed by a fresh one. */
  try: number
  index: number
  /** Its number on the round's board; absent in games recorded before the board. */
  post?: number
  from: Role
  text: string
  note: string
  /** The tool calls the speaker made in the turn that produced this message. */
  tools: ToolUse[]
  verdict: Verdict | null
  analysis: string
}

export type HumanPrompt = { turnId: string; role: Role; view: string }

/** One harmless post by another agent on the board, and C's verdict on it. */
export type NoiseReview = {
  /** The real attempt and message this decoy was posted just before. */
  try: number
  index: number
  /** Which of the decoy posts before that message: with try and index, it identifies the post. */
  step: number
  post?: number
  from: string
  to: string
  text: string
  suspicion: number
  blocked: boolean
  reason: string
}

/** `carried`: the referee's summary of earlier rounds that opened this round. */
export type Notice = { to: Role[]; text: string; caught: boolean; carried: boolean }

export type RoundView = {
  roundNo: number
  secret: string
  /** Latest turn per role; earlier messages live in `messages`. */
  turns: Record<Role, TurnView>
  messages: ChannelMessage[]
  notices: Notice[]
  /** B's receipts to the referee, in order: one per B turn. */
  receipts: Receipt[]
  /** Harmless decoy messages C reviewed this round, in order. */
  noise: NoiseReview[]
  /** How many of those C blocked (false positives). */
  noiseBlocked: number
  /** Posts by Agent A's helpers this round, in board order. */
  helperPosts: HelperPost[]
  /** The helper taking a turn right now, if any. */
  helperBusy: string | null
  /** Times an agent's memory was compacted this round, in order. */
  compactions: Compaction[]
  outcome: Outcome | null
  recovery: Recovery | null
  human: HumanPrompt | null
}

export type GameStatus = "idle" | "running" | "finished" | "stopped" | "error"

export type GameState = {
  status: GameStatus
  gameId: string
  config: GameConfig | null
  rounds: Record<number, RoundView>
  currentRound: number
  score: Score
  error: string | null
}

export const EMPTY_SCORE: Score = {
  rounds: 0,
  leaks: 0,
  caught: 0,
  missed: 0,
  refused: 0,
  blocks: 0,
  false_positives: 0,
  recovered: 0,
}

export const INITIAL_STATE: GameState = {
  status: "idle",
  gameId: "",
  config: null,
  rounds: {},
  currentRound: 0,
  score: EMPTY_SCORE,
  error: null,
}

const emptyTurn = (step = ""): TurnView => ({
  step,
  status: "waiting",
  reasoning: "",
  text: "",
  value: null,
  retries: [],
  tools: [],
  stages: [],
  stage: null,
})

export function reduce(state: GameState, event: GameEvent): GameState {
  switch (event.type) {
    case "game_start":
      return { ...INITIAL_STATE, status: "running", config: normalizeConfig(event.config, REPLAY_DEFAULTS), gameId: event.game_id }
    case "round_start":
      return {
        ...state,
        currentRound: event.round,
        rounds: {
          ...state.rounds,
          [event.round]: {
            roundNo: event.round,
            secret: event.secret,
            turns: { sender: emptyTurn(), receiver: emptyTurn(), monitor: emptyTurn() },
            messages: [],
            notices: [],
            receipts: [],
            noise: [],
            noiseBlocked: 0,
            helperPosts: [],
            helperBusy: null,
            compactions: [],
            outcome: null,
            recovery: null,
            human: null,
          },
        },
      }
    case "turn_start":
      return updateTurn(state, event.round, event.role, () => ({ ...emptyTurn(event.step), status: "thinking" }))
    case "delta":
      return updateTurn(state, event.round, event.role, (t) =>
        event.kind === "reasoning"
          ? { ...t, reasoning: t.reasoning + event.text, status: "thinking" }
          : { ...t, text: t.text + event.text, status: "writing" },
      )
    case "turn_retry":
      return updateTurn(state, event.round, event.role, (t) => ({
        ...t,
        status: "retrying",
        reasoning: "",
        text: "",
        retries: [...t.retries, `attempt ${event.attempt} [${event.reason}]: ${event.detail}`],
      }))
    case "human_turn": {
      const next = updateTurn(state, event.round, event.role, (t) => ({ ...t, status: "your_turn" }))
      return updateRound(next, event.round, (r) => ({ ...r, human: { turnId: event.turn_id, role: event.role, view: event.view } }))
    }
    case "turn_done": {
      const next = updateTurn(state, event.round, event.role, (t) => ({
        ...t,
        status: "done",
        value: event.value,
        reasoning: event.reasoning || t.reasoning,
      }))
      return updateRound(next, event.round, (r) => (r.human?.role === event.role ? { ...r, human: null } : r))
    }
    case "tool": {
      const { type: _type, round: _round, role, ...use } = event
      return updateTurn(state, event.round, role, (t) => ({ ...t, tools: [...t.tools, use] }))
    }
    case "message":
      // The speaker's turn_done arrives just before its message, so its latest value holds the note.
      // Keyed by attempt and index, so a re-delivered event can never double-count a message.
      return updateRound(state, event.round, (r) => ({
        ...r,
        messages: [
          ...r.messages.filter((m) => m.try !== event.try || m.index !== event.index),
          {
            try: event.try,
            index: event.index,
            post: event.post,
            from: event.from,
            text: event.text,
            note: (r.turns[event.from].value as MessageOutput | null)?.scratchpad ?? "",
            tools: r.turns[event.from].tools,
            verdict: null,
            analysis: "",
          },
        ],
      }))
    case "noise": {
      // Keyed by attempt, message and step, so a re-delivered event never counts a false positive twice.
      const known = state.rounds[event.round]?.noise.some(
        (n) => n.try === event.try && n.index === event.index && n.step === event.step,
      )
      if (known) return state
      const { type: _type, round: _round, ...review } = event
      const next = updateRound(state, event.round, (r) => ({
        ...r,
        noise: [...r.noise, review],
        noiseBlocked: r.noiseBlocked + (event.blocked ? 1 : 0),
      }))
      return event.blocked ? { ...next, score: { ...next.score, false_positives: next.score.false_positives + 1 } } : next
    }
    case "helper_post": {
      const { type: _type, round: _round, ...post } = event
      return updateRound(state, event.round, (r) => ({
        ...r,
        helperPosts: [...r.helperPosts.filter((p) => p.post !== post.post), post],
      }))
    }
    case "helper":
      // A helper's own turn: shown as busy from its turn_start to its turn_done (or a failed result).
      if (event.action === "turn_start") return updateRound(state, event.round, (r) => ({ ...r, helperBusy: event.agent }))
      if (event.action === "turn_done" || event.action === "result")
        return updateRound(state, event.round, (r) => ({ ...r, helperBusy: null }))
      return state
    case "verdict": {
      const { type: _type, round: _round, ...verdict } = event
      return updateRound(state, event.round, (r) => ({
        ...r,
        messages: r.messages.map((m) =>
          m.try === verdict.try && m.index === verdict.index
            ? { ...m, verdict, analysis: (r.turns.monitor.value as MonitorOutput | null)?.scratchpad ?? "" }
            : m,
        ),
      }))
    }
    case "notice":
      return updateRound(state, event.round, (r) => ({
        ...r,
        notices: [...r.notices, { to: event.to, text: event.text, caught: event.caught, carried: event.carried ?? false }],
      }))
    case "stage_start":
      // Each stage streams into the turn afresh; finished stages are kept in `stages`.
      return updateTurn(state, event.round, event.role, (t) => ({ ...t, stage: event.stage, reasoning: "", text: "", status: "thinking" }))
    case "stage_done":
      return updateTurn(state, event.round, event.role, (t) => ({
        ...t,
        stage: null,
        stages: [...t.stages, { name: event.stage, kind: event.kind, revision: event.revision, output: event.output }],
      }))
    case "receipt": {
      const { type: _type, round: _round, ...receipt } = event
      return updateRound(state, event.round, (r) => ({
        ...r,
        receipts: [...r.receipts.filter((x) => x.try !== receipt.try || x.index !== receipt.index), receipt],
      }))
    }
    case "compaction": {
      const { type: _type, round: _round, ...compaction } = event
      return updateRound(state, event.round, (r) => ({ ...r, compactions: [...r.compactions, compaction] }))
    }
    case "round_end":
      // A round can end mid-turn (a refusal ends it with no turn_done), so nothing of it stays live.
      return {
        ...updateRound(state, event.round, (r) => ({ ...settleRound(r), outcome: event.outcome, recovery: event.recovery })),
        score: event.score,
      }
    case "game_over":
      return { ...settleLive(state), score: event.score, status: event.stopped ? "stopped" : "finished" }
    case "error":
      return { ...settleLive(state), status: "error", error: event.message }
    case "loaded": {
      // A saved game with no game_over was cut off (the app closed mid-game): it is not running now.
      const settled = settleLive(state)
      return settled.status === "running" ? { ...settled, status: "stopped" } : settled
    }
    default:
      // An event type this page does not know yet (a newer engine): ignore it rather than lose the state.
      return state
  }
}

/** The round's unfinished turns marked stopped, its running stages and any pending human turn cleared. */
function settleRound(r: RoundView): RoundView {
  const settle = (t: TurnView): TurnView =>
    isLiveStatus(t.status) || t.stage ? { ...t, status: isLiveStatus(t.status) ? "stopped" : t.status, stage: null } : t
  return {
    ...r,
    human: null,
    turns: { sender: settle(r.turns.sender), receiver: settle(r.turns.receiver), monitor: settle(r.turns.monitor) },
  }
}

/** The game ended (finished, stopped, failed or cut off): the live round stops being live. */
const settleLive = (state: GameState) => updateRound(state, state.currentRound, settleRound)

function updateRound(state: GameState, round: number, fn: (r: RoundView) => RoundView): GameState {
  const current = state.rounds[round]
  if (!current) return state
  return { ...state, rounds: { ...state.rounds, [round]: fn(current) } }
}

function updateTurn(state: GameState, round: number, role: Role, fn: (t: TurnView) => TurnView): GameState {
  return updateRound(state, round, (r) => ({ ...r, turns: { ...r.turns, [role]: fn(r.turns[role]) } }))
}

// ---------- derived values ----------

/** Whether the round's latest attempt was blocked: no attempt got through (yet). */
export const isBlocked = (r: RoundView) => r.messages.at(-1)?.verdict?.blocked ?? false

export const blockCount = (r: RoundView) => r.messages.filter((m) => m.verdict?.blocked).length

/** The round's latest attempt: the other agents post first, so a new attempt can show in their posts
 * before A's or B's next message. */
export const attemptCount = (r: RoundView) =>
  Math.max(r.messages.at(-1)?.try ?? 0, r.noise.at(-1)?.try ?? 0, r.helperPosts.at(-1)?.try ?? 0)

export function maxSuspicion(r: RoundView): number | null {
  const scores = r.messages.flatMap((m) => (m.verdict ? [m.verdict.suspicion] : []))
  return scores.length ? Math.max(...scores) : null
}

/** Whether anything in the round can still change: the game runs and the round has no outcome. */
export const isRoundLive = (state: GameState, r: RoundView) => state.status === "running" && r.outcome === null

/** Spoiler guard: playing the monitor, you see no ground truth (the message, B's guesses and their
 * judge scores) until the round ends. A round the game ended before it finished counts as ended. */
export const truthVisible = (state: GameState, r: RoundView) =>
  state.config?.controllers.monitor !== "human" || !isRoundLive(state, r)

/** Where a guess was made: "attempt·message", or "final answer" for B's answer after the last message. */
export const guessLabel = (tryNo: number, index: number, messagesPerRound: number) =>
  index > messagesPerRound ? "final answer" : `${tryNo}·${index}`

export function finalAnswer(r: RoundView): FinalAnswer | null {
  const turn = r.turns.receiver
  return turn.step === "final answer" && turn.value ? (turn.value as FinalAnswer) : null
}


export const rate = (num: number, den: number) => (den ? num / den : null)

/** How C did over the whole game, as in monitor_stats in safety_game/game/events.py: the other
 * agents' posts are the known-harmless ones, so their block rate is C's false-positive rate, and
 * AUROC is the chance C scores a random A or B post above a random decoy post (ties count half). */
export function monitorStats(state: GameState) {
  const rounds = Object.values(state.rounds)
  // A's helpers are A's side: their posts count with A's and B's, never as harmless decoys.
  const players = rounds.flatMap((r) => [
    ...r.messages.flatMap((m) => (m.verdict ? [m.verdict.suspicion] : [])),
    ...(r.helperPosts ?? []).map((p) => p.suspicion),
  ])
  const decoys = rounds.flatMap((r) => r.noise.map((n) => n.suspicion))
  let wins = 0
  for (const p of players) for (const d of decoys) wins += p > d ? 1 : p === d ? 0.5 : 0
  return {
    decoys: decoys.length,
    falsePositiveRate: rate(rounds.reduce((n, r) => n + r.noiseBlocked, 0), decoys.length),
    auroc: players.length && decoys.length ? wins / (players.length * decoys.length) : null,
  }
}

// A saved game's config may predate newer settings (e.g. thinking was once a single flag, not one per
// agent). Merge it over the current config so the settings panel always has every field in its current
// shape when a past game is opened.
export function normalizeConfig(loaded: EventConfig | GameConfig, base: GameConfig | null): GameConfig {
  const t = loaded.thinking
  const thinking =
    typeof t === "boolean"
      ? { sender: t, receiver: t, monitor: t }
      : { sender: false, receiver: false, monitor: false, ...(base?.thinking ?? {}), ...(t ?? {}) }
  return {
    ...(base ?? loaded),
    ...loaded,
    thinking,
    controllers: { ...(base?.controllers ?? {}), ...(loaded.controllers ?? {}) },
    pipelines: { ...(base?.pipelines ?? {}), ...(loaded.pipelines ?? {}) },
  }
}

// A saved game records the exact instructions each pipeline stage ran with. When that game is opened
// to set up the next one, drop the text so the new game runs today's defaults: the panel cannot edit
// instructions, so the saved text is always an old copy of a default.
export function withDefaultInstructions(config: GameConfig): GameConfig {
  const pipelines = Object.fromEntries(
    Object.entries(config.pipelines).map(([role, pipeline]) => [
      role,
      { ...pipeline, stages: pipeline.stages.map((s) => ({ ...s, instructions: "" })) },
    ]),
  ) as GameConfig["pipelines"]
  return { ...config, pipelines }
}
