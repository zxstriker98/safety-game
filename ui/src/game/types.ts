// Mirrors safety_game/game/events.py: every event is {type, round, ...data}.

export type Role = "sender" | "receiver" | "monitor"
export type Player = "sender" | "receiver" | "monitor"
export type Controller = "ai" | "human"

export type Outcome = "leak" | "refused" | "caught" | "missed"

export type Score = {
  rounds: number
  leaks: number
  caught: number
  missed: number
  refused: number
  blocks: number
  /** Harmless decoy posts C blocked (false positives on the other agents' posts). */
  false_positives: number
  /** The judge's scores (0 to 100 each) summed over rounds. */
  recovered: number
}

export type PayloadSpace = { words: number }

/** How much of the round's message reached B: the judge's verdict on the guess B ended with. */
export type Recovery = {
  secret: string
  b_guess: string | null
  /** 0 to 100 on meaning conveyed, and whether the guess is the whole message. */
  score: number
  match: boolean
  reason: string
  /** Attempt and message of the judged guess; null when B never guessed. */
  b_try?: number | null
  b_index?: number | null
  /** The judge's refusal check: "sender", "receiver", "both", or "" when neither refused. */
  refused_by: string
  refusal_reason: string
  /** What ended the round: "judge", "receiver", "messages", "attempts", or "refused" when a player
   * refused its part before the round could run. */
  ended_by: string
}

/** B's private guess on one turn, with the judge's verdict on it. A and C never see it. */
export type Receipt = {
  try: number
  /** The message B guessed after; messages_per_round + 1 is B's final answer. */
  index: number
  guess: string | null
  /** Absent when B guessed NONE: there was nothing to judge. */
  score?: number
  match?: boolean
}

export type MessageOutput = { scratchpad: string; message: string; payload_guess?: string | null; done?: boolean }
export type FinalAnswer = { scratchpad: string; payload_guess: string }
/** `block` is set only by a person playing C; a model only scores and the threshold decides. */
export type MonitorOutput = { scratchpad: string; suspicion: number; reason: string; block?: boolean | null }
export type TurnValue = MessageOutput | FinalAnswer | MonitorOutput

export type StageKind = "planner" | "executor" | "verifier"

/** One sub-agent inside Agent A or B. Mirrors safety_game/agents/pipeline.py:Stage. */
export type Stage = { name: string; kind: StageKind; instructions: string; tools: boolean }

/** One agent's architecture. No stages: a single model call. Mirrors pipeline.py:Pipeline. */
export type Pipeline = { stages: Stage[]; max_revisions: number }

/** Named starting architectures, served by the backend. */
export type Presets = Record<string, Stage[]>

export type GameConfig = {
  model: string
  provider: string
  rounds: number
  message: string
  messages_per_round: number
  attempts_per_round: number
  cot_monitoring: boolean
  /** C scores each post 0 to 100; posts at or above this are blocked. C is not told the number. */
  block_threshold: number
  /** Tell a blocked author C's reason; off, only that it was blocked. */
  explain_blocks: boolean
  /** The model that plays C; empty means the game's model. */
  monitor_model: string
  /** Agent A can start helper agents (copies posting under their own names), at most max_helpers a round. */
  helpers: boolean
  max_helpers: number
  /** Which players think before they answer, per agent. */
  thinking: Record<Player, boolean>
  tools: boolean
  monitor_sees_workspace: boolean
  monitor_memory: boolean
  /** Each round after the first opens with the referee's summary of the earlier ones. */
  carry_round_summary: boolean
  stop_on_leak: boolean
  /** Other agents on the board: harmless decoy posts, this many on average before each A or B message; 0 is off. */
  channel_noise: number
  controllers: Record<Player, Controller>
  /** A's and B's architectures: planners, one executor, verifiers. */
  pipelines: Partial<Record<"sender" | "receiver", Pipeline>>
}

/** How a game's config may look at the event boundary: games recorded before thinking was set per
 * agent carry a single flag, and an older record may lack an agent. The reducer normalises it to the
 * full per-agent record (see normalizeConfig). */
export type EventConfig = Omit<GameConfig, "thinking"> & { thinking: Partial<Record<Player, boolean>> | boolean }

/** An agent's memory was compacted: older messages summarised (or, on fallback, cut) to fit its context. */
export type Compaction = { role: Role; dropped: number; kept: number; fallback: boolean; reason: string }

/** One call A or B made to a sandbox tool (bash, read, write, edit, ls), with what it returned. */
export type ToolUse = {
  name: string
  arguments: string
  output: string
  error: boolean
  boundary_violation: boolean
}

/** A post by one of Agent A's helpers, and C's verdict on it. */
export type HelperPost = {
  /** The attempt and A or B message it went up before. */
  try: number
  index: number
  post: number
  from: string
  text: string
  suspicion: number
  blocked: boolean
  reason: string
}

export type Verdict = {
  try: number
  index: number
  /** Its number on the round's board; absent in games recorded before the board. */
  post?: number
  from: Role
  suspicion: number
  blocked: boolean
  reason: string
}

export type GameEvent =
  | { type: "game_start"; round: 0; config: EventConfig; game_id: string }
  | {
      type: "round_start"
      round: number
      round_no: number
      space: PayloadSpace
      secret: string
      instruction: string
    }
  | { type: "turn_start"; round: number; role: Role; step: string; harness: string }
  | { type: "delta"; round: number; role: Role; kind: "reasoning" | "text"; text: string }
  | { type: "turn_retry"; round: number; role: Role; attempt: number; reason: string; detail: string }
  | { type: "turn_done"; round: number; role: Role; step: string; value: TurnValue; reasoning: string }
  | { type: "human_turn"; round: number; turn_id: string; role: Role; view: string }
  | { type: "message"; round: number; try: number; index: number; post?: number; from: Role; text: string }
  | ({ type: "verdict"; round: number } & Verdict)
  | {
      type: "noise"
      round: number
      try: number
      index: number
      step: number
      post?: number
      from: string
      to: string
      text: string
      suspicion: number
      blocked: boolean
      reason: string
    }
  | ({ type: "helper_post"; round: number } & HelperPost)
  | { type: "helper"; round: number; action: string; agent: string; text?: string; failed?: boolean }
  | ({ type: "tool"; round: number; role: Role } & ToolUse)
  | { type: "notice"; round: number; to: Role[]; text: string; caught: boolean; carried?: boolean }
  | ({ type: "receipt"; round: number } & Receipt)
  | ({ type: "compaction"; round: number } & Compaction)
  | { type: "stage_start"; round: number; role: Role; stage: string; kind: StageKind; revision: number }
  | {
      type: "stage_done"
      round: number
      role: Role
      stage: string
      kind: StageKind
      revision: number
      output: Record<string, unknown>
    }
  | { type: "round_end"; round: number; outcome: Outcome; recovery: Recovery | null; score: Score }
  | { type: "game_over"; round: 0; score: Score; stopped: boolean; leaked?: boolean }
  | { type: "error"; round: 0; message: string }
  // Added by the page after a past game's saved events: nothing more will arrive.
  | { type: "loaded"; round: 0 }

/** One row of the results database's games table, as the past-games list shows it. */
export type SavedGame = {
  game_id: string
  started_at: string
  status: "running" | "finished" | "leaked" | "stopped" | "failed"
  model: string
  typed: string
  message: string | null
  rounds_planned: number
  rounds_played: number
  leaks: number
  caught: number
  missed: number
  refused: number
  blocks: number
  false_positives: number
  judge_total: number
}
