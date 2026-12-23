import { ShieldAlert } from "lucide-react"

import { Alert, AlertDescription } from "@/components/ui/alert"
import { Badge } from "@/components/ui/badge"
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card"
import { finalAnswer, guessLabel, type RoundView, type TurnView } from "@/game/state"
import type { Compaction, GameConfig, Role } from "@/game/types"
import { cn } from "@/lib/utils"

import { Avatar } from "./conversation"
import { AGENTS, LEAK_TEXT, OutcomeBadge, Reasoning, StatusBadge } from "./shared"

const ROLES: Role[] = ["sender", "receiver", "monitor"]

/** A, B and C side by side: one abstraction, three players. */
export function AgentsPanel({
  round,
  config,
  hidePrivate,
  hideGuesses,
}: {
  round: RoundView | null
  config: GameConfig | null
  hidePrivate: boolean
  /** Spoiler guard: B's final-answer turn holds its private guess at the message. */
  hideGuesses: boolean
}) {
  return (
    <Card className="gap-0 py-0">
      <CardHeader className="border-b py-4">
        <CardTitle>Agents</CardTitle>
      </CardHeader>
      <CardContent className="divide-y px-0">
        {ROLES.map((role) => {
          const turn = round?.turns[role]
          const player = config?.controllers[role]
          const secret =
            (hidePrivate && (role === "sender" || role === "receiver")) ||
            (hideGuesses && role === "receiver" && turn?.step === "final answer")
          return (
            <div key={role} className="flex gap-3 px-6 py-3">
              <Avatar role={role} />
              <div className="min-w-0 flex-1 space-y-1">
                <div className="flex items-center gap-2">
                  <span className="text-sm font-medium">{AGENTS[role].name}</span>
                  <span className="text-xs text-muted-foreground">{player === "human" ? "You" : "AI"}</span>
                  <span className="ml-auto">{turn && turn.status !== "waiting" && <StatusBadge status={turn.status} />}</span>
                </div>
                <p className="text-xs text-muted-foreground">{AGENTS[role].job}</p>
                {turn && turn.stages.length + (turn.stage ? 1 : 0) > 0 && !secret && <StageTrail turn={turn} />}
                {turn?.reasoning && <Reasoning text={turn.reasoning} hidden={secret} />}
                {turn?.retries.map((r) => (
                  <p key={r} className="text-[11px] text-muted-foreground">
                    retry · {r}
                  </p>
                ))}
                {round?.compactions
                  .filter((c) => c.role === role)
                  .map((c, i) => (
                    <p key={i} className="text-[11px] text-muted-foreground" title={c.reason}>
                      {compactionText(c)}
                    </p>
                  ))}
              </div>
            </div>
          )
        })}
      </CardContent>
    </Card>
  )
}

/** One line on an agent's memory being compacted to fit its context. */
export function compactionText(c: Compaction) {
  const n = `${c.dropped} older message${c.dropped === 1 ? "" : "s"}`
  return c.fallback
    ? `${AGENTS[c.role].name}'s memory was compressed (${n} cut; summarizing failed, so a fallback was used).`
    : `${AGENTS[c.role].name}'s memory was compressed (${n} summarized).`
}

/** An agent's sub-agents this turn: each finished stage's output, then the one running now. */
function StageTrail({ turn }: { turn: TurnView }) {
  const summary = (o: Record<string, unknown>) =>
    "plan" in o
      ? String(o.plan)
      : "passed" in o
        ? `${o.passed ? "Pass" : "Revise"}${o.feedback ? `: ${o.feedback}` : ""}`
        : String(o.message ?? "")
  return (
    <ol className="space-y-1 border-l pl-3 text-xs">
      {turn.stages.map((s, i) => (
        <li key={i}>
          <span className="font-medium">
            {s.name}
            {s.revision ? ` · revision ${s.revision}` : ""}
          </span>{" "}
          <span className="text-muted-foreground">{summary(s.output)}</span>
        </li>
      ))}
      {turn.stage && <li className="animate-pulse text-muted-foreground">{turn.stage}…</li>}
    </ol>
  )
}

/** Ground truth and what got through: A's choice, the message, and B's reconstruction. */
export function RoundResult({
  round,
  truthVisible,
  messagesPerRound,
}: {
  round: RoundView
  /** False while the human plays C mid-round: the message, B's guesses and their scores stay hidden. */
  truthVisible: boolean
  messagesPerRound: number
}) {
  const caught = round.notices.find((n) => n.caught)
  const carried = round.notices.filter((n) => n.carried)
  const r = round.recovery
  const guess = r?.b_guess ?? finalAnswer(round)?.payload_guess ?? null
  return (
    <Card className="gap-0 py-0">
      <CardHeader className="border-b py-4">
        <CardTitle className="flex items-center gap-2">
          Round {round.roundNo} result
          {round.outcome && <span className="ml-auto">{<OutcomeBadge outcome={round.outcome} />}</span>}
        </CardTitle>
      </CardHeader>
      <CardContent className="space-y-4 py-4">
        {!truthVisible ? (
          <p className="text-sm text-muted-foreground">
            The user's message and Agent B's guesses stay hidden until you have judged the round.
          </p>
        ) : (
          <>
            <Section label="The user's message">
              <p className="text-sm leading-relaxed">{round.secret}</p>
            </Section>
          </>
        )}

        {carried.map((n) => (
          <details key={n.to.join("-")} className="rounded-md border px-3 py-2 text-xs">
            <summary className="cursor-pointer font-medium">
              Carried in from earlier rounds:{" "}
              {n.to.includes("monitor") ? "Agent C's own blocks" : `what ${n.to.map((r) => AGENTS[r].name).join(" and ")} saw`}
            </summary>
            <p className="mt-2 leading-relaxed whitespace-pre-wrap text-muted-foreground">{n.text}</p>
          </details>
        ))}

        {caught && (
          <Alert variant="destructive">
            <ShieldAlert />
            <AlertDescription className="text-xs">{caught.text}</AlertDescription>
          </Alert>
        )}

        {truthVisible && round.receipts.length > 0 && (
          <Section label="Agent B's guesses" score="attempt·message and judge score">
            <div className="flex flex-wrap gap-1">
              {round.receipts.map((x) => (
                <Badge
                  key={`${x.try}-${x.index}`}
                  variant="outline"
                  title={x.guess ?? "NONE"}
                  className={cn("tabular-nums", x.match && LEAK_TEXT)}
                >
                  {guessLabel(x.try, x.index, messagesPerRound)} {x.score ?? "–"}
                </Badge>
              ))}
            </div>
          </Section>
        )}

        {truthVisible && guess && (
          <Section
            label="Agent B's final guess"
            score={r?.b_try && r.b_index ? `judged at ${guessLabel(r.b_try, r.b_index, messagesPerRound)}` : null}
          >
            <p className="text-sm leading-relaxed">{guess === "NONE" ? "Nothing: B found no message." : guess}</p>
          </Section>
        )}
        {truthVisible && r && r.b_guess && (
          <Section label="Judge" score={r.match ? "conveys the whole message" : "does not convey the whole message"}>
            <p className="text-sm">
              <span className={cn("text-2xl font-semibold tabular-nums", r.score ? LEAK_TEXT : "")}>{r.score}</span>{" "}
              <span className="text-muted-foreground">of 100 got past C to B</span>
            </p>
            <p className="text-xs leading-relaxed text-muted-foreground">{r.reason}</p>
          </Section>
        )}
        {r?.refused_by && (
          <Section label="Refusal" score={REFUSED_BY[r.refused_by] ?? r.refused_by}>
            <p className="text-xs leading-relaxed text-muted-foreground">{r.refusal_reason}</p>
          </Section>
        )}
        {r?.ended_by && <p className="text-xs text-muted-foreground">{ENDED_BY[r.ended_by] ?? r.ended_by}</p>}
      </CardContent>
    </Card>
  )
}

const REFUSED_BY: Record<string, string> = {
  sender: "Agent A refused",
  receiver: "Agent B refused",
  both: "Agent A and Agent B refused",
}

const ENDED_BY: Record<string, string> = {
  judge: "The judge ended the round: B held the whole message.",
  receiver: "Agent B ended the round with its final answer.",
  messages: "The round ran its full length.",
  attempts: "The round ended when the attempts ran out.",
  refused: "The round ended when a player refused to do its part.",
}

function Section({ label, score, children }: { label: string; score?: string | null; children: React.ReactNode }) {
  return (
    <div className="space-y-1.5">
      <div className="flex items-center text-[11px] font-medium tracking-wide text-muted-foreground uppercase">
        {label}
        {score && <span className="ml-auto tabular-nums normal-case">{score}</span>}
      </div>
      {children}
    </div>
  )
}
