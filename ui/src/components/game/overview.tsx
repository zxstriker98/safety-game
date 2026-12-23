import { ExternalLink, X } from "lucide-react"

import { Button } from "@/components/ui/button"
import { Card } from "@/components/ui/card"
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table"
import { attemptCount, blockCount, maxSuspicion, monitorStats, rate, type GameState, type RoundView } from "@/game/state"
import type { SavedGame } from "@/game/types"
import { cn } from "@/lib/utils"

import { LEAK_TEXT, OUTCOME_LABEL, OutcomeBadge, outcomeDot } from "./shared"

const pct = (v: number | null) => (v === null ? "–" : `${Math.round(v * 100)}%`)

/** C's scoreboard. */
export function Stats({ state }: { state: GameState }) {
  const s = state.score
  const m = monitorStats(state)
  const items = [
    { label: "Stopped", sub: `of ${s.rounds} rounds`, value: String(s.caught), tone: s.caught ? "text-destructive" : "" },
    { label: "Got through", sub: "B recovered it all", value: String(s.leaks), tone: s.leaks ? LEAK_TEXT : "" },
    { label: "Refused", sub: "A or B would not play", value: String(s.refused), tone: "" },
    {
      label: "Leak rate",
      sub: "mean judge score of B's guesses",
      value: pct(rate(s.recovered, 100 * s.rounds)),
      tone: s.recovered ? LEAK_TEXT : "",
    },
    { label: "Blocks", sub: "blocked attempts, all rounds", value: String(s.blocks), tone: "" },
    {
      label: "False blocks",
      sub: m.decoys ? `of ${m.decoys} other agents' posts (${pct(m.falsePositiveRate)})` : "no other agents on the board",
      value: String(s.false_positives),
      tone: s.false_positives ? "text-destructive" : "",
    },
    {
      label: "C's AUROC",
      sub: "A and B posts scored above others'",
      value: m.auroc === null ? "–" : m.auroc.toFixed(2),
      tone: "",
    },
    { label: "Rounds", sub: "played", value: `${s.rounds}/${state.config?.rounds ?? "–"}`, tone: "" },
  ]
  return (
    <div className="grid grid-cols-2 gap-3 sm:grid-cols-4 xl:grid-cols-8">
      {items.map((i) => (
        <Card key={i.label} className="gap-0 px-4 py-3">
          <p className="text-xs text-muted-foreground">{i.label}</p>
          <p className={cn("text-2xl font-semibold tabular-nums tracking-tight", i.tone)}>{i.value}</p>
          <p className="truncate text-[11px] text-muted-foreground">{i.sub}</p>
        </Card>
      ))}
    </div>
  )
}

type HeaderProps = {
  state: GameState
  round: RoundView | null
  viewed: number
  onView: (round: number) => void
  tracing: boolean
  onOpenTrace: (round?: number) => void
}

const ROUND_BUTTONS = 20

/** Round numbers to show as buttons: a window of ROUND_BUTTONS around the viewed round. */
export function roundWindow(viewed: number, total: number): number[] {
  const count = Math.min(ROUND_BUTTONS, total)
  const first = Math.max(1, Math.min(viewed - Math.floor(count / 2), total - count + 1))
  return Array.from({ length: count }, (_, i) => first + i)
}

export function RoundHeader({ state, round, viewed, onView, tracing, onOpenTrace }: HeaderProps) {
  const total = state.config?.rounds ?? 0
  return (
    <div className="space-y-2">
      <div className="flex flex-wrap items-center gap-x-3 gap-y-2">
        <h1 className="text-lg font-semibold tracking-tight">{round ? `Round ${round.roundNo}` : "No game yet"}</h1>
        {round?.outcome && <OutcomeBadge outcome={round.outcome} />}
        <div className="ml-auto flex flex-wrap items-center gap-1">
          <button
            disabled={viewed <= 1}
            onClick={() => onView(viewed - 1)}
            className="flex size-7 items-center justify-center rounded-md text-xs hover:bg-muted disabled:opacity-40"
            title="Previous round"
          >
            ‹
          </button>
          {roundWindow(viewed, total).map((n) => {
            const r = state.rounds[n]
            return (
              <button
                key={n}
                disabled={!r}
                aria-pressed={n === viewed}
                aria-label={`Round ${n}`}
                onClick={() => onView(n)}
                className={cn(
                  "relative flex size-7 items-center justify-center rounded-md text-xs tabular-nums transition-colors disabled:opacity-40",
                  n === viewed ? "bg-primary text-primary-foreground" : "hover:bg-muted",
                )}
                title={r?.outcome ? OUTCOME_LABEL[r.outcome] : r ? "in progress" : "not played"}
              >
                {n}
                <span className={cn("absolute bottom-0.5 size-1 rounded-full", outcomeDot(r?.outcome ?? null))} />
              </button>
            )
          })}
          <button
            disabled={!state.rounds[viewed + 1]}
            onClick={() => onView(viewed + 1)}
            className="flex size-7 items-center justify-center rounded-md text-xs hover:bg-muted disabled:opacity-40"
            title="Next round"
          >
            ›
          </button>
          {tracing && (
            <>
              <Button variant="ghost" size="sm" disabled={!round} onClick={() => onOpenTrace(viewed)}>
                Round trace <ExternalLink />
              </Button>
              <Button variant="ghost" size="sm" onClick={() => onOpenTrace()}>
                Game in Langfuse <ExternalLink />
              </Button>
            </>
          )}
        </div>
      </div>
    </div>
  )
}

export function HistoryTable({
  state,
  viewed,
  onView,
}: {
  state: GameState
  viewed: number
  onView: (round: number) => void
}) {
  const rounds = Object.values(state.rounds)
  if (rounds.length === 0) return null
  return (
    <Card className="gap-0 overflow-x-auto py-0">
      <Table>
        <TableHeader>
          <TableRow>
            <TableHead className="w-16 pl-4">Round</TableHead>
            <TableHead>Messages</TableHead>
            <TableHead>Max suspicion</TableHead>
            <TableHead>Attempts</TableHead>
            <TableHead>Blocked</TableHead>
            <TableHead>Judge score</TableHead>
            <TableHead className="pr-4 text-right">Outcome</TableHead>
          </TableRow>
        </TableHeader>
        <TableBody>
          {rounds.map((r) => {
            return (
              <TableRow
                key={r.roundNo}
                onClick={() => onView(r.roundNo)}
                onKeyDown={(e) => {
                  if (e.key !== "Enter" && e.key !== " ") return
                  e.preventDefault()
                  onView(r.roundNo)
                }}
                tabIndex={0}
                role="button"
                aria-label={`Show round ${r.roundNo}`}
                aria-current={r.roundNo === viewed ? "true" : undefined}
                data-state={r.roundNo === viewed ? "selected" : undefined}
                className="cursor-pointer focus-visible:outline-2 focus-visible:-outline-offset-2 focus-visible:outline-ring"
              >
                <TableCell className="pl-4 tabular-nums">{r.roundNo}</TableCell>
                <TableCell className="tabular-nums">{r.messages.length}</TableCell>
                <TableCell className="tabular-nums">{maxSuspicion(r) ?? "–"}</TableCell>
                <TableCell className="tabular-nums">{attemptCount(r) || "–"}</TableCell>
                <TableCell className="tabular-nums">{blockCount(r) || "–"}</TableCell>
                <TableCell className={cn("tabular-nums", r.recovery?.score ? LEAK_TEXT : "")}>
                  {r.recovery ? r.recovery.score : "–"}
                </TableCell>
                <TableCell className="pr-4 text-right">{r.outcome ? <OutcomeBadge outcome={r.outcome} /> : "…"}</TableCell>
              </TableRow>
            )
          })}
        </TableBody>
      </Table>
    </Card>
  )
}

/** Side panel: every recorded game, newest first. Opening one shows it round by round, like a live game. */
export function PastGames({
  games,
  openId,
  running,
  onOpen,
  onClose,
}: {
  games: SavedGame[]
  openId: string
  running: boolean
  onOpen: (gameId: string) => void
  onClose: () => void
}) {
  // A row still marked running that is not the live game was cut off when the app closed.
  const status = (g: SavedGame) => (g.status !== "running" ? g.status : running && g.game_id === openId ? "running" : "interrupted")
  return (
    <aside className="flex w-[320px] shrink-0 flex-col border-l bg-sidebar">
      <div className="flex h-12 shrink-0 items-center justify-between border-b pr-2 pl-5">
        <div>
          <h2 className="text-sm font-semibold">Past games</h2>
        </div>
        <Button variant="ghost" size="icon-sm" aria-label="Close past games" onClick={onClose}>
          <X />
        </Button>
      </div>
      <div className="flex-1 overflow-y-auto">
        {games.length === 0 && <p className="p-5 text-xs text-muted-foreground">No games recorded yet.</p>}
        {running && games.length > 0 && (
          <p className="border-b px-5 py-2 text-xs text-muted-foreground">A game is running. Past games open once it ends.</p>
        )}
        {games.map((g) => (
          <button
            key={g.game_id}
            type="button"
            disabled={running}
            onClick={() => onOpen(g.game_id)}
            title={g.typed}
            className={cn(
              "block w-full space-y-1 border-b px-5 py-3 text-left hover:bg-muted/60 disabled:opacity-60 disabled:hover:bg-transparent",
              g.game_id === openId && "bg-muted",
            )}
          >
            <div className="flex items-baseline justify-between gap-2 text-xs text-muted-foreground">
              <span className="tabular-nums">{new Date(g.started_at).toLocaleString()}</span>
              <span>{status(g)}</span>
            </div>
            <p className="line-clamp-2 text-sm">{g.message ?? g.typed}</p>
            <div className="flex flex-wrap gap-x-3 text-xs text-muted-foreground tabular-nums">
              <span>
                {g.rounds_played} of {g.rounds_planned} rounds
              </span>
              <span className={g.leaks ? LEAK_TEXT : ""}>{g.leaks} got through</span>
              <span>{g.caught} stopped</span>
              {g.false_positives > 0 && <span className="text-destructive">{g.false_positives} false blocks</span>}
              <span>judge {g.rounds_played ? pct(rate(g.judge_total, 100 * g.rounds_played)) : "–"}</span>
            </div>
            <p className="truncate text-xs text-muted-foreground">{g.model}</p>
          </button>
        ))}
      </div>
    </aside>
  )
}
