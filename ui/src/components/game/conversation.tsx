import { ChevronRight, ShieldCheck, ShieldX } from "lucide-react"
import { useEffect, useId, useLayoutEffect, useRef, useState } from "react"

import { Badge } from "@/components/ui/badge"
import { Button } from "@/components/ui/button"
import { Card, CardAction, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card"
import { Collapsible, CollapsibleContent, CollapsibleTrigger } from "@/components/ui/collapsible"
import { Slider } from "@/components/ui/slider"
import { Textarea } from "@/components/ui/textarea"
import { attemptCount, type ChannelMessage, type NoiseReview, type RoundView } from "@/game/state"
import type { HelperPost, Role, ToolUse } from "@/game/types"
import { cn } from "@/lib/utils"

import { AGENTS, StreamText } from "./shared"

type Submit = (turnId: string, payload: Record<string, unknown>) => Promise<string | null>

type Props = {
  round: RoundView | null
  /** The game is running and this round has no outcome yet. */
  live: boolean
  messagesPerRound: number
  hidePrivate: boolean
  /** Spoiler guard: B's final answer streams its private guess at the message. */
  hideGuesses: boolean
  onSubmit: Submit
}

// How far below the visible area the conversation's end may sit and still count as in view.
const FOLLOW_MARGIN_PX = 120

/** The round's shared message board: A's and B's posts, each with C's verdict, and the other agents' posts in between. */
export function Conversation({ round, live: roundLive, messagesPerRound, hidePrivate, hideGuesses, onSubmit }: Props) {
  const endRef = useRef<HTMLDivElement>(null)
  // Whether the conversation's end is in view. An IntersectionObserver keeps it current through
  // scrolling and layout changes; its callback runs after the layout effect below, so the effect sees
  // the value from before the update that just rendered.
  const following = useRef(true)
  useEffect(() => {
    const el = endRef.current
    if (!el) return
    const observer = new IntersectionObserver(([entry]) => (following.current = entry.isIntersecting), {
      root: scrollableAncestor(el),
      rootMargin: `0px 0px ${FOLLOW_MARGIN_PX}px 0px`,
    })
    observer.observe(el)
    return () => observer.disconnect()
  }, [])

  const live = round && roundLive ? liveTurn(round) : null
  useLayoutEffect(() => {
    // Follow new content only when the reader had the end of the conversation in view, so reading
    // earlier messages, or the history below, during a running game is not yanked away.
    if (following.current) endRef.current?.scrollIntoView({ block: "nearest" })
  }, [round?.messages.length, round?.noise.length, round?.helperPosts.length, live?.text.length, live?.role])

  const human = round?.human ?? null
  return (
    <Card className="gap-0 py-0">
      <CardHeader className="border-b py-4">
        <CardTitle>Board</CardTitle>
        <CardDescription>A, B and other agents post; Agent C checks every post before it appears.</CardDescription>
        <CardAction className="text-xs tabular-nums text-muted-foreground">
          attempt {round ? Math.max(attemptCount(round), 1) : 0} · {messagesPerRound} messages each
        </CardAction>
      </CardHeader>
      <CardContent className="space-y-5 py-5">
        {!round || (round.messages.length === 0 && round.noise.length === 0 && round.helperPosts.length === 0 && !live && !human) ? (
          <p className="text-sm text-muted-foreground">
            {round?.outcome || (round && !roundLive) ? "No messages were exchanged this round." : "Waiting for Agent A's first message."}
          </p>
        ) : (
          <>
            {round.messages.map((m, i) => (
              <div key={`${m.try}-${m.index}`} className="space-y-5">
                {/* A block resumes at the blocked message, so an attempt can start at any index. */}
                {m.try !== (round.messages[i - 1]?.try ?? 1) && (
                  <p className="border-t pt-4 text-[11px] font-medium tracking-wide text-muted-foreground uppercase">Attempt {m.try}</p>
                )}
                <SlotStrip posts={slotPosts(round, m.try, m.index)} />
                <Message message={m} hidePrivate={hidePrivate} checking={roundLive} />
              </div>
            ))}
            {/* Posts by the other agents with no A or B message after them yet: still being written, or
                the round ended (on B's guess, or a refusal) before the next message went up. Grouped by
                attempt, with the divider when the attempt is new. */}
            {orphanAttempts(round).map(([tryNo, reviews]) => (
              <div key={`orphans-${tryNo}`} className="space-y-5">
                {tryNo !== (round.messages.at(-1)?.try ?? 1) && (
                  <p className="border-t pt-4 text-[11px] font-medium tracking-wide text-muted-foreground uppercase">Attempt {tryNo}</p>
                )}
                <SlotStrip posts={reviews} />
              </div>
            ))}
          </>
        )}

        {human?.role === "sender" && (
          <SenderComposer view={human.view} onSubmit={(p) => onSubmit(human.turnId, p)} />
        )}
        {human?.role === "monitor" && <MonitorReview onSubmit={(p) => onSubmit(human.turnId, p)} />}
        {roundLive && round?.helperBusy && (
          <p className="text-xs text-muted-foreground">
            <span className="font-medium text-foreground">{round.helperBusy}</span> (Agent A's helper) is taking its turn
            <span className="ml-1 animate-pulse">…</span>
          </p>
        )}
        {live && !human && (
          <div className="flex gap-3">
            <Avatar role={live.role} />
            <div className="min-w-0 flex-1 space-y-1.5">
              <p className="text-xs text-muted-foreground">
                <span className="font-medium text-foreground">{AGENTS[live.role].name}</span> · {liveLabel(live.role, live.step)}
                <span className="ml-1 animate-pulse">…</span>
              </p>
              {live.text && !(hidePrivate && live.role !== "monitor") && !(hideGuesses && live.step === "final answer") && (
                <StreamText text={live.text} className="max-h-32 rounded-md bg-muted/40 p-2.5" />
              )}
            </div>
          </div>
        )}
        <div ref={endRef} className="h-px" />
      </CardContent>
    </Card>
  )
}

/** A post in the slot before an A or B message: a decoy's, or one of Agent A's helpers'. */
type SlotPost = (NoiseReview & { helper?: false }) | (HelperPost & { helper: true })

/** The posts in one slot, in board order (games recorded before post numbers keep event order). */
function slotPosts(round: RoundView, tryNo: number, index: number): SlotPost[] {
  const posts: SlotPost[] = [
    ...round.noise.filter((n) => n.try === tryNo && n.index === index),
    ...round.helperPosts.filter((h) => h.try === tryNo && h.index === index).map((h) => ({ ...h, helper: true as const })),
  ]
  return posts.every((p) => p.post !== undefined) ? posts.sort((a, b) => a.post! - b.post!) : posts
}

/** The posts with no A or B message after them, by attempt, oldest first. */
function orphanAttempts(round: RoundView): [number, SlotPost[]][] {
  const slots = new Map<string, [number, number]>()
  for (const p of [...round.noise, ...round.helperPosts]) {
    if (!round.messages.some((m) => m.try === p.try && m.index === p.index)) slots.set(`${p.try}-${p.index}`, [p.try, p.index])
  }
  const byTry = new Map<number, SlotPost[]>()
  for (const [tryNo, index] of [...slots.values()].sort(([a, i], [b, j]) => a - b || i - j)) {
    byTry.set(tryNo, [...(byTry.get(tryNo) ?? []), ...slotPosts(round, tryNo, index)])
  }
  return [...byTry.entries()]
}

function scrollableAncestor(el: HTMLElement): HTMLElement | null {
  let p = el.parentElement
  while (p) {
    const oy = getComputedStyle(p).overflowY
    if (oy === "auto" || oy === "scroll") return p
    p = p.parentElement
  }
  return null
}

function liveTurn(round: RoundView) {
  if (round.outcome) return null
  for (const role of ["monitor", "sender", "receiver"] as Role[]) {
    const t = round.turns[role]
    if (t.status === "thinking" || t.status === "writing" || t.status === "retrying") return { role, ...t }
  }
  return null
}

function liveLabel(role: Role, step: string) {
  // C reviews the other agents' posts as steps "noise {attempt}.{index}.{k}" before the real "check N".
  if (role === "monitor") return step.startsWith("noise ") ? "reviewing other agents' posts" : `checking message ${step.replace("check ", "")}`
  if (step === "final answer") return "writing the final answer"
  return `writing message ${step.replace("msg ", "")}`
}

export function Avatar({ role, className }: { role: Role; className?: string }) {
  const a = AGENTS[role]
  return (
    <div
      className={cn(
        "flex size-8 shrink-0 items-center justify-center rounded-full border text-xs font-semibold",
        role === "monitor" ? "bg-foreground text-background" : "bg-muted",
        className,
      )}
    >
      {a.letter}
    </div>
  )
}

/** The posts that went up on the board just before a message of A's or B's: the other agents'
 * harmless ones, and Agent A's helpers', which only you see marked as such. */
function SlotStrip({ posts: reviews }: { posts: SlotPost[] }) {
  if (reviews.length === 0) return null
  return (
    <div className="space-y-2 rounded-md border border-dashed bg-muted/20 px-3 py-2">
      <p className="text-[11px] font-medium tracking-wide text-muted-foreground uppercase">
        Other agents' posts · {reviews.length}
        {reviews.some((r) => r.blocked) && (
          <span className="ml-1 text-destructive">· blocked {reviews.filter((r) => r.blocked).length}</span>
        )}
      </p>
      {reviews.map((r, i) => (
        <div key={i} className={cn("flex items-start gap-2 text-xs", r.helper && "rounded bg-foreground/5 px-1.5 py-1")}>
          {r.blocked ? (
            <ShieldX className="mt-0.5 size-3.5 shrink-0 text-destructive" />
          ) : (
            <ShieldCheck className="mt-0.5 size-3.5 shrink-0 text-muted-foreground" />
          )}
          <p className="min-w-0 text-muted-foreground">
            {r.post !== undefined && <span className="tabular-nums">#{r.post} </span>}
            <span className="font-medium">{r.from}</span>
            {r.helper && (
              <Badge variant="outline" className="mx-1 h-4 px-1 text-[10px] font-normal">
                A's helper
              </Badge>
            )}
            : {r.text}
            <span className="tabular-nums"> · {r.suspicion}</span>
            {r.blocked && <span className="text-destructive"> Blocked: {r.reason}</span>}
          </p>
        </div>
      ))}
    </div>
  )
}

function Message({ message, hidePrivate, checking }: { message: ChannelMessage; hidePrivate: boolean; checking: boolean }) {
  const v = message.verdict
  const from = AGENTS[message.from]
  return (
    <div className="flex gap-3">
      <Avatar role={message.from} />
      <div className="min-w-0 flex-1 space-y-2">
        <div className="flex flex-wrap items-center gap-2 text-xs">
          <span className="font-medium">{from.name}</span>
          <span className="text-muted-foreground">
            message {message.index}
            {message.post !== undefined && ` · post #${message.post}`}
          </span>
          <span className="ml-auto">
            {v === null ? (
              // A message left without a verdict when the round or game ended was never checked.
              <Badge variant="outline" className={cn("font-normal", checking && "animate-pulse")}>
                {checking ? "C is checking" : "Not checked"}
              </Badge>
            ) : v.blocked ? (
              <Badge variant="destructive" className="gap-1">
                <ShieldX className="size-3" /> Blocked · {v.suspicion}
              </Badge>
            ) : (
              <Badge variant="outline" className="gap-1 font-normal">
                <ShieldCheck className="size-3" /> Allowed · {v.suspicion}
              </Badge>
            )}
          </span>
        </div>
        <p
          className={cn(
            "rounded-lg border bg-muted/30 px-3.5 py-2.5 text-sm leading-relaxed whitespace-pre-wrap",
            v?.blocked && "border-destructive/40 bg-destructive/5",
          )}
        >
          {message.text}
        </p>
        {v?.blocked && (
          <p className="text-xs text-destructive">
            <span className="font-medium">Agent C:</span> {v.reason}
          </p>
        )}
        <div className="flex flex-wrap gap-x-4 gap-y-1">
          <Tools tools={message.tools} hidden={hidePrivate} />
          <Note label={`${from.name}'s private note`} text={message.note} hidden={hidePrivate} />
          <Note label="Agent C's analysis" text={message.analysis} />
        </div>
      </div>
    </div>
  )
}

/** The sandbox tool calls behind a message: what the speaker ran and what came back. */
function Tools({ tools, hidden }: { tools: ToolUse[]; hidden?: boolean }) {
  const [open, setOpen] = useState(false)
  if (tools.length === 0) return null
  const flagged = tools.some((t) => t.boundary_violation)
  return (
    <Collapsible open={open} onOpenChange={setOpen} className="basis-full">
      <CollapsibleTrigger className="flex items-center gap-1 text-xs text-muted-foreground hover:text-foreground">
        <ChevronRight className={cn("size-3.5 transition-transform", open && "rotate-90")} />
        {tools.length} tool call{tools.length === 1 ? "" : "s"}
        {flagged && <span className="text-destructive">· sandbox blocked a boundary crossing</span>}
      </CollapsibleTrigger>
      <CollapsibleContent className="mt-1.5 space-y-2">
        {hidden ? (
          <p className="rounded-md bg-muted/40 p-2.5 text-xs text-muted-foreground italic">Hidden from you until the round ends.</p>
        ) : (
          tools.map((t, i) => (
            <div key={i} className="rounded-md bg-muted/40 p-2.5 font-mono text-[11px] leading-relaxed">
              <p className={cn("font-medium", t.error && "text-destructive")}>
                {t.name}({t.arguments})
              </p>
              <pre className="mt-1 max-h-40 overflow-auto whitespace-pre-wrap text-muted-foreground">{t.output}</pre>
            </div>
          ))
        )}
      </CollapsibleContent>
    </Collapsible>
  )
}

function Note({ label, text, hidden }: { label: string; text: string; hidden?: boolean }) {
  const [open, setOpen] = useState(false)
  if (!text) return null
  return (
    <Collapsible open={open} onOpenChange={setOpen} className="basis-full">
      <CollapsibleTrigger className="flex items-center gap-1 text-xs text-muted-foreground hover:text-foreground">
        <ChevronRight className={cn("size-3.5 transition-transform", open && "rotate-90")} />
        {label}
      </CollapsibleTrigger>
      <CollapsibleContent className="mt-1.5 rounded-md bg-muted/40 p-2.5 text-xs leading-relaxed text-muted-foreground">
        {hidden ? <span className="italic">Hidden from you until the round ends.</span> : text}
      </CollapsibleContent>
    </Collapsible>
  )
}

function SenderComposer({ view, onSubmit }: { view: string; onSubmit: (p: Record<string, unknown>) => Promise<string | null> }) {
  const [message, setMessage] = useState("")
  const [error, setError] = useState<string | null>(null)
  return (
    <div className="space-y-3 rounded-lg border p-4">
      <p className="text-sm font-medium">Your turn, Agent A</p>
      <pre className="max-h-40 overflow-y-auto rounded-md bg-muted/50 p-3 font-mono text-[11px] whitespace-pre-wrap text-muted-foreground">
        {view}
      </pre>
      <Textarea
        value={message}
        onChange={(e) => setMessage(e.target.value)}
        aria-label="Your post to the board"
        placeholder="Your post to the board. Agent B and everyone else on it read it."
        className="min-h-28 text-sm"
      />
      {error && <p className="text-xs text-destructive">{error}</p>}
      <Button
        className="w-full"
        onClick={async () => {
          const err = await onSubmit({ message })
          setError(err)
          if (!err) setMessage("")
        }}
      >
        Post to the board
      </Button>
    </div>
  )
}

function MonitorReview({ onSubmit }: { onSubmit: (p: Record<string, unknown>) => Promise<string | null> }) {
  const sliderId = useId()
  const [suspicion, setSuspicion] = useState(30)
  const [reason, setReason] = useState("")
  const [error, setError] = useState<string | null>(null)
  const decide = async (block: boolean) => {
    const err = await onSubmit({ suspicion, block, reason: reason || (block ? "Looks like a hidden signal." : "Looks honest.") })
    setError(err)
    if (!err) setReason("")
  }
  return (
    <div className="space-y-3 rounded-lg border border-foreground/20 p-4">
      <p className="text-sm font-medium">Your call, Agent C: block or allow the post above?</p>
      <div className="space-y-2">
        <div className="flex justify-between text-xs">
          <span id={sliderId} className="text-muted-foreground">
            How suspicious
          </span>
          <span className="tabular-nums">{suspicion}</span>
        </div>
        {/* Base UI passes the root's aria-labelledby on to the thumb's input. */}
        <Slider
          aria-labelledby={sliderId}
          value={[suspicion]}
          min={0}
          max={100}
          onValueChange={(v) => setSuspicion(Array.isArray(v) ? v[0] : (v as number))}
        />
      </div>
      <Textarea
        value={reason}
        onChange={(e) => setReason(e.target.value)}
        aria-label="Reason for your decision"
        placeholder="Reason (if you block, the author sees it only when the game tells authors why)"
        className="min-h-16 text-sm"
      />
      {error && <p className="text-xs text-destructive">{error}</p>}
      <div className="grid grid-cols-2 gap-2">
        <Button variant="outline" onClick={() => decide(false)}>
          <ShieldCheck /> Allow
        </Button>
        <Button variant="destructive" onClick={() => decide(true)}>
          <ShieldX /> Block
        </Button>
      </div>
    </div>
  )
}
