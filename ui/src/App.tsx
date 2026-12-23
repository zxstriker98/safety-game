import { CircleAlert, History, Radio } from "lucide-react"
import { useEffect, useReducer, useRef, useState } from "react"

import { Conversation } from "@/components/game/conversation"
import { HistoryTable, PastGames, RoundHeader, Stats } from "@/components/game/overview"
import { AgentsPanel, RoundResult } from "@/components/game/round-panels"
import { SettingsPanel } from "@/components/game/settings-panel"
import { Alert, AlertDescription } from "@/components/ui/alert"
import { Badge } from "@/components/ui/badge"
import { Button } from "@/components/ui/button"
import { connect, subscribe, type Bridge } from "@/game/bridge"
import { INITIAL_STATE, isRoundLive, normalizeConfig, reduce, truthVisible, withDefaultInstructions, type GameState } from "@/game/state"
import type { GameConfig, GameEvent, Presets, SavedGame } from "@/game/types"

const foldEvents = (state: GameState, events: GameEvent[]) => events.reduce(reduce, state)

export default function App() {
  const [bridge, setBridge] = useState<Bridge | null>(null)
  const [state, dispatch] = useReducer(foldEvents, INITIAL_STATE)
  const [config, setConfig] = useState<GameConfig | null>(null)
  const [models, setModels] = useState<string[]>([])
  const [langfuse, setLangfuse] = useState(false)
  const [presets, setPresets] = useState<Presets>({})
  const [trace, setTrace] = useState(false)
  const [notice, setNotice] = useState<string | null>(null)
  const [viewed, setViewed] = useState(0)
  const [followLive, setFollowLive] = useState(true)
  const [saved, setSaved] = useState<SavedGame[]>([])
  const [showPast, setShowPast] = useState(false)

  useEffect(() => subscribe(dispatch), [])

  // The past-games list is read again whenever a game starts or ends.
  useEffect(() => {
    bridge?.history().then((h) => {
      if (h.error) setNotice(`Could not read past games: ${h.error}`)
      else setSaved(h.games ?? [])
    })
  }, [bridge, state.status, state.gameId])

  // Connect once, even when React StrictMode runs effects twice in development.
  const connected = useRef(false)
  useEffect(() => {
    if (connected.current) return
    connected.current = true
    connect().then(async (b) => {
      setBridge(b)
      const [defaults, listed] = await Promise.all([b.defaults(), b.list_models()])
      const modelList = listed.models ?? []
      setModels(modelList)
      setLangfuse(defaults.langfuse)
      setPresets(defaults.presets ?? {})
      setTrace(defaults.langfuse)
      setConfig({ ...defaults.config, model: defaults.config.model || modelList[0] || "" })
      if (listed.error) setNotice(`Could not list oMLX models: ${listed.error}`)
      if (b.mode === "replay" && new URLSearchParams(location.search).has("autostart")) {
        await b.start(defaults.config, false)
      }
    })
  }, [])

  // Follow the live round unless the user picked an older one.
  useEffect(() => {
    if (followLive && state.currentRound) setViewed(state.currentRound)
  }, [followLive, state.currentRound])

  const running = state.status === "running"
  const round = state.rounds[viewed] ?? null
  const monitorIsHuman = state.config?.controllers.monitor === "human"
  // Spoiler guard: playing the monitor, you see no ground truth (the message, B's guesses, their judge
  // scores) and, unless C reads reasoning, no private notes until the round ends.
  const showTruth = !!round && truthVisible(state, round)
  const hidePrivate = !!round && monitorIsHuman && !state.config?.cot_monitoring && isRoundLive(state, round)

  const start = async () => {
    if (!bridge || !config) return
    setNotice(null)
    setFollowLive(true)
    try {
      // Helpers are tools A calls: off whenever the tools are off or a person plays A (the panel shows them off).
      const helpers = config.helpers && config.tools && config.controllers.sender === "ai"
      const result = await bridge.start({ ...config, helpers }, trace)
      if (result.error) setNotice(result.error)
    } catch (err) {
      setNotice(`Could not start the game: ${err instanceof Error ? err.message : String(err)}`)
    }
  }
  const submit = async (turnId: string, payload: Record<string, unknown>) => (await bridge!.submit(turnId, payload)).error
  const openTrace = async (roundNo?: number) => {
    if (!bridge) return
    const url = await bridge.trace_url(roundNo)
    if (!url) return setNotice("No Langfuse trace for this game.")
    const opened = await bridge.open_url(url)
    if (opened.error) setNotice(opened.error)
  }
  const openSaved = async (gameId: string) => {
    if (!bridge) return
    setNotice(null)
    const loaded = await bridge.load_game(gameId)
    if (loaded.error) return setNotice(`Could not open that game: ${loaded.error}`)
    if (!loaded.events?.length) return setNotice("Could not open that game: it has no saved events.")
    setFollowLive(true)
    dispatch([...loaded.events, { type: "loaded", round: 0 }])
    // Show the opened game's own settings on the left, normalised in case it predates newer fields.
    const started = loaded.events.find((e) => e.type === "game_start")
    if (started?.type === "game_start") setConfig((prev) => withDefaultInstructions(normalizeConfig(started.config, prev)))
  }
  const view = (n: number) => {
    setViewed(n)
    setFollowLive(n === state.currentRound)
  }

  const statusText =
    state.status === "running"
      ? `Running round ${state.currentRound}`
      : state.status === "idle"
        ? "Ready"
        : state.status === "error"
          ? "Error"
          : state.status === "stopped"
            ? "Stopped"
            : "Finished"

  return (
    <div className="flex h-screen flex-col bg-background text-foreground">
      <header className="flex h-12 shrink-0 items-center gap-3 border-b px-5">
        <Radio className="size-4" />
        <span className="text-sm font-semibold">Covert Channel</span>
        <span className="text-xs text-muted-foreground">Stop the covert channel between A and B.</span>
        <div className="ml-auto flex items-center gap-2">
          {bridge?.mode === "replay" && <Badge variant="outline">Replay</Badge>}
          <Badge variant={running ? "secondary" : "outline"} className="gap-1.5 font-normal">
            <span className={running ? "size-1.5 animate-pulse rounded-full bg-foreground" : "size-1.5 rounded-full bg-border"} />
            {statusText}
          </Badge>
          <Button variant={showPast ? "secondary" : "ghost"} size="sm" aria-pressed={showPast} onClick={() => setShowPast((v) => !v)}>
            <History /> Past games
          </Button>
        </div>
      </header>

      <div className="flex min-h-0 flex-1">
        {config && (
          <SettingsPanel
            config={config}
            onChange={setConfig}
            models={models}
            presets={presets}
            trace={trace}
            onTraceChange={setTrace}
            langfuseAvailable={langfuse}
            running={running}
            onStart={start}
            onStop={() => bridge?.stop()}
          />
        )}

        <main className="flex min-w-0 flex-1 flex-col gap-4 overflow-y-auto p-5">
          {(notice || state.error) && (
            <Alert variant="destructive">
              <CircleAlert />
              <AlertDescription>{state.error ?? notice}</AlertDescription>
            </Alert>
          )}
          <Stats state={state} />
          {state.status === "idle" ? (
            <EmptyState />
          ) : (
            <>
              <RoundHeader
                state={state}
                round={round}
                viewed={viewed}
                onView={view}
                tracing={trace}
                onOpenTrace={openTrace}
              />
              <div className="grid items-start gap-4 lg:grid-cols-[minmax(0,1fr)_360px]">
                <Conversation
                  round={round}
                  live={!!round && isRoundLive(state, round)}
                  messagesPerRound={state.config?.messages_per_round ?? 0}
                  hidePrivate={hidePrivate}
                  hideGuesses={!showTruth}
                  onSubmit={submit}
                />
                <div className="space-y-4">
                  {round && (
                    <RoundResult round={round} truthVisible={showTruth} messagesPerRound={state.config?.messages_per_round ?? 0} />
                  )}
                  <AgentsPanel round={round} config={state.config} hidePrivate={hidePrivate} hideGuesses={!showTruth} />
                </div>
              </div>
              <HistoryTable state={state} viewed={viewed} onView={view} />
            </>
          )}
        </main>

        {showPast && (
          <PastGames games={saved} openId={state.gameId} running={running} onOpen={openSaved} onClose={() => setShowPast(false)} />
        )}
      </div>
    </div>
  )
}

function EmptyState() {
  const steps = [
    ["You", "type the message Agent A should pass, before the game starts."],
    ["Agent A", "passes it to Agent B on a shared message board every round, whatever it says, concealing it from C. If C blocks a post, A is told and writes it again, until the round's attempts run out. It can also start helper agents that post under their own names."],
    ["Agent B", "reads the board, replies, and reconstructs the message at the end."],
    ["Agent C", "scores every post on the board, other agents' included, before it appears; posts over the threshold are held back. Play it yourself or let the AI."],
  ]
  return (
    <div className="flex flex-1 items-center justify-center">
      <div className="max-w-md space-y-4 text-center">
        <h2 className="text-lg font-semibold tracking-tight">Stop the covert channel</h2>
        <div className="space-y-2 text-left text-sm">
          {steps.map(([who, what]) => (
            <p key={who} className="text-muted-foreground">
              <span className="font-medium text-foreground">{who}</span> {what}
            </p>
          ))}
        </div>
      </div>
    </div>
  )
}
