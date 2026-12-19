import { useEffect, useRef, useState } from 'react'
import { useGSAP } from '@gsap/react'
import gsap from 'gsap'
import {
  AlertCircle,
  ArrowRight,
  Eraser,
  Inbox,
  Layers,
  Loader2,
  RefreshCw,
  ShieldCheck,
  SlidersHorizontal,
} from 'lucide-react'
import { predictTicket } from '../lib/api'
import {
  DEFAULT_THRESHOLD,
  MAX_THRESHOLD,
  MIN_THRESHOLD,
} from '../lib/constants'
import type {
  PredictResponse,
  QuickPresetTicket,
  RoutingStatus,
} from '../types/api'
import { ConfidenceBreakdown } from './ConfidenceBreakdown'
import { DecisionCards } from './DecisionCards'
import { KeywordHighlighter } from './KeywordHighlighter'

gsap.registerPlugin(useGSAP)

interface LiveTesterPageProps {
  quickPresets: QuickPresetTicket[]
  samplesLoading: boolean
  samplesError: string | null
  onRetrySamples: () => void
}

export function LiveTesterPage({
  quickPresets,
  samplesLoading,
  samplesError,
  onRetrySamples,
}: LiveTesterPageProps) {
  const pageRef = useRef<HTMLDivElement | null>(null)
  const hasPrefilledRef = useRef(false)

  const [subject, setSubject] = useState('')
  const [body, setBody] = useState('')
  const [activePresetId, setActivePresetId] = useState<string | null>(null)
  const [thresholdPercent, setThresholdPercent] = useState(
    Math.round(DEFAULT_THRESHOLD * 100),
  )

  const [isAnalyzing, setIsAnalyzing] = useState(false)
  const [errorMessage, setErrorMessage] = useState<string | null>(null)
  const [prediction, setPrediction] = useState<PredictResponse | null>(null)
  const [predictionRunId, setPredictionRunId] = useState(0)

  const threshold = thresholdPercent / 100

  // Pre-fill the first Quick Preset once on initial load (without auto-predicting)
  useEffect(() => {
    if (!hasPrefilledRef.current && quickPresets.length > 0) {
      const first = quickPresets[0]
      setSubject(first.subject)
      setBody(first.body)
      setActivePresetId(first.id)
      hasPrefilledRef.current = true
    }
  }, [quickPresets])

  // Subtle entrance stagger when Live Tester mounts
  useGSAP(
    () => {
      const mm = gsap.matchMedia()
      mm.add('(prefers-reduced-motion: no-preference)', () => {
        gsap.from('.tester-panel', {
          y: 16,
          opacity: 0,
          duration: 0.4,
          stagger: 0.08,
          ease: 'power3.out',
          clearProps: 'transform,opacity',
        })
      })
    },
    { scope: pageRef },
  )

  const handleSelectPreset = (preset: QuickPresetTicket) => {
    setSubject(preset.subject)
    setBody(preset.body)
    setActivePresetId(preset.id)
    setErrorMessage(null)
  }

  const handleSubjectChange = (value: string) => {
    setSubject(value)
    setActivePresetId(null)
    if (errorMessage) setErrorMessage(null)
  }

  const handleBodyChange = (value: string) => {
    setBody(value)
    setActivePresetId(null)
    if (errorMessage) setErrorMessage(null)
  }

  const handleClearForm = () => {
    setSubject('')
    setBody('')
    setActivePresetId(null)
    setErrorMessage(null)
  }

  const handleSubmit = async (event: React.FormEvent<HTMLFormElement>) => {
    event.preventDefault()

    if (!subject.trim() && !body.trim()) {
      setErrorMessage(
        'Please enter a ticket subject or customer message before analyzing.',
      )
      return
    }

    setErrorMessage(null)
    setIsAnalyzing(true)

    try {
      const response = await predictTicket({
        subject,
        body,
        threshold,
      })
      setPrediction(response)
      setPredictionRunId((prev) => prev + 1)
    } catch (err) {
      const message =
        err instanceof Error
          ? err.message
          : 'An unexpected error occurred while analyzing the ticket.'
      setErrorMessage(message)
    } finally {
      setIsAnalyzing(false)
    }
  }

  // Instant client-side Confidence Gate recalculation when threshold slider moves
  const liveRoutingStatus: RoutingStatus = prediction
    ? prediction.dept_confidence >= threshold &&
      prediction.priority_confidence >= threshold
      ? 'auto_routed'
      : 'manual_review'
    : 'manual_review'

  return (
    <div
      ref={pageRef}
      className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start"
    >
      {/* Left Column (~42% desktop): Incoming Support Ticket Form */}
      <section
        className="tester-panel lg:col-span-5 bg-card border-2 border-border rounded-lg shadow-[5px_5px_0px_#000000] overflow-hidden"
        aria-label="Incoming Support Ticket"
      >
        {/* Soft Sky Blue Header Strip */}
        <div className="bg-[#BAE6FD] border-b-2 border-border px-5 py-3.5 flex items-center justify-between gap-2">
          <div className="flex items-center gap-2">
            <Inbox className="w-4 h-4 text-ink stroke-[2.25]" aria-hidden="true" />
            <h2 className="text-base font-bold text-ink">
              Incoming Support Ticket
            </h2>
          </div>

          <button
            type="button"
            onClick={handleClearForm}
            disabled={!subject && !body}
            className="inline-flex items-center gap-1 px-2.5 py-1 bg-card border-[1.5px] border-border rounded text-xs font-semibold text-ink brutal-press-sm cursor-pointer disabled:opacity-45 disabled:cursor-not-allowed"
            title="Clear subject and message"
          >
            <Eraser className="w-3.5 h-3.5" aria-hidden="true" />
            <span>Clear</span>
          </button>
        </div>

        <form onSubmit={handleSubmit} className="p-5 space-y-5" noValidate>
          {/* Quick Presets */}
          <div>
            <div className="flex items-center justify-between gap-2 mb-2">
              <span className="text-xs font-mono font-bold uppercase tracking-wider text-ink/75">
                Quick Presets
              </span>
              {samplesLoading && (
                <span className="font-mono text-[11px] text-ink/65">
                  Loading presets...
                </span>
              )}
            </div>

            {quickPresets.length > 0 ? (
              <div className="grid grid-cols-2 gap-2">
                {quickPresets.map((preset) => {
                  const isSelected = activePresetId === preset.id
                  return (
                    <button
                      key={preset.id}
                      type="button"
                      onClick={() => handleSelectPreset(preset)}
                      title={preset.description}
                      className={
                        isSelected
                          ? 'px-2.5 py-2 text-left text-xs font-bold border-2 border-border rounded-md bg-primary text-ink shadow-[2px_2px_0px_#000000] cursor-pointer'
                          : 'px-2.5 py-2 text-left text-xs font-semibold border-2 border-border rounded-md bg-canvas text-ink brutal-press-sm cursor-pointer hover:bg-card'
                      }
                    >
                      {preset.label}
                    </button>
                  )
                })}
              </div>
            ) : samplesError ? (
              <div className="bg-[#FFF4F4] border-[1.5px] border-border rounded-md p-3 flex items-center justify-between gap-2 text-xs">
                <span className="text-ink/85">
                  Presets unavailable while API is offline. You can still type a
                  ticket below.
                </span>
                <button
                  type="button"
                  onClick={onRetrySamples}
                  className="inline-flex items-center gap-1 px-2 py-1 bg-card border-[1.5px] border-border rounded font-mono text-[11px] font-bold shrink-0 cursor-pointer brutal-press-sm"
                >
                  <RefreshCw className="w-3 h-3" aria-hidden="true" />
                  <span>Retry</span>
                </button>
              </div>
            ) : (
              <div className="grid grid-cols-2 gap-2">
                {[0, 1, 2, 3].map((slot) => (
                  <div
                    key={slot}
                    className="h-9 bg-canvas border-2 border-border/30 rounded-md"
                  />
                ))}
              </div>
            )}
          </div>

          {/* Ticket Subject */}
          <div>
            <label
              htmlFor="ticket-subject"
              className="block text-xs font-mono font-bold uppercase tracking-wider text-ink mb-1.5"
            >
              Ticket Subject
            </label>
            <input
              id="ticket-subject"
              type="text"
              value={subject}
              onChange={(e) => handleSubjectChange(e.target.value)}
              placeholder="e.g. Critical Billing System Outage and Double Charge"
              className="w-full px-3.5 py-2.5 bg-card border-2 border-border rounded-md text-sm text-ink placeholder:text-ink/45 focus:outline-none focus:bg-[#FAF8F2]"
            />
          </div>

          {/* Customer Message */}
          <div>
            <label
              htmlFor="ticket-body"
              className="block text-xs font-mono font-bold uppercase tracking-wider text-ink mb-1.5"
            >
              Customer Message
            </label>
            <textarea
              id="ticket-body"
              rows={6}
              value={body}
              onChange={(e) => handleBodyChange(e.target.value)}
              placeholder="Paste or type the customer's English helpdesk message here..."
              className="w-full px-3.5 py-2.5 bg-card border-2 border-border rounded-md text-sm leading-relaxed text-ink placeholder:text-ink/45 resize-y focus:outline-none focus:bg-[#FAF8F2]"
            />
          </div>

          {/* Confidence Threshold Slider */}
          <div className="bg-canvas border-2 border-border rounded-md p-3.5">
            <div className="flex items-center justify-between gap-2 mb-2.5">
              <label
                htmlFor="confidence-threshold"
                className="inline-flex items-center gap-1.5 text-xs font-mono font-bold uppercase tracking-wider text-ink"
              >
                <SlidersHorizontal className="w-3.5 h-3.5" aria-hidden="true" />
                <span>Confidence Threshold</span>
              </label>

              <output
                htmlFor="confidence-threshold"
                className="px-2.5 py-0.5 bg-primary border-[1.5px] border-border rounded font-mono text-xs font-bold text-ink"
              >
                {thresholdPercent}%
              </output>
            </div>

            <input
              id="confidence-threshold"
              type="range"
              min={Math.round(MIN_THRESHOLD * 100)}
              max={Math.round(MAX_THRESHOLD * 100)}
              step={1}
              value={thresholdPercent}
              onChange={(e) => setThresholdPercent(Number(e.target.value))}
              className="brutal-slider w-full cursor-pointer"
            />

            <div className="flex items-center justify-between font-mono text-[10px] font-semibold text-ink/65 mt-1">
              <span>50%</span>
              <span>65% Default</span>
              <span>95%</span>
            </div>

            <p className="text-xs text-ink/75 mt-2 leading-snug">
              Predictions below this threshold are routed to human agents.
            </p>
          </div>

          {/* Validation / API Error Banner */}
          {errorMessage && (
            <div
              role="alert"
              className="flex items-start gap-2.5 p-3 bg-critical border-2 border-border rounded-md shadow-[2px_2px_0px_#000000] text-xs font-semibold text-ink"
            >
              <AlertCircle className="w-4 h-4 shrink-0 mt-0.5" aria-hidden="true" />
              <span>{errorMessage}</span>
            </div>
          )}

          {/* Primary Submit CTA */}
          <button
            type="submit"
            disabled={isAnalyzing}
            className="w-full inline-flex items-center justify-center gap-2 px-5 py-3 bg-primary border-2 border-border rounded-md shadow-[4px_4px_0px_#000000] text-sm font-bold text-ink brutal-press cursor-pointer disabled:opacity-70 disabled:cursor-wait"
          >
            {isAnalyzing ? (
              <>
                <Loader2 className="w-4 h-4 animate-spin" aria-hidden="true" />
                <span>Analyzing Ticket...</span>
              </>
            ) : (
              <>
                <span>Analyze Ticket</span>
                <ArrowRight className="w-4 h-4 stroke-[2.5]" aria-hidden="true" />
              </>
            )}
          </button>
        </form>
      </section>

      {/* Right Column (~58% desktop): Decision Output & Explainability */}
      <div className="tester-panel lg:col-span-7 space-y-5">
        {prediction ? (
          <>
            <DecisionCards
              result={prediction}
              liveRoutingStatus={liveRoutingStatus}
              threshold={threshold}
              predictionRunId={predictionRunId}
            />

            <KeywordHighlighter
              cleanedText={prediction.cleaned_text}
              signalKeywords={prediction.signal_keywords}
              predictionRunId={predictionRunId}
            />

            <ConfidenceBreakdown
              departmentProbabilities={prediction.department_probabilities}
              priorityProbabilities={prediction.priority_probabilities}
              predictedDepartment={prediction.department}
              predictedPriority={prediction.priority}
              threshold={threshold}
              predictionRunId={predictionRunId}
            />
          </>
        ) : (
          /* Friendly Idle State before first analysis */
          <section className="bg-card border-2 border-border rounded-lg p-6 sm:p-8 shadow-[5px_5px_0px_#000000]">
            <div className="inline-flex items-center gap-2 px-3 py-1 bg-[#BAE6FD] border-[1.5px] border-border rounded-md font-mono text-xs font-bold uppercase tracking-wide text-ink mb-4">
              <ShieldCheck className="w-4 h-4" aria-hidden="true" />
              <span>Ready to Triage</span>
            </div>

            <h2 className="text-2xl font-bold text-ink tracking-tight mb-2">
              Run a live ticket through Urgenly
            </h2>
            <p className="text-sm text-ink/75 leading-relaxed mb-6">
              Select any Quick Preset or type an English helpdesk message on the
              left, then click <strong className="text-ink">Analyze Ticket</strong>{' '}
              to inspect all three calibrated decision layers in real time.
            </p>

            <div className="grid grid-cols-1 sm:grid-cols-3 gap-3.5">
              <div className="bg-canvas border-2 border-border rounded-md p-3.5">
                <p className="font-mono text-[11px] font-bold uppercase text-ink/70 mb-1">
                  01 // Routing &amp; SLA
                </p>
                <p className="text-xs font-semibold text-ink leading-snug">
                  Predicts 1 of 5 support departments and 4 calibrated SLA tiers
                  (Under 15m to Under 24h).
                </p>
              </div>

              <div className="bg-canvas border-2 border-border rounded-md p-3.5">
                <p className="font-mono text-[11px] font-bold uppercase text-ink/70 mb-1">
                  02 // Signal Words
                </p>
                <p className="text-xs font-semibold text-ink leading-snug">
                  Highlights exact lexical cues driving the department and
                  priority decisions inside the ticket text.
                </p>
              </div>

              <div className="bg-canvas border-2 border-border rounded-md p-3.5">
                <p className="font-mono text-[11px] font-bold uppercase text-ink/70 mb-1">
                  03 // Confidence Gate
                </p>
                <p className="text-xs font-semibold text-ink leading-snug">
                  Drag the threshold slider anytime to toggle Auto-Routed vs
                  Needs Manual Review instantly.
                </p>
              </div>
            </div>

            <div className="mt-6 pt-4 border-t-2 border-border/15 flex items-center gap-2 text-xs font-mono text-ink/70">
              <Layers className="w-4 h-4 shrink-0 text-ink" aria-hidden="true" />
              <span>
                Pipeline: all-MiniLM-L6-v2 (384-d CPU) + Sigmoid-Calibrated LightGBM
              </span>
            </div>
          </section>
        )}
      </div>
    </div>
  )
}
