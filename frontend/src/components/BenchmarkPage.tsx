import { useRef } from 'react'
import { useGSAP } from '@gsap/react'
import gsap from 'gsap'
import {
  AlertCircle,
  AlertTriangle,
  Cpu,
  Loader2,
  RefreshCw,
  ShieldAlert,
  ShieldCheck,
  Target,
} from 'lucide-react'
import { getPriorityStyle } from '../lib/constants'
import type { BenchmarkResponse } from '../types/api'
import { ConfusionMatrixCard } from './ConfusionMatrixCard'
import { ThresholdTradeoffChart } from './ThresholdTradeoffChart'

gsap.registerPlugin(useGSAP)

interface BenchmarkPageProps {
  benchmark: BenchmarkResponse | null
  loading: boolean
  error: string | null
  onRetry: () => void
}

function formatErrorTypeLabel(errorType: string): string {
  if (errorType === 'department_mismatch') return 'Department Mismatch'
  if (errorType === 'priority_mismatch') return 'Priority Mismatch'
  if (errorType === 'low_confidence_ambiguous') return 'Low-Confidence Ambiguous'
  return errorType.replace(/_/g, ' ')
}

export function BenchmarkPage({
  benchmark,
  loading,
  error,
  onRetry,
}: BenchmarkPageProps) {
  const pageRef = useRef<HTMLDivElement | null>(null)
  const isLoaded = benchmark !== null

  useGSAP(
    () => {
      if (!isLoaded) return
      const mm = gsap.matchMedia()
      mm.add('(prefers-reduced-motion: no-preference)', () => {
        gsap.from('.bench-metric-card', {
          y: 14,
          opacity: 0,
          duration: 0.36,
          stagger: 0.06,
          ease: 'power3.out',
          clearProps: 'transform,opacity',
        })

        gsap.from('.bench-viz-card', {
          y: 16,
          opacity: 0,
          duration: 0.4,
          delay: 0.14,
          stagger: 0.08,
          ease: 'power3.out',
          clearProps: 'transform,opacity',
        })

        gsap.from('.bench-error-card', {
          y: 12,
          opacity: 0,
          duration: 0.34,
          delay: 0.24,
          stagger: 0.05,
          ease: 'power3.out',
          clearProps: 'transform,opacity',
        })
      })
    },
    { scope: pageRef, dependencies: [isLoaded] },
  )

  if (loading && !benchmark) {
    return (
      <section className="max-w-2xl mx-auto bg-card border-2 border-border rounded-lg p-8 shadow-[4px_4px_0px_#000000] text-center space-y-3">
        <Loader2
          className="w-7 h-7 animate-spin text-ink mx-auto"
          aria-hidden="true"
        />
        <h2 className="text-lg font-bold text-ink">
          Loading Benchmark Evaluation...
        </h2>
        <p className="text-xs font-mono text-ink/70">
          Fetching locked test-set metrics from GET /api/benchmark
        </p>
      </section>
    )
  }

  if (error && !benchmark) {
    return (
      <section
        role="alert"
        className="max-w-2xl mx-auto bg-critical border-2 border-border rounded-lg p-6 shadow-[4px_4px_0px_#000000] space-y-4"
      >
        <div className="flex items-start gap-3">
          <AlertCircle
            className="w-5 h-5 text-ink shrink-0 mt-0.5"
            aria-hidden="true"
          />
          <div>
            <h2 className="text-base font-bold text-ink">
              Unable to Load Model Benchmark
            </h2>
            <p className="text-sm text-ink/90 mt-1">{error}</p>
          </div>
        </div>
        <button
          type="button"
          onClick={onRetry}
          className="inline-flex items-center gap-2 px-4 py-2 bg-card border-2 border-border rounded-md shadow-[3px_3px_0px_#000000] text-xs font-bold text-ink brutal-press-sm cursor-pointer"
        >
          <RefreshCw className="w-3.5 h-3.5" aria-hidden="true" />
          <span>Retry Fetch</span>
        </button>
      </section>
    )
  }

  if (!benchmark) return null

  const models = benchmark.comparison ?? benchmark.models
  const baseline = models.baseline
  const main = models.main
  const curve =
    benchmark.threshold_tradeoff_curve.length > 0
      ? benchmark.threshold_tradeoff_curve
      : (benchmark.threshold_curve ?? [])

  const f1Delta = main.macro_f1_overall - baseline.macro_f1_overall
  const critRecallDelta = main.critical_recall - baseline.critical_recall
  const mainCritPrecision = main.per_class_priority.Critical?.precision ?? 0
  const baseCritPrecision = baseline.per_class_priority.Critical?.precision ?? 0

  const rawOverallAccuracy =
    (main.department_accuracy + main.priority_accuracy) / 2

  const caughtByGateCount = benchmark.error_spotlight.filter(
    (item) => item.routing_at_default_gate === 'manual_review',
  ).length

  const deptCal = benchmark.calibration.department
  const prioCal = benchmark.calibration.priority

  return (
    <div ref={pageRef} className="space-y-6">
      {/* Page Header Strip */}
      <header className="bg-card border-2 border-border rounded-lg p-5 shadow-[4px_4px_0px_#000000] flex flex-wrap items-center justify-between gap-4">
        <div className="space-y-1 max-w-3xl">
          <h1 className="text-xl sm:text-2xl font-bold tracking-tight text-ink">
            Model Evaluation &amp; Error Analysis
          </h1>
          <p className="text-sm text-ink/75 leading-relaxed">
            Comparing TF-IDF + Logistic Regression baseline against
            all-MiniLM-L6-v2 + Calibrated LightGBM on the locked 15% test set (
            <span className="font-mono font-semibold text-ink">
              n = {benchmark.test_set_size.toLocaleString()}
            </span>
            ).
          </p>
        </div>

        <span className="px-3 py-1.5 bg-[#BAE6FD] border-2 border-border rounded-md shadow-[2px_2px_0px_#000000] font-mono text-xs font-bold text-ink shrink-0">
          Split: 70% Train · 15% Val · 15% Test
        </span>
      </header>

      {/* Top Metric Comparison Row (3 Honest Cards from JSON) */}
      <div
        className="grid grid-cols-1 md:grid-cols-3 gap-5"
        aria-label="Baseline vs Main Model metrics"
      >
        {/* Card 1: Macro F1-Score */}
        <article className="bench-metric-card bg-card border-2 border-border rounded-lg p-5 shadow-[4px_4px_0px_#000000] flex flex-col justify-between gap-3">
          <div className="flex items-center justify-between gap-2">
            <span className="inline-flex items-center gap-1.5 text-xs font-mono font-bold uppercase tracking-wider text-ink/75">
              <Target className="w-4 h-4 text-ink" aria-hidden="true" />
              <span>Macro F1-Score</span>
            </span>

            <span
              className={`px-2 py-0.5 border-[1.5px] border-border rounded font-mono text-xs font-bold text-ink ${
                f1Delta >= 0 ? 'bg-auto-routed' : 'bg-critical'
              }`}
            >
              {f1Delta >= 0 ? '+' : ''}
              {(f1Delta * 100).toFixed(2)}%
            </span>
          </div>

          <div className="flex items-baseline justify-between gap-3">
            <div>
              <p className="text-[11px] font-mono font-semibold text-ink/65">
                Main Model
              </p>
              <p className="font-mono text-3xl font-bold text-ink">
                {(main.macro_f1_overall * 100).toFixed(2)}%
              </p>
            </div>
            <div className="text-right">
              <p className="text-[11px] font-mono font-semibold text-ink/65">
                Baseline
              </p>
              <p className="font-mono text-lg font-bold text-ink/75">
                {(baseline.macro_f1_overall * 100).toFixed(2)}%
              </p>
            </div>
          </div>

          <p className="pt-2.5 border-t border-border/20 font-mono text-[11px] font-semibold text-ink/80">
            Dept {main.macro_f1_department.toFixed(4)} · Priority{' '}
            {main.macro_f1_priority.toFixed(4)}
          </p>
        </article>

        {/* Card 2: Critical Priority Recall (Honest Recall + Precision Trade-off) */}
        <article className="bench-metric-card bg-card border-2 border-border rounded-lg p-5 shadow-[4px_4px_0px_#000000] flex flex-col justify-between gap-3">
          <div className="flex items-center justify-between gap-2">
            <span className="inline-flex items-center gap-1.5 text-xs font-mono font-bold uppercase tracking-wider text-ink/75">
              <ShieldAlert className="w-4 h-4 text-ink" aria-hidden="true" />
              <span>Critical Priority Recall</span>
            </span>

            <span
              className={`px-2 py-0.5 border-[1.5px] border-border rounded font-mono text-xs font-bold text-ink ${
                critRecallDelta >= 0 ? 'bg-auto-routed' : 'bg-medium'
              }`}
              title="Baseline catches more Critical keywords but triggers far more false alarms (lower Precision)"
            >
              {critRecallDelta >= 0 ? '+' : ''}
              {(critRecallDelta * 100).toFixed(1)}%
            </span>
          </div>

          <div className="flex items-baseline justify-between gap-3">
            <div>
              <p className="text-[11px] font-mono font-semibold text-ink/65">
                Main Model
              </p>
              <p className="font-mono text-3xl font-bold text-ink">
                {(main.critical_recall * 100).toFixed(1)}%
              </p>
            </div>
            <div className="text-right">
              <p className="text-[11px] font-mono font-semibold text-ink/65">
                Baseline
              </p>
              <p className="font-mono text-lg font-bold text-ink/75">
                {(baseline.critical_recall * 100).toFixed(1)}%
              </p>
            </div>
          </div>

          <p className="pt-2.5 border-t border-border/20 font-mono text-[11px] font-semibold text-ink/80">
            Critical Precision: {(mainCritPrecision * 100).toFixed(1)}% vs{' '}
            {(baseCritPrecision * 100).toFixed(1)}% baseline — fewer false alarms
          </p>
        </article>

        {/* Card 3: Avg CPU Inference Latency */}
        <article className="bench-metric-card bg-card border-2 border-border rounded-lg p-5 shadow-[4px_4px_0px_#000000] flex flex-col justify-between gap-3">
          <div className="flex items-center justify-between gap-2">
            <span className="inline-flex items-center gap-1.5 text-xs font-mono font-bold uppercase tracking-wider text-ink/75">
              <Cpu className="w-4 h-4 text-ink" aria-hidden="true" />
              <span>Avg CPU Latency</span>
            </span>

            <span
              className={`px-2 py-0.5 border-[1.5px] border-border rounded font-mono text-xs font-bold text-ink ${
                main.avg_latency_ms < 100 ? 'bg-medium' : 'bg-critical'
              }`}
            >
              {main.avg_latency_ms < 100
                ? 'Under 100 ms target'
                : 'Above 100 ms'}
            </span>
          </div>

          <div className="flex items-baseline justify-between gap-3">
            <div>
              <p className="text-[11px] font-mono font-semibold text-ink/65">
                Main Model
              </p>
              <p className="font-mono text-3xl font-bold text-ink">
                {main.avg_latency_ms.toFixed(1)} ms
              </p>
            </div>
            <div className="text-right">
              <p className="text-[11px] font-mono font-semibold text-ink/65">
                Baseline
              </p>
              <p className="font-mono text-lg font-bold text-ink/75">
                {baseline.avg_latency_ms.toFixed(2)} ms
              </p>
            </div>
          </div>

          <p className="pt-2.5 border-t border-border/20 font-mono text-[11px] font-semibold text-ink/80">
            Local CPU · {deptCal.chosen_method} cal. (Test LL:{' '}
            {deptCal.test_before_calibration.log_loss.toFixed(3)}→
            {deptCal.test_after_calibration.log_loss.toFixed(3)} /{' '}
            {prioCal.test_before_calibration.log_loss.toFixed(3)}→
            {prioCal.test_after_calibration.log_loss.toFixed(3)})
          </p>
        </article>
      </div>

      {/* Middle Visual Evaluation Row: Confusion Matrix + Trade-off Curve */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-5 items-stretch">
        <ConfusionMatrixCard matrices={benchmark.confusion_matrices} />

        <ThresholdTradeoffChart
          curve={curve}
          defaultThreshold={benchmark.default_confidence_threshold}
          rawOverallAccuracy={rawOverallAccuracy}
        />
      </div>

      {/* Bottom Section Card: Error Spotlight (6 Real Misclassified Test Tickets) */}
      <section
        className="bg-card border-2 border-border rounded-lg p-5 sm:p-6 shadow-[4px_4px_0px_#000000] space-y-5"
        aria-label="Error Spotlight — Misclassified Test Samples"
      >
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <h2 className="text-lg font-bold text-ink">
              Error Spotlight — Misclassified Test Samples
            </h2>
            <p className="text-sm text-ink/75 mt-0.5">
              Real locked test-set tickets where the main model disagreed with
              ground-truth labels.
            </p>
          </div>

          <span className="inline-flex items-center gap-1.5 px-3 py-1 bg-auto-routed border-2 border-border rounded-md shadow-[2px_2px_0px_#000000] font-mono text-xs font-bold text-ink">
            <ShieldCheck className="w-4 h-4 shrink-0" aria-hidden="true" />
            <span>
              {caughtByGateCount} / {benchmark.error_spotlight.length} Caught by{' '}
              {Math.round(benchmark.default_confidence_threshold * 100)}% Gate
            </span>
          </span>
        </div>

        <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
          {benchmark.error_spotlight.map((item) => {
            const caughtByGate = item.routing_at_default_gate === 'manual_review'
            const truePrioStyle = getPriorityStyle(item.true_priority)
            const predPrioStyle = getPriorityStyle(item.predicted_priority)
            const deptWrong = item.true_department !== item.predicted_department
            const prioWrong = item.true_priority !== item.predicted_priority

            return (
              <article
                key={item.ticket_id}
                className="bench-error-card bg-[#FAF8F2] border-2 border-border rounded-lg p-4 shadow-[2px_2px_0px_#000000] flex flex-col justify-between gap-3"
              >
                {/* Header: ID, Subject, Error Category & Gate Status */}
                <div className="space-y-2">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div className="flex flex-wrap items-center gap-1.5">
                      <span className="px-2 py-0.5 bg-card border-[1.5px] border-border rounded font-mono text-[11px] font-bold text-ink">
                        {item.ticket_id}
                      </span>
                      <span className="px-2 py-0.5 bg-[#BAE6FD] border-[1.5px] border-border rounded font-mono text-[10px] font-bold uppercase text-ink">
                        {formatErrorTypeLabel(item.error_type)}
                      </span>
                    </div>

                    <span
                      className={`inline-flex items-center gap-1 px-2 py-0.5 border-[1.5px] border-border rounded font-mono text-[10px] font-bold text-ink ${
                        caughtByGate ? 'bg-manual-review' : 'bg-critical'
                      }`}
                    >
                      {caughtByGate ? (
                        <ShieldCheck className="w-3 h-3" aria-hidden="true" />
                      ) : (
                        <AlertTriangle className="w-3 h-3" aria-hidden="true" />
                      )}
                      <span>
                        {caughtByGate
                          ? 'Caught by 65% Gate (Manual Review)'
                          : 'Passed 65% Gate (Auto-Routed)'}
                      </span>
                    </span>
                  </div>

                  <h3 className="text-sm font-bold text-ink leading-snug">
                    {item.subject}
                  </h3>
                  <p className="text-xs text-ink/80 leading-relaxed">
                    {item.body_snippet}
                  </p>
                </div>

                {/* True vs Predicted Pills */}
                <div className="space-y-2 pt-2 border-t border-border/20">
                  <div className="flex flex-wrap items-center gap-1.5 text-[11px]">
                    <span className="font-mono font-bold uppercase text-ink/70 mr-1">
                      True:
                    </span>
                    <span className="px-2 py-0.5 bg-card border border-border rounded font-semibold text-ink">
                      {item.true_department}
                    </span>
                    <span
                      className={`px-2 py-0.5 border border-border rounded font-bold text-ink ${truePrioStyle.bgClass}`}
                    >
                      {item.true_priority}
                    </span>
                  </div>

                  <div className="flex flex-wrap items-center gap-1.5 text-[11px]">
                    <span className="font-mono font-bold uppercase text-ink/70 mr-1">
                      Pred:
                    </span>
                    <span
                      className={`px-2 py-0.5 border border-border rounded font-semibold text-ink ${
                        deptWrong ? 'bg-[#FFE8E8]' : 'bg-card'
                      }`}
                    >
                      {item.predicted_department}{' '}
                      <span className="font-mono font-bold">
                        ({(item.dept_confidence * 100).toFixed(1)}%)
                      </span>
                    </span>
                    <span
                      className={`px-2 py-0.5 border border-border rounded font-bold text-ink ${
                        prioWrong ? predPrioStyle.bgClass : 'bg-card'
                      }`}
                    >
                      {item.predicted_priority}{' '}
                      <span className="font-mono">
                        ({(item.priority_confidence * 100).toFixed(1)}%)
                      </span>
                    </span>
                  </div>

                  <p className="text-xs text-ink/85 leading-relaxed pt-1">
                    <strong className="text-ink">Analysis:</strong>{' '}
                    {item.analysis}
                  </p>
                </div>
              </article>
            )
          })}
        </div>
      </section>
    </div>
  )
}
