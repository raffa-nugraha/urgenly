import { useMemo } from 'react'
import { TrendingUp } from 'lucide-react'
import {
  CartesianGrid,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'
import type { ThresholdTradeoffPoint } from '../types/api'

interface ThresholdTradeoffChartProps {
  curve: ThresholdTradeoffPoint[]
  defaultThreshold: number
  rawOverallAccuracy: number
}

interface ChartDatum {
  thresholdLabel: string
  thresholdPct: number
  accuracyPct: number | null
  automationPct: number
  autoCount: number
  manualCount: number
  deptAccPct: number | null
  prioAccPct: number | null
}

interface CustomTooltipProps {
  active?: boolean
  payload?: Array<{ payload?: ChartDatum }>
}

function TradeoffTooltip({ active, payload }: CustomTooltipProps) {
  if (!active || !payload || payload.length === 0) return null
  const datum = payload[0]?.payload
  if (!datum) return null

  return (
    <div className="bg-card border-2 border-border rounded-md p-3 shadow-[3px_3px_0px_#000000] font-mono text-xs text-ink space-y-1.5">
      <p className="font-bold border-b border-border/20 pb-1">
        Threshold: {datum.thresholdLabel}
      </p>
      <p className="flex items-center justify-between gap-4">
        <span className="text-[#0284C7] font-bold">Auto-Routed Acc:</span>
        <span className="font-bold">
          {datum.accuracyPct !== null
            ? `${datum.accuracyPct.toFixed(1)}%`
            : 'N/A (0 auto)'}
        </span>
      </p>
      <p className="flex items-center justify-between gap-4">
        <span className="font-bold">Automation Rate:</span>
        <span className="font-bold">{datum.automationPct.toFixed(1)}%</span>
      </p>
      <p className="text-[11px] text-ink/75 pt-1 border-t border-border/20">
        Auto: {datum.autoCount} · Manual: {datum.manualCount}
      </p>
    </div>
  )
}

export function ThresholdTradeoffChart({
  curve,
  defaultThreshold,
  rawOverallAccuracy,
}: ThresholdTradeoffChartProps) {
  const chartData = useMemo<ChartDatum[]>(
    () =>
      curve.map((pt) => {
        const thresholdPct = Math.round(pt.threshold * 100)
        return {
          thresholdLabel: `${thresholdPct}%`,
          thresholdPct,
          accuracyPct:
            pt.combined_accuracy_on_auto !== null
              ? Number((pt.combined_accuracy_on_auto * 100).toFixed(1))
              : null,
          automationPct: Number((pt.automation_rate * 100).toFixed(1)),
          autoCount: pt.auto_routed_count,
          manualCount: pt.manual_review_count,
          deptAccPct:
            pt.dept_accuracy_on_auto !== null
              ? Number((pt.dept_accuracy_on_auto * 100).toFixed(1))
              : null,
          prioAccPct:
            pt.priority_accuracy_on_auto !== null
              ? Number((pt.priority_accuracy_on_auto * 100).toFixed(1))
              : null,
        }
      }),
    [curve],
  )

  const defaultPct = Math.round(defaultThreshold * 100)
  const defaultPoint = chartData.find((d) => d.thresholdPct === defaultPct)

  return (
    <section
      className="bench-viz-card bg-card border-2 border-border rounded-lg p-5 shadow-[4px_4px_0px_#000000] flex flex-col justify-between gap-4"
      aria-label="Automation vs. Accuracy Trade-off"
    >
      {/* Header + Manual Legend */}
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <div className="flex items-center gap-2">
            <TrendingUp
              className="w-4 h-4 text-ink stroke-[2.25]"
              aria-hidden="true"
            />
            <h3 className="text-base font-bold text-ink">
              Automation vs. Accuracy Trade-off
            </h3>
          </div>
          <p className="font-mono text-[11px] text-ink/70 mt-0.5">
            Locked test-set curve across thresholds 50%–95%
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-3 font-mono text-[11px] font-bold text-ink">
          <span className="inline-flex items-center gap-1.5">
            <span
              className="w-4 h-1 bg-[#0284C7] inline-block border border-border"
              aria-hidden="true"
            />
            <span>Auto-Routed Acc %</span>
          </span>
          <span className="inline-flex items-center gap-1.5">
            <span
              className="w-4 h-1 bg-ink inline-block"
              aria-hidden="true"
            />
            <span>Automation Rate %</span>
          </span>
        </div>
      </div>

      {/* Recharts LineChart */}
      <div className="w-full h-[300px]">
        <ResponsiveContainer width="100%" height={300}>
          <LineChart
            data={chartData}
            margin={{ top: 18, right: 16, left: -8, bottom: 8 }}
          >
            <CartesianGrid
              stroke="#000000"
              strokeOpacity={0.14}
              strokeDasharray="3 3"
            />
            <XAxis
              dataKey="thresholdLabel"
              tick={{
                fill: '#000000',
                fontSize: 11,
                fontFamily: 'JetBrains Mono, monospace',
                fontWeight: 600,
              }}
              stroke="#000000"
              strokeWidth={1.5}
            />
            <YAxis
              domain={[0, 100]}
              tickFormatter={(v: number) => `${v}%`}
              tick={{
                fill: '#000000',
                fontSize: 11,
                fontFamily: 'JetBrains Mono, monospace',
                fontWeight: 600,
              }}
              stroke="#000000"
              strokeWidth={1.5}
            />
            <Tooltip content={<TradeoffTooltip />} />

            <ReferenceLine
              x={`${defaultPct}%`}
              stroke="#000000"
              strokeWidth={2}
              strokeDasharray="5 4"
              label={{
                value: `${defaultPct}% default`,
                position: 'top',
                fill: '#000000',
                fontSize: 11,
                fontFamily: 'JetBrains Mono, monospace',
                fontWeight: 700,
              }}
            />

            <Line
              type="monotone"
              dataKey="accuracyPct"
              name="Auto-Routed Accuracy %"
              stroke="#0284C7"
              strokeWidth={3}
              connectNulls={false}
              dot={{
                r: 4,
                fill: '#38BDF8',
                stroke: '#000000',
                strokeWidth: 1.5,
              }}
              activeDot={{
                r: 6,
                fill: '#38BDF8',
                stroke: '#000000',
                strokeWidth: 2,
              }}
            />

            <Line
              type="monotone"
              dataKey="automationPct"
              name="Automation Rate %"
              stroke="#000000"
              strokeWidth={3}
              dot={{
                r: 4,
                fill: '#FFFFFF',
                stroke: '#000000',
                strokeWidth: 1.5,
              }}
              activeDot={{
                r: 6,
                fill: '#FFC900',
                stroke: '#000000',
                strokeWidth: 2,
              }}
            />
          </LineChart>
        </ResponsiveContainer>
      </div>

      {/* 1-Line Confidence Gate Insight Note */}
      <p className="pt-2 border-t border-border/20 text-xs text-ink/80 leading-relaxed">
        <strong className="text-ink">Confidence Gate impact:</strong> At the{' '}
        <span className="font-mono font-bold">{defaultPct}%</span> default gate,
        auto-routed accuracy jumps from{' '}
        <span className="font-mono font-bold">
          {(rawOverallAccuracy * 100).toFixed(1)}%
        </span>{' '}
        raw accuracy to{' '}
        <span className="font-mono font-bold">
          {defaultPoint?.accuracyPct !== null &&
          defaultPoint?.accuracyPct !== undefined
            ? `${defaultPoint.accuracyPct.toFixed(1)}%`
            : 'N/A'}
        </span>{' '}
        ({defaultPoint?.autoCount ?? 0} auto-routed tickets); at{' '}
        <span className="font-mono font-bold">95%</span>, 0 tickets pass
        auto-routing so accuracy is intentionally omitted (not zero).
      </p>
    </section>
  )
}
