import { useMemo, useRef } from 'react'
import { useGSAP } from '@gsap/react'
import gsap from 'gsap'
import { Highlighter } from 'lucide-react'
import { SIGNAL_SOURCE_STYLES } from '../lib/constants'
import type { SignalKeyword } from '../types/api'

gsap.registerPlugin(useGSAP)

interface KeywordHighlighterProps {
  cleanedText: string
  signalKeywords: SignalKeyword[]
  predictionRunId: number
}

interface TextSegment {
  type: 'text' | 'mark'
  value: string
  keyword?: SignalKeyword
}

function escapeRegExp(value: string): string {
  return value.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')
}

function buildHighlightedSegments(
  text: string,
  keywords: SignalKeyword[],
): TextSegment[] {
  const matchedKeywords = keywords
    .filter((kw) => kw.matched_in_text && kw.term.trim().length > 0)
    .sort((a, b) => b.term.length - a.term.length)

  if (!text || matchedKeywords.length === 0) {
    return [{ type: 'text', value: text }]
  }

  const lookup = new Map<string, SignalKeyword>()
  for (const kw of matchedKeywords) {
    const key = kw.term.toLowerCase()
    if (!lookup.has(key)) {
      lookup.set(key, kw)
    }
  }

  const pattern = Array.from(lookup.keys())
    .sort((a, b) => b.length - a.length)
    .map(escapeRegExp)
    .join('|')

  if (!pattern) {
    return [{ type: 'text', value: text }]
  }

  const regex = new RegExp(`\\b(${pattern})\\b`, 'gi')
  const segments: TextSegment[] = []
  let lastIndex = 0
  let match: RegExpExecArray | null = regex.exec(text)

  while (match !== null) {
    const start = match.index
    const matchedText = match[0]

    if (start > lastIndex) {
      segments.push({ type: 'text', value: text.slice(lastIndex, start) })
    }

    const kw = lookup.get(matchedText.toLowerCase())
    if (kw) {
      segments.push({ type: 'mark', value: matchedText, keyword: kw })
    } else {
      segments.push({ type: 'text', value: matchedText })
    }

    lastIndex = start + matchedText.length
    if (regex.lastIndex === start) {
      regex.lastIndex += 1
    }
    match = regex.exec(text)
  }

  if (lastIndex < text.length) {
    segments.push({ type: 'text', value: text.slice(lastIndex) })
  }

  return segments
}

export function KeywordHighlighter({
  cleanedText,
  signalKeywords,
  predictionRunId,
}: KeywordHighlighterProps) {
  const cardRef = useRef<HTMLElement | null>(null)

  const segments = useMemo(
    () => buildHighlightedSegments(cleanedText, signalKeywords),
    [cleanedText, signalKeywords],
  )

  const hasLiteralMatch = useMemo(
    () => segments.some((seg) => seg.type === 'mark'),
    [segments],
  )

  useGSAP(
    () => {
      const mm = gsap.matchMedia()
      mm.add('(prefers-reduced-motion: no-preference)', () => {
        gsap.from(cardRef.current, {
          y: 14,
          opacity: 0,
          duration: 0.38,
          delay: 0.1,
          ease: 'power3.out',
          clearProps: 'transform,opacity',
        })

        const marks = cardRef.current?.querySelectorAll('.signal-mark')
        if (marks && marks.length > 0) {
          gsap.fromTo(
            marks,
            { clipPath: 'inset(0 100% 0 0)', opacity: 0.4 },
            {
              clipPath: 'inset(0 0% 0 0)',
              opacity: 1,
              duration: 0.42,
              delay: 0.18,
              stagger: 0.04,
              ease: 'power2.out',
              clearProps: 'clipPath,opacity',
            },
          )
        }
      })
    },
    { scope: cardRef, dependencies: [predictionRunId] },
  )

  return (
    <section
      ref={cardRef}
      className="bg-card border-2 border-border rounded-lg p-5 shadow-[4px_4px_0px_#000000]"
      aria-label="Key Signal Words"
    >
      {/* Header + Legend */}
      <div className="flex flex-wrap items-center justify-between gap-3 mb-3.5">
        <div className="flex items-center gap-2">
          <Highlighter className="w-4 h-4 text-ink stroke-[2.25]" aria-hidden="true" />
          <h3 className="text-base font-bold text-ink">Key Signal Words</h3>
        </div>

        <div className="flex flex-wrap items-center gap-2.5 text-[11px] font-mono font-semibold text-ink">
          {(['department', 'priority', 'both'] as const).map((source) => (
            <span key={source} className="inline-flex items-center gap-1.5">
              <span
                className="w-3 h-3 rounded-[3px] border border-border inline-block shrink-0"
                style={{ backgroundColor: SIGNAL_SOURCE_STYLES[source].hex }}
                aria-hidden="true"
              />
              <span>{SIGNAL_SOURCE_STYLES[source].label}</span>
            </span>
          ))}
        </div>
      </div>

      {/* Inner Warm Cream Highlighted Text Box */}
      <div className="bg-[#FAF8F2] border-[1.5px] border-border rounded-md p-4 text-sm leading-relaxed text-ink">
        <p className="whitespace-pre-wrap break-words">
          {segments.map((segment, index) => {
            if (segment.type === 'mark' && segment.keyword) {
              const style = SIGNAL_SOURCE_STYLES[segment.keyword.source]
              return (
                <mark
                  key={`${index}-${segment.value}`}
                  className="signal-mark inline px-1 py-0.5 mx-[1px] rounded-[3px] border-b-2 border-border font-semibold text-ink"
                  style={{ backgroundColor: style.hex }}
                  title={`${style.label} signal · weight +${segment.keyword.score.toFixed(2)}`}
                >
                  {segment.value}
                </mark>
              )
            }
            return <span key={`${index}-txt`}>{segment.value}</span>
          })}
        </p>

        {!hasLiteralMatch && (
          <p className="mt-3 pt-2.5 border-t border-border/20 font-mono text-xs text-ink/70">
            No exact TF-IDF keyword tokens matched literally in the text — this
            prediction was guided primarily by full-sentence semantic meaning.
          </p>
        )}
      </div>

      {/* Top Signal Chips + Scores */}
      {signalKeywords.length > 0 && (
        <div className="mt-3.5 flex flex-wrap items-center gap-2">
          {signalKeywords.map((kw) => {
            const style = SIGNAL_SOURCE_STYLES[kw.source]
            return (
              <span
                key={`${kw.term}-${kw.source}`}
                className="inline-flex items-center gap-1.5 px-2.5 py-1 border-[1.5px] border-border rounded-md text-xs font-semibold text-ink"
                style={{ backgroundColor: style.hex }}
                title={
                  kw.matched_in_text
                    ? `Matched in ticket text (${style.label})`
                    : `Inferred lexical signal (${style.label})`
                }
              >
                <span>{kw.term}</span>
                <span className="font-mono text-[10px] font-bold px-1 py-0.2 bg-card/85 border border-border rounded">
                  {style.shortLabel} +{kw.score.toFixed(2)}
                </span>
              </span>
            )
          })}
        </div>
      )}
    </section>
  )
}
