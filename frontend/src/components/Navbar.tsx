import { RefreshCw, Zap } from 'lucide-react'
import { NAV_TABS } from '../lib/constants'
import type { ApiConnectionStatus, AppRoute } from '../types/api'

interface NavbarProps {
  activeRoute: AppRoute
  onNavigate: (route: AppRoute) => void
  apiStatus: ApiConnectionStatus
  onRetryHealth: () => void
}

export function Navbar({
  activeRoute,
  onNavigate,
  apiStatus,
  onRetryHealth,
}: NavbarProps) {
  return (
    <header className="sticky top-0 z-30 w-full bg-card border-b-2 border-border">
      <div className="max-w-7xl mx-auto px-4 sm:px-6 py-3 flex flex-wrap items-center justify-between gap-3">
        {/* Left: Brand Logo & Wordmark */}
        <button
          type="button"
          onClick={() => onNavigate('tester')}
          className="inline-flex items-center gap-3 text-left cursor-pointer group focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-border"
        >
          <span className="w-10 h-10 bg-primary border-2 border-border rounded-md shadow-[2px_2px_0px_#000000] flex items-center justify-center shrink-0 transition-transform duration-100 group-active:translate-x-[2px] group-active:translate-y-[2px] group-active:shadow-none">
            <Zap className="w-5 h-5 text-ink stroke-[2.5]" aria-hidden="true" />
          </span>
          <span className="flex flex-col leading-none">
            <span className="text-xl font-bold tracking-tight text-ink">
              Urgenly
            </span>
            <span className="text-[11px] font-medium text-ink/70 mt-0.5">
              Smart Helpdesk Triage
            </span>
          </span>
        </button>

        {/* Center: 3 Navigation Tabs */}
        <nav
          aria-label="Primary navigation"
          className="flex items-center gap-2 order-3 md:order-2 w-full md:w-auto justify-center"
        >
          {NAV_TABS.map((tab) => {
            const isActive = activeRoute === tab.id
            return (
              <button
                key={tab.id}
                type="button"
                aria-current={isActive ? 'page' : undefined}
                onClick={() => onNavigate(tab.id)}
                className={
                  isActive
                    ? 'px-3.5 py-2 text-xs sm:text-sm font-bold border-2 border-border rounded-md bg-primary text-ink shadow-[2px_2px_0px_#000000] cursor-pointer'
                    : 'px-3.5 py-2 text-xs sm:text-sm font-semibold border-2 border-border rounded-md bg-card text-ink brutal-press-sm cursor-pointer hover:bg-canvas'
                }
              >
                {tab.label}
              </button>
            )
          })}
        </nav>

        {/* Right: Live API Health Badge */}
        <div className="order-2 md:order-3">
          {apiStatus === 'online' && (
            <div
              role="status"
              className="inline-flex items-center gap-2 px-3 py-1.5 bg-auto-routed border-2 border-border rounded-md font-mono text-xs font-semibold text-ink shadow-[2px_2px_0px_#000000]"
            >
              <span
                className="w-2 h-2 rounded-full bg-ink shrink-0"
                aria-hidden="true"
              />
              <span>API Online · Model Ready</span>
            </div>
          )}

          {apiStatus === 'connecting' && (
            <div
              role="status"
              className="inline-flex items-center gap-2 px-3 py-1.5 bg-medium border-2 border-border rounded-md font-mono text-xs font-semibold text-ink shadow-[2px_2px_0px_#000000]"
            >
              <RefreshCw
                className="w-3.5 h-3.5 animate-spin shrink-0"
                aria-hidden="true"
              />
              <span>Connecting...</span>
            </div>
          )}

          {apiStatus === 'offline' && (
            <button
              type="button"
              onClick={onRetryHealth}
              className="inline-flex items-center gap-2 px-3 py-1.5 bg-critical border-2 border-border rounded-md font-mono text-xs font-semibold text-ink shadow-[2px_2px_0px_#000000] brutal-press-sm cursor-pointer"
              title="Click to check FastAPI connection again"
            >
              <RefreshCw className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
              <span>API Offline — Retry</span>
            </button>
          )}
        </div>
      </div>
    </header>
  )
}
