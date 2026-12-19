import type {
  AppRoute,
  PriorityLevel,
  RoutingStatus,
  SignalSource,
} from '../types/api'

export const DEFAULT_THRESHOLD = 0.65
export const MIN_THRESHOLD = 0.5
export const MAX_THRESHOLD = 0.95

export const PRIORITY_ORDER: readonly PriorityLevel[] = [
  'Critical',
  'High',
  'Medium',
  'Low',
]

export interface PriorityVisualStyle {
  hex: string
  bgClass: string
  label: string
}

export const PRIORITY_STYLES: Record<PriorityLevel, PriorityVisualStyle> = {
  Critical: {
    hex: '#FF6B6B',
    bgClass: 'bg-critical',
    label: 'Critical',
  },
  High: {
    hex: '#FFA94D',
    bgClass: 'bg-high',
    label: 'High',
  },
  Medium: {
    hex: '#FFC900',
    bgClass: 'bg-medium',
    label: 'Medium',
  },
  Low: {
    hex: '#E5E5E0',
    bgClass: 'bg-low',
    label: 'Low',
  },
}

export function getPriorityStyle(priority: string): PriorityVisualStyle {
  if (priority in PRIORITY_STYLES) {
    return PRIORITY_STYLES[priority as PriorityLevel]
  }
  return PRIORITY_STYLES.Low
}

export interface RoutingVisualStyle {
  hex: string
  bgClass: string
  label: string
  summary: string
}

export const ROUTING_STYLES: Record<RoutingStatus, RoutingVisualStyle> = {
  auto_routed: {
    hex: '#74F2B3',
    bgClass: 'bg-auto-routed',
    label: 'Auto-Routed',
    summary: 'Both predictions clear the confidence gate',
  },
  manual_review: {
    hex: '#FFC900',
    bgClass: 'bg-manual-review',
    label: 'Needs Manual Review',
    summary: 'Flagged for a human triage agent',
  },
}

export interface SignalSourceVisualStyle {
  hex: string
  label: string
  shortLabel: string
}

export const SIGNAL_SOURCE_STYLES: Record<SignalSource, SignalSourceVisualStyle> = {
  department: {
    hex: '#BAE6FD',
    label: 'Department',
    shortLabel: 'DEPT',
  },
  priority: {
    hex: '#FFB4B4',
    label: 'Priority',
    shortLabel: 'PRIO',
  },
  both: {
    hex: '#FFE066',
    label: 'Both',
    shortLabel: 'BOTH',
  },
}

export interface NavTabConfig {
  id: AppRoute
  label: string
  path: string
}

export const NAV_TABS: readonly NavTabConfig[] = [
  { id: 'tester', label: 'Live Tester', path: '/' },
  { id: 'batch', label: 'Batch Queue', path: '/batch' },
  { id: 'benchmark', label: 'Model Benchmark', path: '/benchmark' },
]

export function routeFromPathname(pathname: string): AppRoute {
  const normalized = pathname.replace(/\/+$/, '') || '/'
  if (normalized === '/batch') return 'batch'
  if (normalized === '/benchmark') return 'benchmark'
  return 'tester'
}

export function pathnameFromRoute(route: AppRoute): string {
  const match = NAV_TABS.find((tab) => tab.id === route)
  return match ? match.path : '/'
}
