/** Workflow queue loop presets & helpers (1 = single run, >1 = N rounds, 0 = infinite). */

export const QUEUE_LOOP_PRESETS = [1, 2, 3, 5, 10, 0] as const;

export function normalizeQueueLoopCount(raw: unknown): number {
  if (typeof raw !== 'number' || !Number.isFinite(raw)) return 1;
  const n = Math.trunc(raw);
  if (n === 0) return 0;
  if (n < 1) return 1;
  return Math.min(999, n);
}

export function nextQueueLoopCount(current: unknown): number {
  const normalized = normalizeQueueLoopCount(current);
  const idx = QUEUE_LOOP_PRESETS.indexOf(normalized as (typeof QUEUE_LOOP_PRESETS)[number]);
  if (idx === -1) return QUEUE_LOOP_PRESETS[0];
  return QUEUE_LOOP_PRESETS[(idx + 1) % QUEUE_LOOP_PRESETS.length];
}

export function isQueueLoopEnabled(count: unknown): boolean {
  const n = normalizeQueueLoopCount(count);
  return n === 0 || n > 1;
}

export function shouldContinueQueueLoop(completedRound: number, total: number): boolean {
  const normTotal = normalizeQueueLoopCount(total);
  if (normTotal === 0) return true;
  return completedRound < normTotal;
}

export function formatQueueLoopBadge(count: unknown, activeRound?: number): string | null {
  const total = normalizeQueueLoopCount(count);
  if (total === 1) return null;
  if (activeRound && activeRound > 0) {
    return total === 0 ? `#${activeRound}/∞` : `${activeRound}/${total}`;
  }
  return total === 0 ? '∞' : `×${total}`;
}
