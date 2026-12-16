import { describe, expect, it } from 'vitest';
import {
  formatQueueLoopBadge,
  isQueueLoopEnabled,
  nextQueueLoopCount,
  normalizeQueueLoopCount,
  shouldContinueQueueLoop,
} from '@/utils/queueLoop';

describe('queueLoop helpers', () => {
  it('normalizes invalid or out-of-range values safely', () => {
    expect(normalizeQueueLoopCount(undefined)).toBe(1);
    expect(normalizeQueueLoopCount(null)).toBe(1);
    expect(normalizeQueueLoopCount(-5)).toBe(1);
    expect(normalizeQueueLoopCount(0)).toBe(0);
    expect(normalizeQueueLoopCount(3.9)).toBe(3);
    expect(normalizeQueueLoopCount(5000)).toBe(999);
  });

  it('cycles through loop presets cleanly', () => {
    expect(nextQueueLoopCount(1)).toBe(2);
    expect(nextQueueLoopCount(2)).toBe(3);
    expect(nextQueueLoopCount(3)).toBe(5);
    expect(nextQueueLoopCount(5)).toBe(10);
    expect(nextQueueLoopCount(10)).toBe(0);
    expect(nextQueueLoopCount(0)).toBe(1);
  });

  it('computes enabled state, continuation, and badges', () => {
    expect(isQueueLoopEnabled(1)).toBe(false);
    expect(isQueueLoopEnabled(2)).toBe(true);
    expect(isQueueLoopEnabled(0)).toBe(true);

    expect(shouldContinueQueueLoop(1, 1)).toBe(false);
    expect(shouldContinueQueueLoop(1, 3)).toBe(true);
    expect(shouldContinueQueueLoop(3, 3)).toBe(false);
    expect(shouldContinueQueueLoop(99, 0)).toBe(true);

    expect(formatQueueLoopBadge(1)).toBeNull();
    expect(formatQueueLoopBadge(5)).toBe('×5');
    expect(formatQueueLoopBadge(5, 2)).toBe('2/5');
    expect(formatQueueLoopBadge(0)).toBe('∞');
    expect(formatQueueLoopBadge(0, 4)).toBe('#4/∞');
  });
});
