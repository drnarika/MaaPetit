import { useCallback, useEffect, useRef, useState } from 'react';
import { useTranslation } from 'react-i18next';
import { useAppStore } from '@/stores/appStore';
import type { Instance } from '@/types/interface';
import type { AutoConnectPhase, TaskStartHandler, TaskStartOptions } from '@/services/taskStartService';
import {
  isQueueLoopEnabled,
  normalizeQueueLoopCount,
  shouldContinueQueueLoop,
} from '@/utils/queueLoop';

interface QueueLoopEntry {
  round: number;
  total: number;
}

interface UseToolbarQueueLoopOptions {
  instances: Instance[];
  instanceTaskStatus: Record<string, string | null>;
  startTasksForInstance: TaskStartHandler;
  setAutoConnectPhase: (phase: AutoConnectPhase) => void;
}

export function useToolbarQueueLoop({
  instances,
  instanceTaskStatus,
  startTasksForInstance,
  setAutoConnectPhase,
}: UseToolbarQueueLoopOptions) {
  const { t } = useTranslation();
  const addLog = useAppStore((state) => state.addLog);
  const [queueLoopState, setQueueLoopState] = useState<Record<string, QueueLoopEntry>>({});
  const queueLoopRef = useRef<Record<string, QueueLoopEntry>>({});
  const queueLoopTimersRef = useRef<Record<string, ReturnType<typeof setTimeout>>>({});
  const prevRunningMapRef = useRef<Record<string, boolean>>({});
  const startRef = useRef(startTasksForInstance);
  startRef.current = startTasksForInstance;
  const addLogRef = useRef(addLog);
  addLogRef.current = addLog;
  const tRef = useRef(t);
  tRef.current = t;

  const clearQueueLoop = useCallback((targetId: string) => {
    const timer = queueLoopTimersRef.current[targetId];
    if (timer) {
      clearTimeout(timer);
      delete queueLoopTimersRef.current[targetId];
    }
    if (queueLoopRef.current[targetId]) {
      delete queueLoopRef.current[targetId];
      setQueueLoopState((prev) => {
        if (!(targetId in prev)) return prev;
        const next = { ...prev };
        delete next[targetId];
        return next;
      });
    }
  }, []);

  useEffect(() => {
    return () => {
      Object.values(queueLoopTimersRef.current).forEach((timer) => clearTimeout(timer));
      queueLoopTimersRef.current = {};
    };
  }, []);

  const onTasksSubmitted = useCallback(
    (targetInstance: Instance, options?: TaskStartOptions) => {
      if (options?.preserveQueueLoop) return;
      const targetId = targetInstance.id;
      const loopTotal = normalizeQueueLoopCount(targetInstance.queueLoopCount);
      if (!options?.singleTaskId && !options?.startFromTaskId && isQueueLoopEnabled(loopTotal)) {
        const entry = { round: 1, total: loopTotal };
        queueLoopRef.current[targetId] = entry;
        setQueueLoopState((prev) => ({ ...prev, [targetId]: entry }));
      } else {
        clearQueueLoop(targetId);
      }
    },
    [clearQueueLoop],
  );

  // 监听任务队列完成，驱动工作流队列循环
  useEffect(() => {
    for (const inst of instances) {
      const wasRunning = prevRunningMapRef.current[inst.id] ?? false;
      prevRunningMapRef.current[inst.id] = inst.isRunning;
      if (!wasRunning || inst.isRunning) continue;

      const activeLoop = queueLoopRef.current[inst.id];
      if (!activeLoop) continue;

      const status = instanceTaskStatus[inst.id];
      if (status === 'Succeeded' && shouldContinueQueueLoop(activeLoop.round, activeLoop.total)) {
        const nextRound = activeLoop.round + 1;
        const nextEntry = { round: nextRound, total: activeLoop.total };
        queueLoopRef.current[inst.id] = nextEntry;
        setQueueLoopState((prev) => ({ ...prev, [inst.id]: nextEntry }));

        const totalLabel = activeLoop.total === 0 ? '∞' : String(activeLoop.total);
        addLogRef.current(inst.id, {
          type: 'info',
          message: tRef.current('taskList.queueLoopNextRound', {
            round: nextRound,
            total: totalLabel,
          }),
        });

        const existingTimer = queueLoopTimersRef.current[inst.id];
        if (existingTimer) clearTimeout(existingTimer);
        queueLoopTimersRef.current[inst.id] = setTimeout(() => {
          delete queueLoopTimersRef.current[inst.id];
          if (!queueLoopRef.current[inst.id]) return;
          const fresh = useAppStore.getState().instances.find((item) => item.id === inst.id);
          if (!fresh || fresh.isRunning) return;
          void startRef
            .current(fresh, {
              preserveQueueLoop: true,
              onPhaseChange: setAutoConnectPhase,
            })
            .then((outcome) => {
              if (outcome !== 'started') {
                clearQueueLoop(inst.id);
              }
            });
        }, 1200);
      } else {
        if (status === 'Succeeded' && activeLoop.total > 1) {
          addLogRef.current(inst.id, {
            type: 'success',
            message: tRef.current('taskList.queueLoopCompleted', { total: activeLoop.total }),
          });
        }
        clearQueueLoop(inst.id);
      }
    }
  }, [instances, instanceTaskStatus, clearQueueLoop, setAutoConnectPhase]);

  return {
    queueLoopState,
    clearQueueLoop,
    onTasksSubmitted,
  };
}
