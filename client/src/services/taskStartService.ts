import type { Instance } from '@/types/interface';
import type { TaskRunFilterOptions } from '@/utils/taskRunFilter';

export type AutoConnectPhase = 'idle' | 'searching' | 'connecting' | 'loading_resource';

export interface DesktopStartupQueue {
  instanceId: string;
  selected: [id: string, taskName: string][];
}

interface LaunchOptions {
  /** One-shot desktop handoff for a saved queue with client-defined tasks. */
  desktopStartup?: boolean;
}

export interface TaskStartOptions extends TaskRunFilterOptions, LaunchOptions {
  /** 自动连接阶段变化回调（用于 UI 状态更新） */
  onPhaseChange?: (phase: AutoConnectPhase) => void;
  /** 内部循环续跑标记：保留当前轮次计数，不重置循环状态 */
  preserveQueueLoop?: boolean;
}

/**
 * 启动结果三态：真正开始 / 启动失败 / 用户取消（前置动作被中断等）。
 * 取消与失败必须区分，否则「用户中断不通知」的规则会被破坏。
 */
export type TaskStartOutcome = 'started' | 'failed' | 'cancelled';

/**
 * 供远程/自动化入口使用的结构化启动结果。
 * 与手动启动共用 preflight 和权限检查，但不在界面上弹窗等待用户。
 */
export type TaskStartRequestOutcome =
  | { status: 'started' }
  | { status: 'cancelled' }
  | {
      status: 'failed';
      reason: 'preflight' | 'permission' | 'busy' | 'missing' | 'unavailable' | 'start';
    };

export type TaskStartHandler = (
  instance: Instance,
  options?: TaskStartOptions,
) => Promise<TaskStartOutcome>;

export interface TaskStartRequestOptions extends LaunchOptions {
  /** Bot request id carried through preflight so execution can be claimed once. */
  requestId?: string;
}

export type TaskStartRequestHandler = (
  instance: Instance,
  options?: TaskStartRequestOptions,
) => Promise<TaskStartRequestOutcome>;

let handler: TaskStartHandler | null = null;
let requestHandler: TaskStartRequestHandler | null = null;
let requestHandlerWaiters: Array<(handler: TaskStartRequestHandler | null) => void> = [];

function waitForRequestHandler(timeoutMs = 3000): Promise<TaskStartRequestHandler | null> {
  if (requestHandler) return Promise.resolve(requestHandler);
  return new Promise((resolve) => {
    let settled = false;
    const settle = (handler: TaskStartRequestHandler | null) => {
      if (settled) return;
      settled = true;
      clearTimeout(timer);
      resolve(handler);
    };
    const timer = setTimeout(() => settle(null), timeoutMs);
    requestHandlerWaiters.push(settle);
  });
}

export const taskStartService = {
  setHandler(fn: TaskStartHandler | null) {
    handler = fn;
  },

  setRequestHandler(fn: TaskStartRequestHandler | null) {
    requestHandler = fn;
    if (fn) {
      const waiters = requestHandlerWaiters;
      requestHandlerWaiters = [];
      waiters.forEach((settle) => settle(fn));
    }
  },

  async start(instance: Instance, options?: TaskStartOptions): Promise<TaskStartOutcome> {
    if (!handler) return 'failed';
    return handler(instance, options);
  },

  async startDesktopStartup(
    instances: Instance[],
    queue: DesktopStartupQueue,
    setPending: (pending: boolean) => void,
  ): Promise<TaskStartRequestOutcome> {
    const target = instances.find((instance) => instance.id === queue.instanceId);
    if (!target || !queue.selected.length) return { status: 'failed', reason: 'missing' };
    // Use the host's controller-specific selection for both preflight and submission.
    const selectedTasks = [];
    for (const [id, name] of queue.selected) {
      const task = target.selectedTasks.find((t) => t.id === id);
      if (task?.taskName !== name) return { status: 'failed', reason: 'missing' };
      selectedTasks.push({ ...task, enabled: true });
    }
    setPending(true);
    try {
      return await taskStartService.startWithPreflight({ ...target, selectedTasks }, { desktopStartup: true });
    } finally {
      setPending(false);
    }
  },

  async startWithPreflight(
    instance: Instance,
    options?: TaskStartRequestOptions,
  ): Promise<TaskStartRequestOutcome> {
    // The event listener may switch pages first; the Toolbar registers its
    // handler during the following React commit.
    const ready = requestHandler ?? (await waitForRequestHandler());
    if (!ready) return { status: 'failed', reason: 'unavailable' };
    return ready(instance, options);
  },
};
