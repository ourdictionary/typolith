import type { LineStatus } from "./types";

export interface EditCommand {
  pageId: string;
  lineId: string;
  prevText: string;
  prevStatus: LineStatus;
  nextText: string;
  nextStatus: LineStatus;
}

export interface UndoRedoStack {
  past: EditCommand[];
  future: EditCommand[];
}

export function createUndoRedoStack(): UndoRedoStack {
  return { past: [], future: [] };
}

export function pushCommand(stack: UndoRedoStack, cmd: EditCommand, maxSize = 200): UndoRedoStack {
  if (cmd.prevText === cmd.nextText && cmd.prevStatus === cmd.nextStatus) {
    return stack;
  }
  const nextPast = [...stack.past, cmd];
  if (nextPast.length > maxSize) {
    nextPast.splice(0, nextPast.length - maxSize);
  }
  return {
    past: nextPast,
    future: [],
  };
}

export function popUndo(
  stack: UndoRedoStack
): { command: EditCommand | null; stack: UndoRedoStack } {
  if (stack.past.length === 0) {
    return { command: null, stack };
  }
  const command = stack.past[stack.past.length - 1];
  return {
    command,
    stack: {
      past: stack.past.slice(0, -1),
      future: [command, ...stack.future],
    },
  };
}

export function popRedo(
  stack: UndoRedoStack
): { command: EditCommand | null; stack: UndoRedoStack } {
  if (stack.future.length === 0) {
    return { command: null, stack };
  }
  const command = stack.future[0];
  return {
    command,
    stack: {
      past: [...stack.past, command],
      future: stack.future.slice(1),
    },
  };
}
