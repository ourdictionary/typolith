import type { ColorSpan, LineStatus, PageStatus, TextRegion } from "./types";

export type EditCommand =
  | {
      kind: "line";
      pageId: string;
      lineId: string;
      prevText: string;
      prevStatus: LineStatus;
      prevStyles: ColorSpan[];
      nextText: string;
      nextStatus: LineStatus;
      nextStyles: ColorSpan[];
    }
  | {
      kind: "page";
      pageId: string;
      label: string;
      prevRegions: TextRegion[];
      prevPageStatus: PageStatus;
      nextRegions: TextRegion[];
      nextPageStatus: PageStatus;
      focusLineId?: string | null;
    };

export interface UndoRedoStack {
  past: EditCommand[];
  future: EditCommand[];
}

export function createUndoRedoStack(): UndoRedoStack {
  return { past: [], future: [] };
}

export function pushCommand(stack: UndoRedoStack, cmd: EditCommand, maxSize = 100): UndoRedoStack {
  if (
    cmd.kind === "line" &&
    cmd.prevText === cmd.nextText &&
    cmd.prevStatus === cmd.nextStatus &&
    JSON.stringify(cmd.prevStyles) === JSON.stringify(cmd.nextStyles)
  ) {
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
