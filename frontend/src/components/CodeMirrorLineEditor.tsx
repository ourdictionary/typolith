import {
  defaultKeymap,
  history,
  historyKeymap,
} from "@codemirror/commands";
import { EditorState } from "@codemirror/state";
import { EditorView, keymap, placeholder as cmPlaceholder } from "@codemirror/view";
import { forwardRef, useEffect, useImperativeHandle, useRef } from "react";

export interface CodeMirrorLineEditorHandle {
  insertText: (snippet: string) => void;
  focus: () => void;
}

interface CodeMirrorLineEditorProps {
  value: string;
  placeholder?: string;
  onChange: (nextValue: string) => void;
  onSave: () => void;
  onConfirmAndNext: () => void;
  onPickOptical: () => void;
  onPickVlm: () => void;
  onNextFlagged: () => void;
}

export const CodeMirrorLineEditor = forwardRef<
  CodeMirrorLineEditorHandle,
  CodeMirrorLineEditorProps
>(function CodeMirrorLineEditor(
  {
    value,
    placeholder = "Текст строки в Unicode...",
    onChange,
    onSave,
    onConfirmAndNext,
    onPickOptical,
    onPickVlm,
    onNextFlagged,
  },
  ref
) {
  const hostRef = useRef<HTMLDivElement | null>(null);
  const viewRef = useRef<EditorView | null>(null);
  const suppressingExternalRef = useRef(false);

  const callbacksRef = useRef({
    onChange,
    onSave,
    onConfirmAndNext,
    onPickOptical,
    onPickVlm,
    onNextFlagged,
  });
  callbacksRef.current = {
    onChange,
    onSave,
    onConfirmAndNext,
    onPickOptical,
    onPickVlm,
    onNextFlagged,
  };

  useEffect(() => {
    if (!hostRef.current) return;

    const customKeys = keymap.of([
      {
        key: "Mod-Enter",
        run: () => {
          callbacksRef.current.onConfirmAndNext();
          return true;
        },
      },
      {
        key: "Mod-s",
        preventDefault: true,
        run: () => {
          callbacksRef.current.onSave();
          return true;
        },
      },
      {
        key: "Alt-1",
        preventDefault: true,
        run: () => {
          callbacksRef.current.onPickOptical();
          return true;
        },
      },
      {
        key: "Alt-2",
        preventDefault: true,
        run: () => {
          callbacksRef.current.onPickVlm();
          return true;
        },
      },
      {
        key: "F8",
        preventDefault: true,
        run: () => {
          callbacksRef.current.onNextFlagged();
          return true;
        },
      },
    ]);

    const theme = EditorView.theme({
      "&": {
        border: "1px solid #d4d4d8",
        borderRadius: "6px",
        backgroundColor: "#ffffff",
        fontSize: "17px",
      },
      "&.cm-focused": {
        outline: "2px solid #93c5fd",
        borderColor: "#2563eb",
      },
      ".cm-content": {
        fontFamily:
          '"Ponomar Unicode", "Monomakh Unicode", "Gentium Plus", "Noto Serif", serif',
        padding: "8px 10px",
        minHeight: "42px",
      },
      ".cm-line": {
        lineHeight: "1.45",
      },
    });

    const state = EditorState.create({
      doc: value,
      extensions: [
        customKeys,
        history(),
        keymap.of([...defaultKeymap, ...historyKeymap]),
        EditorView.lineWrapping,
        cmPlaceholder(placeholder),
        theme,
        EditorView.updateListener.of((update) => {
          if (update.docChanged && !suppressingExternalRef.current) {
            callbacksRef.current.onChange(update.state.doc.toString());
          }
        }),
      ],
    });

    const view = new EditorView({
      state,
      parent: hostRef.current,
    });
    viewRef.current = view;

    return () => {
      view.destroy();
      viewRef.current = null;
    };
  }, [placeholder]);

  useEffect(() => {
    const view = viewRef.current;
    if (!view) return;
    const current = view.state.doc.toString();
    if (current !== value) {
      suppressingExternalRef.current = true;
      view.dispatch({
        changes: { from: 0, to: current.length, insert: value },
      });
      suppressingExternalRef.current = false;
    }
  }, [value]);

  useImperativeHandle(
    ref,
    () => ({
      insertText(snippet: string) {
        const view = viewRef.current;
        if (!view) return;
        const { from, to } = view.state.selection.main;
        view.dispatch({
          changes: { from, to, insert: snippet },
          selection: { anchor: from + snippet.length },
        });
        view.focus();
      },
      focus() {
        viewRef.current?.focus();
      },
    }),
    []
  );

  return <div ref={hostRef} className="cm-line-host" />;
});
