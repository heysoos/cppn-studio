// A short message at the foot of the canvas. Info closes by itself or on a click, as a
// notification does; an error stays until Dismiss, so it is not missed, and a merge under way until it is done.
import { useEffect } from "react";
import { helpAttrs } from "../kit/help";
import { KeyText } from "../kit/keyText";
import { MERGING, useApp } from "../state/store";

type Message = { text: string; kind: "error" | "info" };

export function ToastBox({ message, onClose }: { message: Message; onClose: () => void }) {
  if (message.kind === "error")
    return (
      <div className="toast" data-kind="error" role="alert">
        <span>
          <KeyText text={message.text} />
        </span>
        <button type="button" onClick={onClose}>
          Dismiss
        </button>
      </div>
    );
  return (
    <div
      className="toast"
      data-kind="info"
      role="status"
      {...helpAttrs("Message", "Closes by itself after a few seconds.", "Click closes it")}
      onClick={() => {
        if (!window.getSelection()?.toString()) onClose(); // selecting its text to copy does not close it
      }}
    >
      <span>
        <KeyText text={message.text} />
      </span>
    </div>
  );
}

export function Toast() {
  const message = useApp((s) => s.message);
  const clear = useApp((s) => s.clearMessage);
  useEffect(() => {
    if (!message || message.kind === "error" || message.text.startsWith(MERGING)) return;
    const timer = window.setTimeout(clear, 5000);
    return () => window.clearTimeout(timer);
  }, [message, clear]);
  return message ? <ToastBox message={message} onClose={clear} /> : null;
}
