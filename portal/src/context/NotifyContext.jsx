import { createContext, useCallback, useContext, useEffect, useMemo, useRef, useState } from 'react';
import { CheckCircle2, AlertCircle, AlertTriangle, Info, X, Loader2 } from 'lucide-react';
import '../components/UI/Notify.css';

/**
 * In-app replacement for window.alert / confirm / prompt.
 *
 *   const { toast, confirm, prompt } = useNotify();
 *   toast.success('Saved!');
 *   if (await confirm({ title: 'Delete report?', danger: true })) { ... }
 *   const title = await prompt({ title: 'Report title', defaultValue: 'My report' });
 */

const NotifyContext = createContext(null);

const TOAST_ICONS = {
  success: CheckCircle2,
  error: AlertCircle,
  warning: AlertTriangle,
  info: Info,
  loading: Loader2,
};

const TOAST_DURATION_MS = 4000;

function defaultDuration(type) {
  if (type === 'loading') return Infinity; // stays until updated
  if (type === 'error') return 6000;
  return TOAST_DURATION_MS;
}

let toastCounter = 0;

function Toast({ toast, onClose }) {
  const Icon = TOAST_ICONS[toast.type] || Info;

  useEffect(() => {
    if (!Number.isFinite(toast.duration)) return undefined; // loading toasts stay until updated
    const timer = setTimeout(() => onClose(toast.id), toast.duration);
    return () => clearTimeout(timer);
  }, [toast.id, toast.duration, toast.type, onClose]);

  return (
    <div className={`notify-toast notify-toast-${toast.type}`} role={toast.type === 'error' ? 'alert' : 'status'}>
      <Icon size={18} className={`notify-toast-icon ${toast.type === 'loading' ? 'notify-spin' : ''}`} />
      <div className="notify-toast-message">
        {toast.title && <div className="notify-toast-title">{toast.title}</div>}
        <div>{toast.message}</div>
      </div>
      <button className="notify-toast-close" onClick={() => onClose(toast.id)} aria-label="Dismiss notification">
        <X size={14} />
      </button>
    </div>
  );
}

function Dialog({ dialog, onClose }) {
  const [value, setValue] = useState(dialog.defaultValue ?? '');
  const inputRef = useRef(null);
  const confirmRef = useRef(null);
  const isPrompt = dialog.kind === 'prompt';

  useEffect(() => {
    if (isPrompt) {
      inputRef.current?.focus();
      inputRef.current?.select();
    } else {
      confirmRef.current?.focus();
    }
  }, [isPrompt]);

  useEffect(() => {
    const onKey = (e) => {
      if (e.key === 'Escape') onClose(isPrompt ? null : false);
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [onClose, isPrompt]);

  const submit = (e) => {
    e?.preventDefault();
    if (isPrompt) {
      const trimmed = value.trim();
      if (!trimmed) return;
      onClose(trimmed);
    } else {
      onClose(true);
    }
  };

  const Icon = dialog.danger ? AlertTriangle : isPrompt ? Info : AlertCircle;

  return (
    <div className="notify-overlay" onMouseDown={() => onClose(isPrompt ? null : false)}>
      <form
        className="notify-dialog"
        role="dialog"
        aria-modal="true"
        aria-labelledby="notify-dialog-title"
        onMouseDown={(e) => e.stopPropagation()}
        onSubmit={submit}
      >
        <div className={`notify-dialog-icon ${dialog.danger ? 'danger' : ''}`}>
          <Icon size={22} />
        </div>
        <h3 id="notify-dialog-title" className="notify-dialog-title">{dialog.title}</h3>
        {dialog.message && <p className="notify-dialog-message">{dialog.message}</p>}

        {isPrompt && (
          <input
            ref={inputRef}
            className="notify-dialog-input"
            value={value}
            placeholder={dialog.placeholder || ''}
            onChange={(e) => setValue(e.target.value)}
            maxLength={dialog.maxLength || 120}
          />
        )}

        <div className="notify-dialog-actions">
          <button type="button" className="notify-btn notify-btn-cancel" onClick={() => onClose(isPrompt ? null : false)}>
            {dialog.cancelText || 'Cancel'}
          </button>
          <button
            ref={confirmRef}
            type="submit"
            className={`notify-btn ${dialog.danger ? 'notify-btn-danger' : 'notify-btn-primary'}`}
            disabled={isPrompt && !value.trim()}
          >
            {dialog.confirmText || (isPrompt ? 'Save' : 'Confirm')}
          </button>
        </div>
      </form>
    </div>
  );
}

export function NotifyProvider({ children }) {
  const [toasts, setToasts] = useState([]);
  const [dialog, setDialog] = useState(null);

  const removeToast = useCallback((id) => {
    setToasts((prev) => prev.filter((t) => t.id !== id));
  }, []);

  const showToast = useCallback((type, message, duration, title) => {
    const id = ++toastCounter;
    setToasts((prev) => [...prev.slice(-4), { id, type, message, title, duration: duration ?? defaultDuration(type) }]);
    return id;
  }, []);

  /** Turn an existing toast (usually a loading one) into a success/error/info toast. */
  const updateToast = useCallback((id, type, message, duration, title) => {
    setToasts((prev) => {
      if (!prev.some((t) => t.id === id)) {
        return [...prev.slice(-4), { id, type, message, title, duration: duration ?? defaultDuration(type) }];
      }
      return prev.map((t) => (t.id === id
        ? { ...t, type, message, title, duration: duration ?? defaultDuration(type) }
        : t));
    });
  }, []);

  /**
   * Run an action with live feedback:
   *   await toast.task(() => doWork(), { loading: 'Downloading…', success: 'Done', error: 'Failed' })
   * - A spinner toast is shown right away (and painted before heavy synchronous work starts).
   * - If the action throws or returns `false`, the toast becomes an error.
   * - `success` / `error` can be strings or functions receiving the result / error.
   */
  const runTask = useCallback(async (action, { loading, success, error, title } = {}) => {
    const id = showToast('loading', loading || 'Working…', undefined, title);
    await new Promise((r) => setTimeout(r, 60)); // let the spinner render first
    const fail = (err) => {
      // Prefer the server's message (e.g. "Report not found"), then the caller's fallback text
      const msg = typeof error === 'function' ? error(err) : (err?.message || error);
      updateToast(id, 'error', msg || 'Something went wrong.', undefined, title);
      return undefined;
    };
    try {
      const result = await action();
      if (result === false) return fail(null);
      const msg = typeof success === 'function' ? success(result) : success;
      updateToast(id, 'success', msg || 'Done.', undefined, title);
      return result;
    } catch (err) {
      return fail(err);
    }
  }, [showToast, updateToast]);

  const toast = useMemo(() => ({
    success: (msg, d) => showToast('success', msg, d),
    error: (msg, d) => showToast('error', msg, d),
    warning: (msg, d) => showToast('warning', msg, d),
    info: (msg, d) => showToast('info', msg, d),
    loading: (msg) => showToast('loading', msg),
    update: updateToast,
    dismiss: removeToast,
    task: runTask,
  }), [showToast, updateToast, removeToast, runTask]);

  const openDialog = useCallback((kind, options) => new Promise((resolve) => {
    const opts = typeof options === 'string' ? { title: options } : options;
    setDialog({ ...opts, kind, resolve });
  }), []);

  const confirm = useCallback((options) => openDialog('confirm', options), [openDialog]);
  const prompt = useCallback((options) => openDialog('prompt', options), [openDialog]);

  const closeDialog = useCallback((result) => {
    setDialog((current) => {
      current?.resolve(result);
      return null;
    });
  }, []);

  const value = useMemo(() => ({ toast, confirm, prompt }), [toast, confirm, prompt]);

  return (
    <NotifyContext.Provider value={value}>
      {children}
      <div className="notify-toast-stack" aria-live="polite">
        {toasts.map((t) => (
          <Toast key={t.id} toast={t} onClose={removeToast} />
        ))}
      </div>
      {dialog && <Dialog key={dialog.title + dialog.kind} dialog={dialog} onClose={closeDialog} />}
    </NotifyContext.Provider>
  );
}

export function useNotify() {
  const ctx = useContext(NotifyContext);
  if (!ctx) throw new Error('useNotify must be used inside <NotifyProvider>');
  return ctx;
}
