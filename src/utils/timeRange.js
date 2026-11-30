/** Parse "10 – 160" (any dash) into [start, end]; missing parts are ''. */
export function parseTimeRange(str) {
  // Split on the dash (same separators the backend accepts) so an empty side stays empty
  const parts = String(str ?? '').split(/[–—-]/);
  const toNum = (p) => {
    const t = (p ?? '').trim();
    return t === '' || Number.isNaN(Number(t)) ? '' : Number(t);
  };
  return [toNum(parts[0]), toNum(parts[1])];
}

/** Same format the form has always sent to the backend: "start – end" (en dash). */
export function formatTimeRange(start, end) {
  return `${start} – ${end}`;
}
