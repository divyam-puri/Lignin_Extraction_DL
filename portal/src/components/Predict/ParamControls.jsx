import { Minus, Plus, AlertTriangle } from 'lucide-react';
import { parseTimeRange, formatTimeRange } from '../../utils/timeRange';
import './ParamControls.css';

/**
 * Friendly numeric inputs for the experimental parameters form.
 * Values are kept as strings/numbers exactly like a normal <input>, so the
 * prediction payload built in Predict.jsx is unchanged.
 */

function decimalsOf(step) {
  const s = String(step);
  return s.includes('.') ? s.split('.')[1].length : 0;
}

function roundTo(value, decimals) {
  return Number(Number(value).toFixed(decimals));
}

function clamp(value, min, max) {
  let v = value;
  if (min != null) v = Math.max(min, v);
  if (max != null) v = Math.min(max, v);
  return v;
}

export function NumberField({
  id,
  label,
  unit,
  value,
  onChange,
  min,
  max,
  step = 1,
  presets,
  formatPreset = (p) => p,
  slider = false,
  compact = false,
  help,
}) {
  const decimals = decimalsOf(step);
  const num = value === '' || value == null ? NaN : Number(value);
  const isEmpty = Number.isNaN(num);
  const outOfRange = !isEmpty && ((min != null && num < min) || (max != null && num > max));
  const hasRange = min != null && max != null;

  const set = (v) => onChange(String(roundTo(clamp(v, min, max), decimals)));

  const bump = (dir) => {
    const base = isEmpty ? (min ?? 0) : num;
    set(base + dir * Number(step));
  };

  const handleBlur = () => {
    if (outOfRange) set(num);
  };

  const sliderValue = isEmpty ? (min ?? 0) : clamp(num, min, max);
  const sliderPct = hasRange ? ((sliderValue - min) / (max - min)) * 100 : 0;

  return (
    <div className={`pc-field ${compact ? 'pc-compact' : ''} ${outOfRange || isEmpty ? 'pc-invalid' : ''}`}>
      <div className="pc-label-row">
        <label htmlFor={id} className="pc-label">{label}</label>
        {hasRange && !compact && (
          <span className="pc-range">{min} – {max}{unit ? ` ${unit}` : ''}</span>
        )}
      </div>

      <div className="pc-input-row">
        <button
          type="button"
          className="pc-step"
          onClick={() => bump(-1)}
          disabled={!isEmpty && min != null && num <= min}
          aria-label={`Decrease ${label}`}
          tabIndex={-1}
        >
          <Minus size={14} />
        </button>
        <div className="pc-input-wrap">
          <input
            id={id}
            type="number"
            inputMode="decimal"
            className="pc-input"
            value={value}
            step={step}
            min={min}
            max={max}
            onChange={(e) => onChange(e.target.value)}
            onBlur={handleBlur}
            onKeyDown={(e) => {
              if (e.key === 'ArrowUp') { e.preventDefault(); bump(1); }
              if (e.key === 'ArrowDown') { e.preventDefault(); bump(-1); }
            }}
          />
          {unit && <span className="pc-unit">{unit}</span>}
        </div>
        <button
          type="button"
          className="pc-step"
          onClick={() => bump(1)}
          disabled={!isEmpty && max != null && num >= max}
          aria-label={`Increase ${label}`}
          tabIndex={-1}
        >
          <Plus size={14} />
        </button>
      </div>

      {slider && hasRange && (
        <input
          type="range"
          className="pc-slider"
          min={min}
          max={max}
          step={step}
          value={sliderValue}
          onChange={(e) => set(Number(e.target.value))}
          style={{ '--pc-fill': `${sliderPct}%` }}
          aria-label={`${label} slider`}
        />
      )}

      {presets?.length > 0 && (
        <div className="pc-presets" role="group" aria-label={`${label} quick values`}>
          {presets.map((p) => (
            <button
              type="button"
              key={p}
              className={`pc-preset ${!isEmpty && roundTo(num, decimals) === roundTo(p, decimals) ? 'active' : ''}`}
              onClick={() => set(p)}
            >
              {formatPreset(p)}
            </button>
          ))}
        </div>
      )}

      {isEmpty ? (
        <p className="pc-msg pc-msg-error"><AlertTriangle size={12} /> Please enter a value.</p>
      ) : outOfRange ? (
        <p className="pc-msg pc-msg-error"><AlertTriangle size={12} /> Allowed range is {min} – {max}. It will be adjusted automatically.</p>
      ) : help ? (
        <p className="pc-msg">{help}</p>
      ) : null}
    </div>
  );
}

const TIME_STEP = 10;
const TIME_MIN = 0;
const TIME_MAX = 180;
const TIME_PRESETS = [
  [10, 60],
  [10, 120],
  [10, 160],
  [0, 180],
];


export function TimeRangeField({ id, value, onChange }) {
  const [start, end] = parseTimeRange(value);
  const s = Number(start);
  const e = Number(end);
  const invalid = start === '' || end === '' || Number.isNaN(s) || Number.isNaN(e) || s >= e;
  const points = invalid ? 0 : Math.floor((e - s) / TIME_STEP) + 1;

  const update = (nextStart, nextEnd) => onChange(formatTimeRange(nextStart, nextEnd));

  const normalise = () => {
    if (start === '' || end === '') return;
    let a = clamp(Math.round(s / TIME_STEP) * TIME_STEP, TIME_MIN, TIME_MAX - TIME_STEP);
    let b = clamp(Math.round(e / TIME_STEP) * TIME_STEP, TIME_MIN + TIME_STEP, TIME_MAX);
    if (a >= b) b = Math.min(TIME_MAX, a + TIME_STEP);
    if (a !== s || b !== e) update(a, b);
  };

  return (
    <div className={`pc-field ${invalid ? 'pc-invalid' : ''}`}>
      <div className="pc-label-row">
        <label htmlFor={`${id}-start`} className="pc-label">Reaction Time Range</label>
        <span className="pc-range">{TIME_MIN} – {TIME_MAX} min</span>
      </div>

      <div className="pc-time-row">
        <div className="pc-input-wrap">
          <span className="pc-prefix">From</span>
          <input
            id={`${id}-start`}
            type="number"
            inputMode="numeric"
            className="pc-input pc-input-prefixed"
            value={start}
            step={TIME_STEP}
            min={TIME_MIN}
            max={TIME_MAX}
            onChange={(ev) => update(ev.target.value, end)}
            onBlur={normalise}
          />
          <span className="pc-unit">min</span>
        </div>
        <span className="pc-time-sep">to</span>
        <div className="pc-input-wrap">
          <span className="pc-prefix">To</span>
          <input
            id={`${id}-end`}
            type="number"
            inputMode="numeric"
            className="pc-input pc-input-prefixed"
            value={end}
            step={TIME_STEP}
            min={TIME_MIN}
            max={TIME_MAX}
            onChange={(ev) => update(start, ev.target.value)}
            onBlur={normalise}
            aria-label="Reaction time range end"
          />
          <span className="pc-unit">min</span>
        </div>
      </div>

      <div className="pc-presets" role="group" aria-label="Time range presets">
        {TIME_PRESETS.map(([a, b]) => (
          <button
            type="button"
            key={`${a}-${b}`}
            className={`pc-preset ${s === a && e === b ? 'active' : ''}`}
            onClick={() => update(a, b)}
          >
            {a}–{b}
          </button>
        ))}
      </div>

      {invalid ? (
        <p className="pc-msg pc-msg-error"><AlertTriangle size={12} /> "From" must be smaller than "To".</p>
      ) : (
        <p className="pc-msg">Yield is predicted every {TIME_STEP} min · {points} time points</p>
      )}
    </div>
  );
}
