import { useEffect, useState } from 'react';
import {
  FlaskConical, Cpu, Activity, Target, Award, ShieldCheck,
  Check, X, Loader2, CheckCircle2, AlertCircle, Clock,
} from 'lucide-react';
import './PredictionPipeline.css';

/**
 * Live view of the real prediction steps performed by the backend
 * (backend/services/prediction_service.py → _predict_pipeline):
 *   1. Inputs        – biomass, DES and process parameters sent to the API
 *   2. Model         – selected checkpoint + feature/target scalers loaded
 *   3. Kinetic sweep – model evaluated at every 10-min point of the time range
 *   4. Optimum       – highest predicted yield and its reaction time
 *   5. Rating        – performance band from the predicted yield
 *   6. Confidence    – model's blind-test R² score
 */

const MODEL_NAMES = {
  node: 'NODE',
  node_augmented: 'NODE Augmented',
  dnn: 'DNN',
  tabnet: 'TabNet',
};

const STAGES = [
  { key: 'inputs', title: 'Inputs', desc: 'Biomass, DES & process conditions', icon: FlaskConical },
  { key: 'model', title: 'Model', desc: 'Load trained network & scalers', icon: Cpu },
  { key: 'sweep', title: 'Kinetic Sweep', desc: 'Predict yield at each time point', icon: Activity },
  { key: 'optimum', title: 'Optimum', desc: 'Peak yield & best reaction time', icon: Target },
  { key: 'rating', title: 'Rating', desc: 'Classify process performance', icon: Award },
  { key: 'confidence', title: 'Confidence', desc: 'From blind-test R² score', icon: ShieldCheck },
];

const REVEAL_STEP_MS = 220;   // stagger when marking stages complete
const RUN_STEP_MS = 450;      // pace of the in-flight progress on the first stages

function prettyName(key = '') {
  return String(key).replace(/_/g, ' ').replace(/\b\w/g, (c) => c.toUpperCase());
}

function countTimePoints(range = '') {
  const nums = String(range).match(/\d+(\.\d+)?/g)?.map(Number) || [];
  if (nums.length < 2) return 19; // backend default 0–180 min
  const [min, max] = [Math.min(...nums), Math.max(...nums)];
  return Math.floor((max - min) / 10) + 1;
}

function perfClass(perf) {
  return `pp-perf-${String(perf || '').toLowerCase()}`;
}

export default function PredictionPipeline({
  formData,
  selectedModel,
  compareAllMode,
  isLoading,
  result,
  multiResults,
  error,
  durationMs = null,
  tempSymbol = '°C',
}) {
  const hasOutput = !!(result || multiResults?.length);

  // runPhase: idle → running → revealing   (or → error); "done" is derived below
  const [runPhase, setRunPhase] = useState(hasOutput ? 'revealing' : 'idle');
  const [rawCompleted, setCompleted] = useState(hasOutput ? STAGES.length : 0);
  const [elapsedMs, setElapsedMs] = useState(0);
  const [prevLoading, setPrevLoading] = useState(isLoading);

  // React to the request starting / finishing (state adjusted during render, per React docs)
  if (isLoading !== prevLoading) {
    setPrevLoading(isLoading);
    if (isLoading) {
      setRunPhase('running');
      setCompleted(1); // inputs are validated & sent as soon as the request starts
      setElapsedMs(0);
    } else {
      setRunPhase(hasOutput ? 'revealing' : error ? 'error' : 'idle');
    }
  }

  // Live elapsed clock while the request is in flight
  useEffect(() => {
    if (!isLoading) return undefined;
    const t0 = performance.now();
    const clock = setInterval(() => setElapsedMs(performance.now() - t0), 100);
    // Model loading is quick; the kinetic sweep stays "active" until the response arrives
    const advance = setTimeout(() => setCompleted((c) => Math.max(c, 2)), RUN_STEP_MS);
    return () => {
      clearInterval(clock);
      clearTimeout(advance);
    };
  }, [isLoading]);

  // After the response, mark the remaining stages complete one by one
  useEffect(() => {
    if (runPhase !== 'revealing' || rawCompleted >= STAGES.length) return undefined;
    const t = setTimeout(() => setCompleted((c) => c + 1), REVEAL_STEP_MS);
    return () => clearTimeout(t);
  }, [runPhase, rawCompleted]);

  let phase = runPhase;
  if (runPhase === 'revealing') {
    if (!hasOutput) phase = 'idle';
    else if (rawCompleted >= STAGES.length) phase = 'done';
  }
  const completed = phase === 'idle' ? 0 : rawCompleted;

  // ---- Values shown on each stage (all taken from real form data / API output) ----
  const modelLabel = compareAllMode ? 'All 4 models' : MODEL_NAMES[selectedModel] || 'TabNet';
  const timePoints = countTimePoints(formData?.timeRange);

  const best = multiResults?.length
    ? multiResults.reduce((a, b) => (b.ligninYield > a.ligninYield ? b : a))
    : result;
  const curvePoints = best?.yieldCurve?.length || timePoints;

  const stageValue = (key, isDone) => {
    switch (key) {
      case 'inputs':
        return [
          prettyName(formData?.feedMaterial || 'biomass'),
          `${formData?.hba || '—'} : ${formData?.hbd || '—'}`,
          `${formData?.temperature ?? '—'}${tempSymbol} · L/S 1:${formData?.liquidSolidRatio ?? '—'}`,
        ];
      case 'model':
        return [modelLabel];
      case 'sweep':
        return [compareAllMode ? `4 × ${curvePoints} points` : `${curvePoints} time points`];
      case 'optimum':
        if (!isDone || !best) return null;
        return [`${best.ligninYield}% at ${best.recommendedTime} min`];
      case 'rating':
        if (!isDone || !best) return null;
        return [best.performance];
      case 'confidence':
        if (!isDone || !best) return null;
        return [`${best.confidence}%`];
      default:
        return null;
    }
  };

  const stageState = (idx) => {
    if (idx < completed) return 'done';
    if (phase === 'running' && idx === completed) return 'active';
    if (phase === 'error' && idx === completed) return 'failed';
    return 'pending';
  };

  const fillPct = (() => {
    const segments = STAGES.length - 1;
    const doneIdx = Math.max(0, completed - 1);
    const extra = phase === 'running' ? 0.5 : 0;
    return Math.min(100, ((doneIdx + extra) / segments) * 100);
  })();

  const seconds = (elapsedMs / 1000).toFixed(1);
  const finalSeconds = durationMs != null ? (durationMs / 1000).toFixed(1) : null;

  const statusPill = {
    idle: { cls: 'idle', icon: Clock, text: 'Ready to run' },
    running: { cls: 'running', icon: Loader2, text: `Running… ${seconds}s` },
    revealing: { cls: 'running', icon: Loader2, text: 'Finalising results…' },
    done: { cls: 'done', icon: CheckCircle2, text: finalSeconds ? `Completed in ${finalSeconds}s` : 'Completed' },
    error: { cls: 'error', icon: AlertCircle, text: 'Prediction failed' },
  }[phase];
  const PillIcon = statusPill.icon;

  return (
    <section className={`pp-section pp-phase-${phase}`} aria-live="polite">
      <div className="pp-header">
        <div>
          <span className="pp-eyebrow">Prediction Pipeline</span>
          <h2 className="pp-title">How Your Prediction Is Computed</h2>
          <p className="pp-subtitle">
            Each step below runs on the server for every prediction. Values update live from your inputs and the model output.
          </p>
        </div>
        <div className={`pp-status ${statusPill.cls}`}>
          <PillIcon size={15} className={statusPill.cls === 'running' ? 'pp-spin' : ''} />
          <span>{statusPill.text}</span>
        </div>
      </div>

      <div className="pp-track-wrap">
        <div className="pp-track" aria-hidden="true">
          <div className="pp-track-fill" style={{ width: `${fillPct}%` }} />
        </div>

        <ol className="pp-stages">
          {STAGES.map((stage, idx) => {
            const state = stageState(idx);
            const Icon = stage.icon;
            const values = stageValue(stage.key, state === 'done');
            return (
              <li key={stage.key} className={`pp-stage pp-${state}`}>
                <div className="pp-node">
                  {state === 'done' ? <Check size={20} strokeWidth={3} />
                    : state === 'active' ? <Loader2 size={20} className="pp-spin" />
                    : state === 'failed' ? <X size={20} strokeWidth={3} />
                    : <Icon size={19} />}
                </div>
                <div className="pp-stage-body">
                  <span className="pp-step-no">Step {idx + 1}</span>
                  <h4 className="pp-stage-title">{stage.title}</h4>
                  <p className="pp-stage-desc">{stage.desc}</p>
                  <div className="pp-values">
                    {values ? values.map((v) => (
                      <span
                        key={v}
                        className={`pp-chip ${stage.key === 'rating' && state === 'done' ? perfClass(v) : ''} ${state === 'done' && ['optimum', 'confidence'].includes(stage.key) ? 'pp-chip-strong' : ''}`}
                      >
                        {v}
                      </span>
                    )) : (
                      <span className="pp-wait">
                        {state === 'active' ? 'Processing…' : state === 'failed' ? 'Stopped' : 'Waiting'}
                      </span>
                    )}
                  </div>
                </div>
              </li>
            );
          })}
        </ol>
      </div>

      {phase === 'done' && best && (
        <div className="pp-complete" role="status">
          <CheckCircle2 size={22} />
          <div>
            <strong>Prediction complete.</strong>{' '}
            {compareAllMode
              ? <>Best result: <b>{best.ligninYield}%</b> lignin yield at <b>{best.recommendedTime} min</b> ({MODEL_NAMES[best.model] || best.model}).</>
              : <><b>{best.ligninYield}%</b> lignin yield at <b>{best.recommendedTime} min</b> with {modelLabel} · {best.performance} performance.</>}
          </div>
        </div>
      )}

      {phase === 'error' && (
        <div className="pp-failed" role="alert">
          <AlertCircle size={20} />
          <div>{error || 'The prediction could not be completed.'} Check the inputs and try again.</div>
        </div>
      )}
    </section>
  );
}
