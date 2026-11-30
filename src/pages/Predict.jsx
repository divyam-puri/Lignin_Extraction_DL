import { useState, useEffect, useRef } from 'react';
import { Link, useNavigate } from 'react-router-dom';
import {
  Zap,
  Download,
  FileText,
  GitCompareArrows,
  Clock,
  BarChart3,
  Brain,
  CheckCircle2,
  Loader2,
  Layers,
  Beaker,
  Sliders,
  ArrowDownCircle,
  Check,
  Sparkles,
  Focus,
  Network,
  GitBranch,
  Atom,
  RotateCcw,
} from 'lucide-react';
import { useAuth } from '../context/AuthContext';
import { usePreferences } from '../context/PreferencesContext';
import { useNotify } from '../context/NotifyContext';
import { apiPredict, apiPredictAll, apiGetOptions, apiGenerateReport } from '../services/api';
import { exportToCSV, exportToPrintablePDF } from '../utils/exportUtils';
import { convertTempToCelsius, convertTempFromCelsius } from '../utils/tempConverter';
import MetricCard from '../components/UI/MetricCard';
import ConfidenceBar from '../components/UI/ConfidenceBar';
import PredictionChartsSuite from '../components/Charts/PredictionChartsSuite';
import MultiModelBenchmarkSuite from '../components/Charts/MultiModelBenchmarkSuite';
import './Predict.css';

export const MODEL_OPTIONS = [
  {
    id: 'tabnet',
    name: 'TabNet',
    accuracy: 60.4,
    r2: '0.6038',
    description: 'Attention-based tabular learning',
    icon: '🧠',
    Icon: Focus,
  },
  {
    id: 'dnn',
    name: 'DNN',
    accuracy: 85.7,
    r2: '0.8574',
    description: 'Deep Neural Network (MLP)',
    icon: '🔗',
    Icon: Network,
  },
  {
    id: 'node',
    name: 'NODE',
    accuracy: 87.3,
    r2: '0.8726',
    description: 'Neural Oblivious Decision Ensembles',
    icon: '🌳',
    Icon: GitBranch,
  },
  {
    id: 'node_augmented',
    name: 'NODE Augmented',
    accuracy: 83.4,
    r2: '0.8335',
    description: 'NODE with feature augmentation',
    icon: '⚡',
    Icon: Atom,
  },
];


import { motion, AnimatePresence } from 'framer-motion';
import { NumberField, TimeRangeField } from '../components/Predict/ParamControls';
import { parseTimeRange } from '../utils/timeRange';
// --- Architecture Pipeline Component ---
const ArchitecturePipeline = ({ formData, selectedModel, compareAllMode, isLoading, result, multiResults }) => {
  const hasResult = !!(result || multiResults);
  const isRunning = isLoading;

  const s1 = hasResult || isRunning ? 'completed' : 'active';
  const s2 = hasResult ? 'completed' : 'active';
  const s3 = hasResult ? 'completed' : isRunning ? 'active' : 'idle';
  const s4 = hasResult ? 'completed' : isRunning ? 'active' : 'idle';
  const s5 = hasResult ? 'completed' : 'idle';
  const s6 = hasResult ? 'completed' : 'idle';
  
  const getProgressWidth = () => {
    if (hasResult) return '100%';
    if (isRunning) return '60%';
    return '15%';
  };

  const activeModelName = compareAllMode ? '4 Models Concurrent' : (
    selectedModel === 'node_augmented' ? 'NODE Augmented' :
    selectedModel === 'node' ? 'NODE' :
    selectedModel === 'dnn' ? 'DNN' : 'TabNet'
  );

  return (
    <div className="ap-section">
      <div className="ap-header">
        <span className="ap-eyebrow">ARCHITECTURE</span>
        <h2 className="ap-title">How the Prediction Engine Works</h2>
        <p className="ap-subtitle">Follow how experimental biomass, DES, and process parameters move through the prediction pipeline.</p>
      </div>

      <div className="ap-wrapper">
        <div className="ap-connector-track desktop-only">
           <motion.div className="ap-connector-fill" initial={{width:0}} animate={{width: getProgressWidth()}} transition={{duration: 1.5, ease: 'easeInOut'}} />
           {isRunning && <motion.div className="ap-connector-particle" animate={{left: ['0%', '100%']}} transition={{duration: 2, repeat: Infinity}} />}
        </div>
        
        <div className="ap-stages">
          <div className={`ap-stage ${s1}`}>
            <div className="ap-stage-icon-box">01</div>
            <div className="ap-stage-text">
              <h4 className="ap-stage-title">Experimental Data</h4>
              <div className="ap-stage-content">
                {!hasResult && !isRunning ? (
                  <>
                    <div className="ap-chip">Biomass: {formData?.feedMaterial || "Configured"}</div>
                    <div className="ap-chip">DES: {formData?.hba}+{formData?.hbd}</div>
                  </>
                ) : (
                  <div className="ap-chip">Inputs Locked</div>
                )}
              </div>
            </div>
          </div>

          <div className={`ap-stage ${s2}`}>
            <div className="ap-stage-icon-box">02</div>
            <div className="ap-stage-text">
              <h4 className="ap-stage-title">Deep Learning</h4>
              <div className="ap-stage-content">
                <div className="ap-chip highlight">{activeModelName}</div>
              </div>
            </div>
          </div>

          <div className={`ap-stage ${s3}`}>
            <div className="ap-stage-icon-box">03</div>
            <div className="ap-stage-text">
              <h4 className="ap-stage-title">Optimization</h4>
              <div className="ap-stage-content">
                {isRunning ? <div className="ap-status-msg pulse">Tuning Hyperparameters...</div> : <div className="ap-chip">Model Selection</div>}
              </div>
            </div>
          </div>

          <div className={`ap-stage ${s4}`}>
            <div className="ap-stage-icon-box">04</div>
            <div className="ap-stage-text">
              <h4 className="ap-stage-title">Prediction</h4>
              <div className="ap-stage-content">
                {hasResult ? (
                  <div className="ap-chip success">Output Generated</div>
                ) : isRunning ? (
                  <div className="ap-status-msg pulse">Estimating Yield...</div>
                ) : (
                  <div className="ap-status-msg">Awaiting execution</div>
                )}
              </div>
            </div>
          </div>

          <div className={`ap-stage ${s5}`}>
            <div className="ap-stage-icon-box">05</div>
            <div className="ap-stage-text">
              <h4 className="ap-stage-title">Explainability</h4>
              <div className="ap-stage-content">
                {hasResult ? <div className="ap-chip">SHAP Analysis Ready</div> : <div className="ap-status-msg">Awaiting prediction</div>}
              </div>
            </div>
          </div>

          <div className={`ap-stage ${s6}`}>
            <div className="ap-stage-icon-box">06</div>
            <div className="ap-stage-text">
              <h4 className="ap-stage-title">Validation</h4>
              <div className="ap-stage-content">
                {hasResult ? <div className="ap-chip">R² & MAE Verified</div> : <div className="ap-status-msg">Awaiting prediction</div>}
              </div>
            </div>
          </div>

        </div>
      </div>
    </div>
  );
};
// ----------------------------------------

function getPerformanceColor(perf) {
  switch (perf) {
    case 'Better': return '#2D6A4F';
    case 'Good': return '#40916C';
    case 'Average': return '#E9A820';
    case 'Poor': return '#DC3545';
    default: return '#4A5568';
  }
}

function getAccuracyColor(acc) {
  if (acc >= 90) return '#2D6A4F';
  if (acc >= 85) return '#40916C';
  if (acc >= 80) return '#2D6A4F';
  return '#E9A820';
}

// Normalize API response keys (snake_case → camelCase where needed)
function normalizeResult(data) {
  if (!data) return null;
  return {
    id: data.id ?? data._id,
    plant: data.plant,
    chemical: data.chemical,
    temperature: data.temperature,
    timeRange: data.time_range ?? data.timeRange,
    ratio: data.ratio,
    ph: data.ph,
    ligninYield: Number(data.lignin_yield ?? data.ligninYield ?? 0),
    recommendedTime: Number(data.recommended_time ?? data.recommendedTime ?? 90),
    performance: data.performance || 'Good',
    confidence: Number(data.confidence ?? 85),
    model: data.model || 'node_augmented',
    yieldCurve: (data.yield_curve ?? data.yieldCurve ?? []).map((p) => ({
      time: Number(p.time),
      yield: Number(p.yield_value ?? p.yield ?? 0),
    })),
  };
}

const INITIAL_OPTIONS = {
  feed_materials: [
    { name: 'Bamboo', key: 'bamboo', cellulose_percent: 44.3, hemicellulose_percent: 20.0, lignin_percent: 27.9, size_mm: 0.54 },
    { name: 'Wheat Straw', key: 'wheat_straw', cellulose_percent: 35.8, hemicellulose_percent: 22.3, lignin_percent: 18.2, size_mm: 0.83 },
    { name: 'Bagasse', key: 'bagasse', cellulose_percent: 42.1, hemicellulose_percent: 23.4, lignin_percent: 21.6, size_mm: 0.62 },
    { name: 'Willow', key: 'willow', cellulose_percent: 41.2, hemicellulose_percent: 19.8, lignin_percent: 26.5, size_mm: 0.5 },
    { name: 'Eucalyptus', key: 'eucalyptus', cellulose_percent: 45.0, hemicellulose_percent: 18.5, lignin_percent: 28.2, size_mm: 0.5 },
    { name: 'Corn Cob', key: 'corn_cob', cellulose_percent: 38.5, hemicellulose_percent: 32.1, lignin_percent: 16.4, size_mm: 2.08 },
    { name: 'Miscanthus', key: 'miscanthus', cellulose_percent: 43.2, hemicellulose_percent: 24.1, lignin_percent: 22.0, size_mm: 0.5 },
    { name: 'Birch', key: 'birch', cellulose_percent: 40.5, hemicellulose_percent: 25.3, lignin_percent: 21.4, size_mm: 0.5 },
    { name: 'Corn Stover', key: 'corn_stover', cellulose_percent: 36.3, hemicellulose_percent: 20.6, lignin_percent: 20.9, size_mm: 0.83 },
    { name: 'Rice Husks', key: 'rice_husks', cellulose_percent: 34.7, hemicellulose_percent: 16.4, lignin_percent: 17.0, size_mm: 0.83 },
    { name: 'Sunflower Straw', key: 'sunflower_straw', cellulose_percent: 30.8, hemicellulose_percent: 12.4, lignin_percent: 15.1, size_mm: 0.38 },
    { name: 'Reed Straw', key: 'reed_straw', cellulose_percent: 43.8, hemicellulose_percent: 18.1, lignin_percent: 25.3, size_mm: 0.42 },
  ],
  hba_compounds: [
    { name: 'Benzyltrimethylammonium chloride', abbreviation: 'BTMAC', type: 'HBA' },
    { name: 'Choline chloride', abbreviation: 'ChCl', type: 'HBA' },
    { name: 'Allyl trimethyl ammonium chloride', abbreviation: 'ATMAC', type: 'HBA' },
    { name: 'Betaine', abbreviation: 'Bet', type: 'HBA' },
    { name: 'Cetyltrimethylammonium bromide', abbreviation: 'CTAB', type: 'HBA' },
    { name: 'Ethanolamine hydrochloride', abbreviation: 'MEA HCl', type: 'HBA' },
    { name: 'Tetramethylammonium chloride', abbreviation: 'TMAC', type: 'HBA' },
    { name: 'Tetraethylammonium chloride', abbreviation: 'TEAC', type: 'HBA' },
    { name: 'Tetrabutylammonium chloride', abbreviation: 'TBAC', type: 'HBA' },
  ],
  hbd_compounds: [
    { name: '4-hydroxybenzaldehyde', abbreviation: '4-HBA', type: 'HBD' },
    { name: 'Lactic acid', abbreviation: 'LA', type: 'HBD' },
    { name: 'Acetic acid', abbreviation: 'AA', type: 'HBD' },
    { name: 'Formic acid', abbreviation: 'FA', type: 'HBD' },
    { name: 'Oxalic acid', abbreviation: 'OA', type: 'HBD' },
    { name: 'Glycerol', abbreviation: 'Gly', type: 'HBD' },
    { name: 'Ethylene Glycol', abbreviation: 'EG', type: 'HBD' },
    { name: 'Urea', abbreviation: 'U', type: 'HBD' },
    { name: 'Levulinic acid', abbreviation: 'LeA', type: 'HBD' },
    { name: 'Malic acid', abbreviation: 'MIA', type: 'HBD' },
    { name: 'Vanillin', abbreviation: 'VAN', type: 'HBD' },
  ],
  hbd_hba_ratio_range: { min: 0.5, max: 10.0 },
};

function getDefaultFormData(tempUnit) {
  return {
    // Biomass Parameters (5 fields)
    feedMaterial: 'bamboo',
    cellulosePercent: 44.3,
    hemicellulosePercent: 20.0,
    ligninPercent: 27.9,
    sizeMm: 0.54,

    // DES Solvent Parameters (3 fields)
    hba: 'BTMAC',
    hbd: '4-HBA',
    hbdHbaRatio: 6.0,

    // Process Parameters (2 fields + time range)
    temperature: convertTempFromCelsius(100, tempUnit),
    liquidSolidRatio: 18,
    timeRange: '10 – 160',
  };
}

function compoundLabel(c) {
  if (!c.name || c.name === c.abbreviation) return c.abbreviation;
  return c.abbreviation ? `${c.abbreviation} — ${c.name}` : c.name;
}

export default function Predict() {
  const { isAuthenticated, openAuthModal } = useAuth();
  const {
    preferences,
    tempUnit,
    tempSymbol,
    convertTempFromC,
    convertTempToC,
    formatTemp,
    getTempRange,
  } = usePreferences();
  const { toast } = useNotify();
  const navigate = useNavigate();
  // Start with the signed-in user's preferred model; NODE for new users and guests
  const [selectedModel, setSelectedModel] = useState(() => preferences?.defaultModel || 'node');
  const [compareAllMode, setCompareAllMode] = useState(false);
  const resultsRef = useRef(null);
  const prevTempUnitRef = useRef(tempUnit);

  // Options loaded from research database (with instant defaults)
  const [options, setOptions] = useState(INITIAL_OPTIONS);
  const [optionsLoading, setOptionsLoading] = useState(false);
  const [reportSaved, setReportSaved] = useState(false);
  const [savedSuccess, setSavedSuccess] = useState(false);

  // 10 Experimental Parameters State
  const [formData, setFormData] = useState(() => getDefaultFormData(tempUnit));

  // Sync temperature input value when tempUnit changes in preferences
  useEffect(() => {
    if (prevTempUnitRef.current !== tempUnit) {
      const oldUnit = prevTempUnitRef.current;
      setFormData((prev) => {
        const cVal = convertTempToCelsius(prev.temperature, oldUnit);
        return { ...prev, temperature: convertTempFromCelsius(cVal, tempUnit) };
      });
      prevTempUnitRef.current = tempUnit;
    }
  }, [tempUnit]);

  // Single Model & Multi Model Results State
  const [result, setResult] = useState(null);
  const [multiResults, setMultiResults] = useState(null);
  const [ensembleData, setEnsembleData] = useState(null);
  const [isLoading, setIsLoading] = useState(false);
  const [error, setError] = useState('');
  const [runDurationMs, setRunDurationMs] = useState(null);

  // Load options from backend on mount
  useEffect(() => {
    let cancelled = false;
    (async () => {
      setOptionsLoading(true);
      try {
        const data = await apiGetOptions();
        if (!cancelled && data && data.feed_materials?.length > 0) {
          setOptions(data);
        }
      } catch (err) {
        console.error('Failed to load options:', err);
      } finally {
        if (!cancelled) setOptionsLoading(false);
      }
    })();
    return () => { cancelled = true; };
  }, []);

  const handleChange = (e) => {
    const { name, value } = e.target;
    setFormData((prev) => ({ ...prev, [name]: value }));
  };

  // Setter for the custom parameter controls (they pass the value directly)
  const setField = (name) => (value) => {
    setFormData((prev) => ({ ...prev, [name]: value }));
    if (error) setError('');
  };

  const handleResetParameters = () => {
    setFormData(getDefaultFormData(tempUnit));
    setError('');
    toast.info('Parameters reset to default values.');
  };

  const selectedMaterial = (options?.feed_materials || []).find((m) => m.key === formData.feedMaterial);
  const compositionEdited = !!selectedMaterial && (
    Number(formData.cellulosePercent) !== Number(selectedMaterial.cellulose_percent) ||
    Number(formData.hemicellulosePercent) !== Number(selectedMaterial.hemicellulose_percent) ||
    Number(formData.ligninPercent) !== Number(selectedMaterial.lignin_percent) ||
    Number(formData.sizeMm) !== Number(selectedMaterial.size_mm)
  );
  const compositionTotal = ['cellulosePercent', 'hemicellulosePercent', 'ligninPercent']
    .reduce((sum, k) => sum + (Number(formData[k]) || 0), 0);

  const restoreStandardComposition = () => {
    if (!selectedMaterial) return;
    setFormData((prev) => ({
      ...prev,
      cellulosePercent: selectedMaterial.cellulose_percent,
      hemicellulosePercent: selectedMaterial.hemicellulose_percent,
      ligninPercent: selectedMaterial.lignin_percent,
      sizeMm: selectedMaterial.size_mm,
    }));
    toast.info(`Standard composition for ${selectedMaterial.name} restored.`);
  };

  const tempRange = getTempRange(options?.temperature_range?.min ?? 60, options?.temperature_range?.max ?? 200);
  const tempPresets = (options?.temperature_range?.values || [60, 80, 100, 120, 140, 160, 180, 200])
    .map((c) => Number(convertTempFromCelsius(c, tempUnit)));
  const ratioRange = options?.hbd_hba_ratio_range || { min: 0.5, max: 10 };
  const lsrRange = options?.liquid_solid_ratio_range || { min: 5, max: 30 };

  // Auto-fill standard composition when feed material changes
  const handleFeedMaterialChange = (e) => {
    const selectedKey = e.target.value;
    const mat = (options?.feed_materials || []).find((m) => m.key === selectedKey);
    if (mat) {
      setFormData((prev) => ({
        ...prev,
        feedMaterial: selectedKey,
        cellulosePercent: mat.cellulose_percent,
        hemicellulosePercent: mat.hemicellulose_percent,
        ligninPercent: mat.lignin_percent,
        sizeMm: mat.size_mm,
      }));
    } else {
      setFormData((prev) => ({ ...prev, feedMaterial: selectedKey }));
    }
  };

  const handlePredict = async () => {
    // Guests can explore the page, but predictions need an account
    if (!isAuthenticated) {
      openAuthModal('/predict');
      return;
    }
    if (!compareAllMode && !selectedModel) {
      setError('Please select a prediction model above before running prediction.');
      return;
    }

    const [tStart, tEnd] = parseTimeRange(formData.timeRange);
    if (tStart === '' || tEnd === '' || Number(tStart) >= Number(tEnd)) {
      setError('Please enter a valid reaction time range ("From" must be smaller than "To").');
      return;
    }

    setIsLoading(true);
    setResult(null);
    setMultiResults(null);
    setError('');
    setRunDurationMs(null);
    const runStartedAt = performance.now();
    const runLabel = compareAllMode ? 'all 4 models' : (activeModel?.name || 'the selected model');
    const runToast = toast.loading(`Running prediction with ${runLabel}…`);

    // Smooth scroll down to results section
    setTimeout(() => {
      resultsRef.current?.scrollIntoView({ behavior: 'smooth', block: 'start' });
    }, 100);

    const hbaCode = formData.hba || 'BTMAC';
    const hbdCode = formData.hbd || '4-HBA';
    const chemStr = `${hbaCode}_${hbdCode}`.toLowerCase().replace(/\s+/g, '_');
    const tempInCelsius = convertTempToC(formData.temperature);

    const payload = {
      plant: formData.feedMaterial || 'bamboo',
      chemical: chemStr,
      temperature: tempInCelsius,
      time_range: formData.timeRange || '10 – 160',
      ratio: `1:${formData.liquidSolidRatio || 18}`,
      ph: 7.0,
      cellulose_percent: Number(formData.cellulosePercent) || 44.3,
      hemicellulose_percent: Number(formData.hemicellulosePercent) || 20.0,
      lignin_percent: Number(formData.ligninPercent) || 27.9,
      size_mm: Number(formData.sizeMm) || 0.54,
      hbd_hba_ratio: Number(formData.hbdHbaRatio) || 6.0,
      liquid_solid_ratio: Number(formData.liquidSolidRatio) || 18.0,
    };

    try {
      if (compareAllMode) {
        // Run all 4 models simultaneously
        const data = await apiPredictAll(payload);
        const normalizedList = (data.predictions || []).map(normalizeResult);
        setMultiResults(normalizedList);
        setEnsembleData({
          ensembleYield: data.ensemble_yield,
          bestModel: data.best_model,
          modelsEvaluated: data.models_evaluated,
        });
        const best = normalizedList.reduce((a, b) => (b.ligninYield > a.ligninYield ? b : a), normalizedList[0]);
        toast.update(
          runToast,
          'success',
          best
            ? `${normalizedList.length} models finished. Best: ${best.ligninYield}% yield at ${best.recommendedTime} min.`
            : 'All models finished.',
          undefined,
          'Prediction complete',
        );
      } else {
        // Run single selected model
        const singlePayload = { ...payload, model: selectedModel };
        const data = await apiPredict(singlePayload);
        const normalized = normalizeResult(data);
        setResult(normalized);
        toast.update(
          runToast,
          'success',
          `${normalized.ligninYield}% yield at ${normalized.recommendedTime} min · ${normalized.performance}${normalized.id ? ' · Saved to History' : ''}`,
          undefined,
          'Prediction complete',
        );
      }

      setTimeout(() => {
        resultsRef.current?.scrollIntoView({ behavior: 'smooth', block: 'start' });
      }, 150);
    } catch (err) {
      setError(err.message || 'Prediction execution failed.');
      toast.update(runToast, 'error', err.message || 'Prediction execution failed.', undefined, 'Prediction failed');
    } finally {
      setRunDurationMs(performance.now() - runStartedAt);
      setIsLoading(false);
    }
  };

  const handleDownloadCSV = () => {
    if (!isAuthenticated) {
      openAuthModal('/predict');
      return;
    }

    const tempInCelsius = convertTempToC(formData.temperature);

    if (multiResults && multiResults.length > 0) {
      const enrichedMulti = multiResults.map((r) => ({
        ...r,
        plant: formData.feedMaterial,
        chemical: `${formData.hba} + ${formData.hbd}`,
        temperature: tempInCelsius,
        time_range: formData.timeRange,
        size_mm: formData.sizeMm,
        hbd_hba_ratio: formData.hbdHbaRatio,
        liquid_solid_ratio: formData.liquidSolidRatio,
      }));
      const filename = `lignin_multimodel_benchmark_${formData.feedMaterial}.csv`;
      toast.task(() => exportToCSV(enrichedMulti, filename), {
        loading: 'Preparing CSV for all 4 models…',
        success: (name) => `CSV downloaded: ${name}`,
        error: 'Could not create the CSV file.',
      });
    } else if (result) {
      const filename = `lignin_prediction_${formData.feedMaterial}_${result.recommendedTime}min.csv`;
      toast.task(() => exportToCSV({
        ...result,
        plant: formData.feedMaterial,
        chemical: `${formData.hba} + ${formData.hbd}`,
        temperature: tempInCelsius,
        time_range: formData.timeRange,
      }, filename), {
        loading: 'Preparing CSV…',
        success: (name) => `CSV downloaded: ${name}`,
        error: 'Could not create the CSV file.',
      });
    } else {
      toast.info('Run a prediction first, then export it.');
    }
  };

  const handleDownloadPDF = async () => {
    if (!isAuthenticated) {
      openAuthModal('/predict');
      return;
    }

    const tempInCelsius = convertTempToC(formData.temperature);

    if (multiResults && multiResults.length > 0) {
      const enrichedMulti = multiResults.map((r) => ({
        ...r,
        plant: formData.feedMaterial,
        chemical: `${formData.hba} + ${formData.hbd}`,
        temperature: tempInCelsius,
        time_range: formData.timeRange,
        size_mm: formData.sizeMm,
        hbd_hba_ratio: formData.hbdHbaRatio,
        liquid_solid_ratio: formData.liquidSolidRatio,
      }));
      const pdf = await toast.task(() => exportToPrintablePDF(enrichedMulti, 'Simultaneous 4-Model Benchmark'), {
        loading: 'Generating 4-model PDF report with charts…',
        success: (name) => `PDF downloaded: ${name}`,
        error: 'Could not generate the PDF report.',
      });

      if (pdf && isAuthenticated) {
        const ids = multiResults.map((p) => p.id).filter(Boolean);
        if (ids.length > 0) {
          try {
            await apiGenerateReport(`Multi-Model Benchmark — ${formData.feedMaterial}`, ids);
            setReportSaved(true);
            toast.success('A copy was also saved to your Reports page.');
          } catch (e) {
            console.warn('Auto-save multi-model report notice:', e);
            toast.warning('PDF downloaded, but it could not be saved to your Reports page.');
          }
        }
      }
    } else if (result) {
      const pdf = await toast.task(() => exportToPrintablePDF({
        ...result,
        plant: formData.feedMaterial,
        chemical: `${formData.hba} + ${formData.hbd}`,
        temperature: tempInCelsius,
        time_range: formData.timeRange,
        size_mm: formData.sizeMm,
        hbd_hba_ratio: formData.hbdHbaRatio,
        liquid_solid_ratio: formData.liquidSolidRatio,
      }, activeModel?.name), {
        loading: 'Generating PDF report with charts…',
        success: (name) => `PDF downloaded: ${name}`,
        error: 'Could not generate the PDF report.',
      });

      if (pdf && isAuthenticated && result.id) {
        try {
          await apiGenerateReport(`${activeModel?.name} Report — ${formData.feedMaterial}`, [result.id]);
          setReportSaved(true);
          toast.success('A copy was also saved to your Reports page.');
        } catch (e) {
          console.warn('Report auto-save notice:', e);
          toast.warning('PDF downloaded, but it could not be saved to your Reports page.');
        }
      }
    } else {
      toast.info('Run a prediction first, then export it.');
    }
  };

  const handleSaveToDatabase = async () => {
    if (!isAuthenticated) {
      openAuthModal('/predict');
      return;
    }

    const tempInCelsius = convertTempToC(formData.temperature);

    const markSaved = () => {
      setSavedSuccess(true);
      setTimeout(() => setSavedSuccess(false), 3000);
    };

    if (multiResults && multiResults.length > 0) {
      const ids = multiResults.map((p) => p.id).filter(Boolean);
      if (ids.length > 0) {
        const title = `4-Model Benchmark — ${formData.feedMaterial} (${formatTemp(tempInCelsius)})`;
        const saved = await toast.task(() => apiGenerateReport(title, ids), {
          loading: 'Saving benchmark to Reports…',
          success: `Saved to Reports as "${title}".`,
          error: 'Failed to save to Reports.',
        });
        if (saved) markSaved();
      } else {
        toast.warning('These predictions were not stored on the server, so they cannot be saved as a report.');
      }
    } else if (result) {
      if (result.id) {
        const title = `${activeModel?.name} Report — ${formData.feedMaterial} (${result.recommendedTime} min)`;
        const saved = await toast.task(() => apiGenerateReport(title, [result.id]), {
          loading: 'Saving prediction to Reports…',
          success: `Saved to Reports as "${title}".`,
          error: 'Failed to save to Reports.',
        });
        if (saved) markSaved();
      } else {
        toast.warning('This prediction was not stored on the server, so it cannot be saved as a report.');
      }
    }
  };

  const handleAddToComparison = () => {
    if (!isAuthenticated) {
      openAuthModal('/predict');
      return;
    }

    try {
      const existing = JSON.parse(localStorage.getItem('lignin_comparison_ids') || '[]');
      if (multiResults && multiResults.length > 0) {
        multiResults.forEach((p) => {
          if (p.id && !existing.includes(p.id)) {
            existing.push(p.id);
          }
        });
        localStorage.setItem('lignin_comparison_ids', JSON.stringify(existing));
        toast.success('All 4 model predictions added to Comparison Studio.');
        navigate('/compare');
      } else if (result && result.id) {
        if (!existing.includes(result.id)) {
          existing.push(result.id);
          localStorage.setItem('lignin_comparison_ids', JSON.stringify(existing));
        }
        toast.success('Prediction added to Comparison. You can now compare it with other runs.');
        navigate('/compare');
      } else {
        toast.info('This prediction was not stored on the server, so it could not be added. Opening Comparison Studio.');
        navigate('/compare');
      }
    } catch {
      toast.error('Could not add to Comparison. Opening Comparison Studio.');
      navigate('/compare');
    }
  };

  const activeModel = MODEL_OPTIONS.find((m) => m.id === selectedModel);

  return (
    <div className="light-page-wrapper">
      <div className="predict-page" ref={resultsRef}>
      {/* Guest Mode Notice Banner (if not logged in) */}
      {!isAuthenticated && (
        <div className="login-required-banner">
          <div className="login-req-left">
            <div className="login-req-icon-box">
              <Zap size={18} color="#2D6A4F" />
            </div>
            <div>
              <h4 className="login-req-title">Sign in to run predictions</h4>
              <p className="login-req-desc">
                You can explore the models and parameters. Sign in to run predictions, save them to your history, export PDF/CSV reports and compare runs.
              </p>
            </div>
          </div>
          <div className="login-req-buttons">
            <Link
              to="/login"
              state={{ from: { pathname: '/predict' } }}
              className="login-req-btn primary"
            >
              Sign In
            </Link>
            <Link
              to="/signup"
              state={{ from: { pathname: '/predict' } }}
              className="login-req-btn secondary"
            >
              Create Account
            </Link>
          </div>
        </div>
      )}

        {/* PIPELINE VISUALIZATION */}
        <ArchitecturePipeline 
          formData={formData} 
          selectedModel={selectedModel} 
          compareAllMode={compareAllMode} 
          isLoading={isLoading} 
          result={result} 
          multiResults={multiResults} 
        />



      {/* TOP SECTION: Model Selector & Multi-Model Toggle */}
      <div className="model-selector-section">
        <div className="model-selector-header">
          <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
            <Brain size={18} />
            <span>1. Select Prediction Model Architecture</span>
          </div>

          <div style={{ display: 'flex', alignItems: 'center', gap: '12px' }}>
            {/* Compare All 4 Models Toggle Button */}
            <button
              type="button"
              className={`compare-all-toggle-btn ${compareAllMode ? 'active' : ''}`}
              onClick={() => {
                setCompareAllMode((prev) => !prev);
                if (error) setError('');
              }}
              id="toggle-compare-all-models"
              title="Execute NODE, NODE Augmented, DNN, and TabNet simultaneously with one click"
            >
              <Sparkles size={16} className={compareAllMode ? 'sparkle-spin' : ''} />
              <span>Compare All 4 Models</span>
              <span className={`toggle-pill ${compareAllMode ? 'on' : 'off'}`}>
                {compareAllMode ? 'ON' : 'OFF'}
              </span>
            </button>

            {!compareAllMode && activeModel ? (
              <span className="model-selected-pill">
                <activeModel.Icon size={15} /> {activeModel.name} Selected
              </span>
            ) : !compareAllMode ? (
              <span className="model-unselected-pill">
                * Please choose an ML model
              </span>
            ) : (
              <span className="model-selected-pill multi">
                <Zap size={15} /> 4 Models Concurrent
              </span>
            )}
          </div>
        </div>

        <div className={`model-cards-row ${compareAllMode ? 'multi-mode-active' : ''}`}>
          {MODEL_OPTIONS.map((model) => (
            <button
              key={model.id}
              className={`model-card ${
                compareAllMode
                  ? 'model-card-multi-active'
                  : selectedModel === model.id
                  ? 'model-card-active'
                  : ''
              }`}
              onClick={() => {
                if (compareAllMode) {
                  setCompareAllMode(false);
                }
                setSelectedModel(model.id);
                if (error) setError('');
              }}
              id={`model-${model.id}`}
            >
             {(compareAllMode || selectedModel === model.id) && (
  <div className="model-check">
    <CheckCircle2 size={13} />
    <span>{compareAllMode ? 'Included' : 'Selected'}</span>
  </div>
)}
              <div className="model-card-icon"><model.Icon size={24} strokeWidth={1.8} /></div>
              <div className="model-card-name">{model.name}</div>
              <div className="model-card-desc">{model.description}</div>
              <div className="model-card-accuracy">
                <div
                  className="accuracy-bar"
                  style={{ '--accuracy': `${model.accuracy}%`, '--accuracy-color': getAccuracyColor(model.accuracy) }}
                >
                  <div className="accuracy-fill" />
                </div>
                <span className="accuracy-value" style={{ color: getAccuracyColor(model.accuracy) }}>
                  {model.accuracy}%
                </span>
              </div>
            </button>
          ))}
        </div>
      </div>

      {/* MIDDLE SECTION: Experimental Parameters Form (Full Width) */}
      <div className="parameters-container">
        <div className="panel-header">
          <h2 className="panel-heading">2. Experimental Parameters</h2>
          <button type="button" className="params-reset-btn" onClick={handleResetParameters} disabled={isLoading}>
            <RotateCcw size={14} /> Reset to defaults
          </button>
        </div>

        {optionsLoading ? (
          <div className="options-loading">
            <Loader2 size={20} className="spin-icon" />
            <span>Loading chemical and biomass parameters...</span>
          </div>
        ) : (
          <>
            <div className="params-sections-grid">
              {/* Card 1: Biomass Feedstock & Composition */}
              <div className="params-card">
                <div className="params-card-header">
                  <Layers size={16} className="params-icon" />
                  <span>Biomass Feedstock & Composition</span>
                </div>

                <div className="form-group">
                  <label htmlFor="feed-material-select">Feedstock Material</label>
                  <select
                    id="feed-material-select"
                    name="feedMaterial"
                    value={formData.feedMaterial}
                    onChange={handleFeedMaterialChange}
                  >
                    {(options?.feed_materials || []).map((m) => (
                      <option key={m.key} value={m.key}>
                        {m.name}
                      </option>
                    ))}
                  </select>
                  <div className={`params-note ${compositionEdited ? 'edited' : ''}`}>
                    {compositionEdited ? (
                      <>
                        <span>Custom composition</span>
                        <button type="button" className="params-link-btn" onClick={restoreStandardComposition}>
                          Restore standard values
                        </button>
                      </>
                    ) : (
                      <span>Standard composition for {selectedMaterial?.name || 'this feedstock'} loaded</span>
                    )}
                  </div>
                </div>

                <div className="composition-grid-2x2">
                  <NumberField
                    id="cellulose-input"
                    label="Cellulose"
                    unit="%"
                    value={formData.cellulosePercent}
                    onChange={setField('cellulosePercent')}
                    min={0}
                    max={100}
                    step={0.1}
                    compact
                  />
                  <NumberField
                    id="hemicellulose-input"
                    label="Hemicellulose"
                    unit="%"
                    value={formData.hemicellulosePercent}
                    onChange={setField('hemicellulosePercent')}
                    min={0}
                    max={100}
                    step={0.1}
                    compact
                  />
                  <NumberField
                    id="lignin-input"
                    label="Lignin"
                    unit="%"
                    value={formData.ligninPercent}
                    onChange={setField('ligninPercent')}
                    min={0}
                    max={100}
                    step={0.1}
                    compact
                  />
                  <NumberField
                    id="size-input"
                    label="Particle Size"
                    unit="mm"
                    value={formData.sizeMm}
                    onChange={setField('sizeMm')}
                    min={0.01}
                    max={10}
                    step={0.01}
                    compact
                  />
                </div>

                <div className={`composition-total ${compositionTotal > 100 ? 'over' : ''}`}>
                  <div className="composition-bar" aria-hidden="true">
                    <span style={{ width: `${Math.min(100, Number(formData.cellulosePercent) || 0)}%` }} className="seg-cellulose" />
                    <span style={{ width: `${Math.min(100, Number(formData.hemicellulosePercent) || 0)}%` }} className="seg-hemi" />
                    <span style={{ width: `${Math.min(100, Number(formData.ligninPercent) || 0)}%` }} className="seg-lignin" />
                  </div>
                  <span>
                    {compositionTotal > 100
                      ? `Total is ${compositionTotal.toFixed(1)}%. Cellulose + hemicellulose + lignin should not exceed 100%.`
                      : `Cellulose + hemicellulose + lignin = ${compositionTotal.toFixed(1)}%`}
                  </span>
                </div>
              </div>

              {/* Card 2: Deep Eutectic Solvent (DES) */}
              <div className="params-card">
                <div className="params-card-header">
                  <Beaker size={16} className="params-icon" />
                  <span>Deep Eutectic Solvent (DES)</span>
                </div>

                <div className="form-group">
                  <label htmlFor="hba-select">Hydrogen Bond Acceptor (HBA)</label>
                  <select id="hba-select" name="hba" value={formData.hba} onChange={handleChange} title={formData.hba}>
                    {(options?.hba_compounds || []).map((c) => (
                      <option key={c.abbreviation} value={c.abbreviation}>
                        {compoundLabel(c)}
                      </option>
                    ))}
                  </select>
                </div>

                <div className="form-group">
                  <label htmlFor="hbd-select">Hydrogen Bond Donor (HBD)</label>
                  <select id="hbd-select" name="hbd" value={formData.hbd} onChange={handleChange} title={formData.hbd}>
                    {(options?.hbd_compounds || []).map((c) => (
                      <option key={c.abbreviation} value={c.abbreviation}>
                        {compoundLabel(c)}
                      </option>
                    ))}
                  </select>
                </div>

                <div className="des-summary">
                  <span className="des-pill">{formData.hba || 'HBA'}</span>
                  <span className="des-plus">+</span>
                  <span className="des-pill">{formData.hbd || 'HBD'}</span>
                  <span className="des-ratio">1 : {formData.hbdHbaRatio || '—'}</span>
                </div>

                <NumberField
                  id="hbd-hba-ratio-input"
                  label="HBD : HBA Molar Ratio"
                  value={formData.hbdHbaRatio}
                  onChange={setField('hbdHbaRatio')}
                  min={ratioRange.min}
                  max={ratioRange.max}
                  step={0.1}
                  slider
                  presets={ratioRange.values}
                />
              </div>

              {/* Card 3: Reaction Conditions */}
              <div className="params-card">
                <div className="params-card-header">
                  <Sliders size={16} className="params-icon" />
                  <span>Reaction Conditions</span>
                </div>

                <NumberField
                  id="temperature-input"
                  label="Temperature"
                  unit={tempSymbol}
                  value={formData.temperature}
                  onChange={setField('temperature')}
                  min={tempRange.min}
                  max={tempRange.max}
                  step={tempUnit === 'kelvin' ? 0.1 : 1}
                  slider
                  presets={tempPresets}
                />

                <NumberField
                  id="lsr-input"
                  label="Solid-to-Liquid Ratio (1 : X)"
                  value={formData.liquidSolidRatio}
                  onChange={setField('liquidSolidRatio')}
                  min={lsrRange.min}
                  max={lsrRange.max}
                  step={1}
                  slider
                  presets={lsrRange.values}
                  formatPreset={(p) => `1:${p}`}
                  help={`1 g biomass per ${formData.liquidSolidRatio || '—'} g of DES`}
                />

                <TimeRangeField
                  id="time-range-input"
                  value={formData.timeRange}
                  onChange={setField('timeRange')}
                />
              </div>
            </div>

            {/* Centered Large Predict Action */}
            <div className="predict-action-center">
              {error && <div className="auth-error" style={{ marginBottom: 12 }}>{error}</div>}
              <button
                className={`predict-btn-main ${compareAllMode ? 'predict-btn-multi' : ''}`}
                onClick={handlePredict}
                disabled={isLoading || optionsLoading}
                id="run-prediction-submit-btn"
              >
                {compareAllMode ? (
                  <Sparkles size={20} className={isLoading ? 'spin-icon' : ''} />
                ) : (
                  <Zap size={20} className={isLoading ? 'spin-icon' : ''} />
                )}
                <span>
                  {isLoading
                    ? compareAllMode
                      ? 'Running Simultaneous 4-Model Benchmark...'
                      : `Running ${activeModel?.name || 'Model'} Inference...`
                    : !isAuthenticated
                    ? 'Sign In to Run Prediction'
                    : compareAllMode
                    ? 'Run Simultaneous Benchmark (Compare All 4 Models)'
                    : activeModel
                    ? `Run Prediction with ${activeModel.name}`
                    : 'Select Model & Run Prediction'}
                </span>
                {!isLoading && <ArrowDownCircle size={18} style={{ opacity: 0.8 }} />}
              </button>
            </div>
          </>
        )}
      </div>

      {/* BOTTOM SECTION: Prediction Results & Charts (Revealed Below) */}
      <div ref={resultsRef} className="results-container" id="results-section">
        <div className="panel-header">
          <h2 className="panel-heading">
            {multiResults ? '3. Multi-Model Benchmark Analytics' : '3. Prediction Results & Analytics'}
          </h2>
        </div>

        {!result && !multiResults && !isLoading && (
          <div className="results-placeholder-bottom">
            <div className="results-placeholder-icon">
              <BarChart3 size={32} />
            </div>
            <h3>Ready for Prediction</h3>
            <p>
              Select an ML model or toggle <strong>Compare All 4 Models</strong> above, adjust experimental parameters, and click <strong>Run Prediction</strong>.
            </p>
          </div>
        )}

        {isLoading && (
          <div className="results-placeholder-bottom loading-pulse">
            <div className="results-placeholder-icon" style={{ background: '#D8F3DC', borderColor: '#B7E4C7' }}>
              <Zap size={32} color="#2D6A4F" />
            </div>
            <h3>Simulating Extraction Kinetics...</h3>
            <p>
              {compareAllMode
                ? 'Executing simultaneous PyTorch neural inference across NODE, NODE Augmented, DNN, and TabNet...'
                : `Running neural network inference using ${activeModel?.name} across the specified reaction timeline.`}
            </p>
          </div>
        )}

        {/* Multi-Model Benchmark Suite View */}
        {multiResults && !isLoading && (
          <div className="results-content animate-fade-in">
            <MultiModelBenchmarkSuite
              multiResults={multiResults}
              formData={formData}
              ensembleYield={ensembleData?.ensembleYield}
              bestModelKey={ensembleData?.bestModel}
            />

            {/* Action Bar */}
            <div className="action-bar" style={{ marginTop: 24 }}>
              <button className="action-btn" onClick={handleDownloadPDF} title="Download printable Multi-Model PDF Report">
                <Download size={16} /> Export Multi-Model PDF Report
              </button>
              <button className="action-btn" onClick={handleDownloadCSV} title="Export All 4 Models CSV Data">
                <Download size={16} /> Export All Models CSV
              </button>
              <button
                className="action-btn"
                onClick={handleSaveToDatabase}
                style={savedSuccess ? { background: '#D8F3DC', borderColor: '#52B788', color: '#1B4332' } : {}}
              >
                {savedSuccess ? <Check size={16} /> : <FileText size={16} />}
                {savedSuccess ? 'Saved Benchmark Report!' : 'Save Benchmark to Reports'}
              </button>
              <button className="action-btn" onClick={handleAddToComparison}>
                <GitCompareArrows size={16} /> Open in Comparison Studio
              </button>
              <button
                className="action-btn"
                onClick={() => {
                  if (!isAuthenticated) {
                    openAuthModal('/history');
                  } else {
                    navigate('/history');
                  }
                }}
              >
                <Clock size={16} /> View History
              </button>
            </div>
          </div>
        )}

        {/* Single-Model Results View */}
        {result && !multiResults && !isLoading && (
          <div className="results-content animate-fade-in">
            {/* Model Badge */}
            <div className="result-model-badge">
              <span className="result-model-icon">{activeModel?.Icon && <activeModel.Icon size={20} />}</span>
              <span>Predicted with <strong>{activeModel?.name}</strong> Architecture</span>
              <span className="result-model-accuracy">R² {activeModel?.r2} ({activeModel?.accuracy}% Benchmark Accuracy)</span>
            </div>

            {/* 3 Metric Cards */}
            <div className="metrics-row-3">
              <MetricCard label="Predicted Lignin Yield" value={result.ligninYield} unit=" %" color="#2D6A4F" />
              <MetricCard label="Optimal Reaction Time" value={result.recommendedTime} unit=" min" color="#1B7A5C" />
              <MetricCard label="Process Performance" value={result.performance} color={getPerformanceColor(result.performance)} />
            </div>

            {/* Confidence Bar */}
            <div className="confidence-wrapper">
              <ConfidenceBar value={result.confidence} />
            </div>

            {/* Multi-Chart Analytics & Kinetic Suite */}
            <PredictionChartsSuite
              result={result}
              formData={formData}
            />

            {/* Action Bar */}
            <div className="action-bar">
              <button className="action-btn" onClick={handleDownloadPDF} title="Download printable PDF Report">
                <Download size={16} /> Export PDF Report
              </button>
              <button className="action-btn" onClick={handleDownloadCSV} title="Export CSV Data & Kinetic Curve">
                <Download size={16} /> Export CSV
              </button>
              <button
                className="action-btn"
                onClick={handleSaveToDatabase}
                style={savedSuccess ? { background: '#D8F3DC', borderColor: '#52B788', color: '#1B4332' } : {}}
              >
                {savedSuccess ? <Check size={16} /> : <FileText size={16} />}
                {savedSuccess ? 'Saved to Reports!' : 'Save to Reports'}
              </button>
              <button className="action-btn" onClick={handleAddToComparison}>
                <GitCompareArrows size={16} /> Add to Comparison
              </button>
              <button
                className="action-btn"
                onClick={() => {
                  if (!isAuthenticated) {
                    openAuthModal('/history');
                  } else {
                    navigate('/history');
                  }
                }}
              >
                <Clock size={16} /> View History
              </button>
            </div>
          </div>
        )}
      </div>
      </div>
    </div>
  );
}