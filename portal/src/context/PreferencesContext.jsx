import { createContext, useContext, useState, useEffect, useCallback } from 'react';
import { useAuth } from './AuthContext';
import {
  getUserTempUnit,
  getTempSymbol,
  getTempUnitLabel,
  convertTempFromCelsius,
  convertTempToCelsius,
  formatTemperature,
  getTempRange,
} from '../utils/tempConverter';

const DEFAULT_PREFERENCES = {
  defaultModel: 'node',
  tempUnit: 'celsius',
  autoSave: true,
  highPerformanceThreshold: 70,
};

const PreferencesContext = createContext(null);

/*
 * Preferences are stored per account ("user_research_prefs:<userId>", or ":guest"),
 * so a new account never inherits another account's saved choices on a shared browser.
 * The active preferences are also mirrored to the legacy "user_research_prefs" key,
 * which non-React helpers (tempConverter, PDF/CSV export) read synchronously.
 */
const ACTIVE_KEY = 'user_research_prefs';
const storageKeyFor = (userId) => `${ACTIVE_KEY}:${userId || 'guest'}`;

function loadPreferences(userId) {
  try {
    const saved = localStorage.getItem(storageKeyFor(userId));
    return saved ? { ...DEFAULT_PREFERENCES, ...JSON.parse(saved) } : DEFAULT_PREFERENCES;
  } catch {
    return DEFAULT_PREFERENCES;
  }
}

function mirrorActive(prefs) {
  try {
    localStorage.setItem(ACTIVE_KEY, JSON.stringify(prefs));
  } catch {
    // storage unavailable (private mode / quota) – preferences still work in memory
  }
}

export function PreferencesProvider({ children }) {
  const { user } = useAuth();
  const userId = user?.id || null;

  const [prefsUserId, setPrefsUserId] = useState(userId);
  const [preferences, setPreferencesState] = useState(() => loadPreferences(userId));

  // Switch to the signed-in account's own preferences (or defaults) when the user changes
  if (prefsUserId !== userId) {
    setPrefsUserId(userId);
    setPreferencesState(loadPreferences(userId));
  }

  // Keep the legacy key in sync for synchronous readers
  useEffect(() => {
    mirrorActive(preferences);
  }, [preferences]);

  const updatePreferences = useCallback((newPrefs) => {
    setPreferencesState((prev) => {
      const updated = typeof newPrefs === 'function' ? newPrefs(prev) : { ...prev, ...newPrefs };
      try {
        localStorage.setItem(storageKeyFor(userId), JSON.stringify(updated));
        mirrorActive(updated);
        window.dispatchEvent(new CustomEvent('user_research_prefs_updated', { detail: updated }));
      } catch (err) {
        console.error('Failed to save user research preferences:', err);
      }
      return updated;
    });
  }, [userId]);

  // Listen for preference changes from other components/windows
  useEffect(() => {
    const handleStorage = (e) => {
      if (e.key === storageKeyFor(userId) && e.newValue) {
        try {
          setPreferencesState({ ...DEFAULT_PREFERENCES, ...JSON.parse(e.newValue) });
        } catch {
          // ignore malformed values written by other tabs
        }
      }
    };
    const handleCustom = (e) => {
      if (e.detail) {
        setPreferencesState({ ...DEFAULT_PREFERENCES, ...e.detail });
      }
    };

    window.addEventListener('storage', handleStorage);
    window.addEventListener('user_research_prefs_updated', handleCustom);
    return () => {
      window.removeEventListener('storage', handleStorage);
      window.removeEventListener('user_research_prefs_updated', handleCustom);
    };
  }, [userId]);

  const tempUnit = preferences.tempUnit || 'celsius';
  const tempSymbol = getTempSymbol(tempUnit);
  const tempUnitLabel = getTempUnitLabel(tempUnit);

  const convertTempFromC = useCallback(
    (cVal) => convertTempFromCelsius(cVal, tempUnit),
    [tempUnit]
  );

  const convertTempToC = useCallback(
    (val) => convertTempToCelsius(val, tempUnit),
    [tempUnit]
  );

  const formatTemp = useCallback(
    (cVal, showUnit = true) => formatTemperature(cVal, tempUnit, showUnit),
    [tempUnit]
  );

  const getRange = useCallback(
    (minC = 60, maxC = 200) => getTempRange(minC, maxC, tempUnit),
    [tempUnit]
  );

  const value = {
    preferences,
    updatePreferences,
    tempUnit,
    tempSymbol,
    tempUnitLabel,
    convertTempFromC,
    convertTempToC,
    formatTemp,
    getTempRange: getRange,
  };

  return (
    <PreferencesContext.Provider value={value}>
      {children}
    </PreferencesContext.Provider>
  );
}

export function usePreferences() {
  const ctx = useContext(PreferencesContext);
  if (!ctx) {
    // Fallback if rendered outside provider
    const unit = getUserTempUnit();
    return {
      preferences: DEFAULT_PREFERENCES,
      updatePreferences: () => {},
      tempUnit: unit,
      tempSymbol: getTempSymbol(unit),
      tempUnitLabel: getTempUnitLabel(unit),
      convertTempFromC: (v) => convertTempFromCelsius(v, unit),
      convertTempToC: (v) => convertTempToCelsius(v, unit),
      formatTemp: (v, s = true) => formatTemperature(v, unit, s),
      getTempRange: (min, max) => getTempRange(min, max, unit),
    };
  }
  return ctx;
}
