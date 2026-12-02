// Per-page SEO metadata. Used at runtime (RouteMeta in App.jsx) and at build time
// (vite.config.js writes a pre-filled HTML file for each public route, so crawlers and
// link previews see the right title/description without running JavaScript).

export const SITE_URL = 'https://lignin-portal.krishgupta.dev';
export const SITE_NAME = 'Lignin Portal';
export const OG_IMAGE = `${SITE_URL}/og-image.png`;

export const PUBLIC_ROUTES = {
  '/': {
    title: 'Lignin Portal – AI Lignin Removal Predictor for Deep Eutectic Solvents',
    description:
      'Predict lignin removal from biomass with deep eutectic solvents (DES) using explainable deep learning. NODE model, blind-test R² 0.87, SHAP insights. Free to try.',
  },
  '/predict': {
    title: 'Lignin Yield Predictor – Run a DES Pretreatment Prediction | Lignin Portal',
    description:
      'Choose a biomass feedstock and deep eutectic solvent, set temperature, time and solid-liquid ratio, and get an instant AI prediction of lignin removal with a yield curve.',
  },
  '/about': {
    title: 'About the Research – Explainable Deep Learning for Lignin Removal | Lignin Portal',
    description:
      'How the Lignin Portal models (NODE, DNN, TabNet) were trained on published DES pretreatment data, how SHAP explains predictions, and the team behind the project.',
  },
};

// Pages that exist but should not appear in search results.
export const NOINDEX_ROUTES = {
  '/login': { title: 'Sign In | Lignin Portal' },
  '/signup': { title: 'Create an Account | Lignin Portal' },
  '/history': { title: 'Prediction History | Lignin Portal' },
  '/compare': { title: 'Compare Predictions | Lignin Portal' },
  '/reports': { title: 'Research Reports | Lignin Portal' },
  '/profile': { title: 'Your Profile | Lignin Portal' },
};

export function getRouteMeta(pathname) {
  const path = pathname.length > 1 ? pathname.replace(/\/+$/, '') : pathname;
  if (PUBLIC_ROUTES[path]) {
    return { ...PUBLIC_ROUTES[path], path, index: true };
  }
  const priv = NOINDEX_ROUTES[path];
  return {
    title: priv?.title ?? `Page Not Found | ${SITE_NAME}`,
    description: PUBLIC_ROUTES['/'].description,
    path,
    index: false,
  };
}
