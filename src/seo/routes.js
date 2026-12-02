// Per-page SEO metadata. Used at runtime (RouteMeta in App.jsx) and at build time
// (vite.config.js writes a pre-filled HTML file for each public route, so crawlers and
// link previews see the right title/description without running JavaScript).

export const SITE_URL = 'https://lignin-portal.krishgupta.dev';
export const SITE_NAME = 'Lignin Portal';
export const OG_IMAGE = `${SITE_URL}/og-image.png`;

// Shared search terms. Google ignores the keywords meta tag for ranking (titles,
// descriptions and page text are what count), but Bing and other engines may read it.
const CORE_KEYWORDS = [
  'lignin predictor',
  'lignin prediction',
  'lignin prediction portal',
  'lignin yield predictor',
  'lignin yield prediction',
  'lignin removal prediction',
  'lignin extraction predictor',
  'delignification prediction',
  'deep eutectic solvent',
  'DES pretreatment',
  'biomass pretreatment',
  'lignocellulosic biomass',
  'machine learning lignin',
  'deep learning lignin',
];

export const PUBLIC_ROUTES = {
  '/': {
    title: 'Lignin Predictor – AI Lignin Removal & Yield Prediction | Lignin Portal',
    description:
      'Lignin Portal is a free AI lignin predictor: predict lignin removal and yield from biomass pretreated with deep eutectic solvents (DES). NODE model, R² 0.87, SHAP insights.',
    keywords: [...CORE_KEYWORDS, 'NODE model', 'SHAP explainability'].join(', '),
  },
  '/predict': {
    title: 'Lignin Yield Predictor – Free Online Lignin Prediction Tool | Lignin Portal',
    description:
      'Free online lignin prediction tool. Choose a biomass feedstock and deep eutectic solvent, set temperature, time and solid-liquid ratio, and get an instant AI prediction of lignin removal.',
    keywords: [
      ...CORE_KEYWORDS,
      'lignin calculator',
      'DES lignin removal',
      'choline chloride',
      'rice straw',
      'bamboo',
    ].join(', '),
  },
  '/about': {
    title: 'About the Lignin Prediction Model – Explainable Deep Learning | Lignin Portal',
    description:
      'How the Lignin Portal lignin prediction models (NODE, DNN, TabNet) were trained on published DES pretreatment data, how SHAP explains each prediction, and the team behind it.',
    keywords: [
      ...CORE_KEYWORDS,
      'lignin prediction model',
      'NODE neural oblivious decision ensembles',
      'TabNet',
      'SHAP explainability',
    ].join(', '),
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
    keywords: PUBLIC_ROUTES['/'].keywords,
    path,
    index: false,
  };
}
