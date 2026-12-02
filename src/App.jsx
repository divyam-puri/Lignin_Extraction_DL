import { lazy, Suspense } from 'react';
import { BrowserRouter, Routes, Route } from 'react-router-dom';
import { AuthProvider } from './context/AuthContext';
import { PreferencesProvider } from './context/PreferencesContext';
import { NotifyProvider } from './context/NotifyContext';
import Layout from './components/Layout/Layout';
import RequireAuth from './components/Auth/RequireAuth';
import RouteMeta from './seo/RouteMeta';

const Home = lazy(() => import('./pages/Home'));
const Predict = lazy(() => import('./pages/Predict'));
const History = lazy(() => import('./pages/History'));
const Compare = lazy(() => import('./pages/Compare'));
const Reports = lazy(() => import('./pages/Reports'));
const About = lazy(() => import('./pages/About'));
const Login = lazy(() => import('./pages/Login'));
const Signup = lazy(() => import('./pages/Signup'));
const Profile = lazy(() => import('./pages/Profile'));

function PageLoading() {
  return (
    <div
      role="status"
      style={{
        minHeight: '50vh',
        display: 'grid',
        placeItems: 'center',
        color: '#2C6045',
      }}
    >
      Loading page…
    </div>
  );
}

export default function App() {
  return (
    <AuthProvider>
      <PreferencesProvider>
        <NotifyProvider>
        <BrowserRouter>
          <RouteMeta />
          <Suspense fallback={<PageLoading />}>
            <Routes>
              {/* Auth pages without Layout */}
              <Route path="/login" element={<Login />} />
              <Route path="/signup" element={<Signup />} />

              {/* Main pages with Layout */}
              <Route element={<Layout />}>
                <Route path="/" element={<Home />} />
                <Route path="/about" element={<About />} />
                {/* Guests can view this page; running a prediction asks them to sign in */}
                <Route path="/predict" element={<Predict />} />

                {/* Signed-in users only; guests are redirected to /login */}
                <Route element={<RequireAuth />}>
                  <Route path="/history" element={<History />} />
                  <Route path="/compare" element={<Compare />} />
                  <Route path="/reports" element={<Reports />} />
                  <Route path="/profile" element={<Profile />} />
                </Route>
              </Route>
            </Routes>
          </Suspense>
        </BrowserRouter>
        </NotifyProvider>
      </PreferencesProvider>
    </AuthProvider>
  );
}


