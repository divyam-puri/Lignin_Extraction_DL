import { Navigate, Outlet, useLocation } from 'react-router-dom';
import { useAuth } from '../../context/AuthContext';

/**
 * Route guard: renders the nested routes only for signed-in users.
 * Guests are sent to /login, which returns them to the page they asked for.
 */
export default function RequireAuth() {
  const { isAuthenticated, loading } = useAuth();
  const location = useLocation();

  if (!isAuthenticated) {
    if (loading) return null; // session check still running
    return <Navigate to="/login" replace state={{ from: location }} />;
  }

  return <Outlet />;
}
