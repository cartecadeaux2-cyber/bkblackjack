import { Navigate, Route, Routes } from 'react-router-dom';
import { DealerPage } from './pages/DealerPage';
import { CameraPage } from './pages/CameraPage';
import { SettingsPage } from './pages/SettingsPage';
import { SimulatePage } from './pages/SimulatePage';

export function App() {
  return (
    <Routes>
      <Route path="/" element={<DealerPage />} />
      <Route path="/camera/:sessionId" element={<CameraPage />} />
      <Route path="/settings" element={<SettingsPage />} />
      <Route path="/simulate" element={<SimulatePage />} />
      <Route path="*" element={<Navigate to="/" replace />} />
    </Routes>
  );
}
