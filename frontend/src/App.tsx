import { Routes, Route } from 'react-router-dom';
import ProjectListPage from './pages/ProjectListPage';
import ImageBrowserPage from './pages/ImageBrowserPage';
import AnnotationWorkspace from './pages/AnnotationWorkspace';

function App() {
  return (
    <div className="min-h-screen bg-gray-50">
      <Routes>
        <Route path="/" element={<ProjectListPage />} />
        <Route path="/projects/:projectId" element={<ImageBrowserPage />} />
        <Route path="/projects/:projectId/images/:filename" element={<AnnotationWorkspace />} />
      </Routes>
    </div>
  );
}

export default App;
