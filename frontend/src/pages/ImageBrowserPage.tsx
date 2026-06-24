import { useEffect, useState, useCallback, useRef } from 'react';
import { useParams, useNavigate } from 'react-router-dom';
import { getProjectImages } from '../api/projects';
import { startPreannotation, pollPreannotationTask } from '../api/annotations';
import { getThumbnailUrl } from '../api/images';
import type { ImageInfo } from '../types/project';
import type { TaskStatus } from '../types/annotation';
import LoadingSpinner from '../components/common/LoadingSpinner';
import client from '../api/client';

interface SearchResult { filename: string; chain_index: number; chain_text: string; match_char_count: number; }

function formatTime(sec: number): string {
  if (sec < 60) return `${sec}s`;
  const m = Math.floor(sec / 60);
  const s = sec % 60;
  return `${m}m ${s}s`;
}

export default function ImageBrowserPage() {
  const { projectId } = useParams<{ projectId: string }>();
  const navigate = useNavigate();
  const [images, setImages] = useState<ImageInfo[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  // Pre-annotation state
  const [preannotating, setPreannotating] = useState(false);
  const [taskStatus, setTaskStatus] = useState<TaskStatus | null>(null);
  const pollRef = useRef<ReturnType<typeof setInterval> | null>(null);

  // Search state
  const [searchQ, setSearchQ] = useState('');
  const [searchResults, setSearchResults] = useState<SearchResult[] | null>(null);
  const [searching, setSearching] = useState(false);

  // Timer for progress display
  const [elapsed, setElapsed] = useState(0);

  const fetchImages = useCallback(async () => {
    if (!projectId) return;
    try {
      setLoading(true);
      const data = await getProjectImages(projectId);
      setImages(data);
    } catch (e: any) {
      setError(e.message || 'Failed to load images');
    } finally {
      setLoading(false);
    }
  }, [projectId]);

  useEffect(() => {
    fetchImages();
    return () => {
      if (pollRef.current) clearInterval(pollRef.current);
    };
  }, [fetchImages]);

  const handleSearch = async (q: string) => {
    setSearchQ(q);
    if (!q.trim()) { setSearchResults(null); return; }
    setSearching(true);
    try {
      const res = await client.get(`/projects/${projectId}/search`, { params: { q: q.trim() } });
      setSearchResults(res.data.results);
    } catch { setSearchResults([]); }
    finally { setSearching(false); }
  };

  const handlePreannotate = async () => {
    if (!projectId) return;
    setPreannotating(true);
    setElapsed(0);
    setError(null);
    const startTime = Date.now();
    const timer = setInterval(() => setElapsed(Math.floor((Date.now() - startTime) / 1000)), 1000);
    try {
      const { task_id } = await startPreannotation(projectId);
      // Poll for progress
      pollRef.current = setInterval(async () => {
        try {
          const status = await pollPreannotationTask(task_id);
          setTaskStatus(status);
          if (status.status === 'completed' || status.status === 'failed') {
            clearInterval(pollRef.current!);
            clearInterval(timer);
            pollRef.current = null;
            setPreannotating(false);
            fetchImages();
          }
        } catch {
          // ignore poll errors
        }
      }, 2000);
    } catch (e: any) {
      setError('Pre-annotation failed: ' + (e.response?.data?.detail || e.message));
      setPreannotating(false);
    }
  };

  if (!projectId) return null;

  return (
    <div className="max-w-6xl mx-auto px-4 py-8">
      <div className="flex items-center justify-between mb-6">
        <div>
          <button onClick={() => navigate('/')} className="text-blue-600 hover:underline text-sm mb-2 block">
            ← Back to Projects
          </button>
          <h1 className="text-2xl font-bold text-gray-900">Images</h1>
          <p className="text-sm text-gray-500 mt-1">{images.length} images</p>
          <div className="mt-3">
            <input
              type="text" value={searchQ}
              onChange={(e) => handleSearch(e.target.value)}
              placeholder="🔍 Search text in annotations..."
              className="w-full max-w-md border border-gray-300 rounded-lg px-3 py-1.5 text-sm focus:outline-none focus:ring-2 focus:ring-blue-400"
            />
          </div>
        </div>
        <div className="flex items-center gap-2">
        <button
          onClick={handlePreannotate}
          disabled={preannotating || images.length === 0}
          className="px-5 py-2.5 bg-purple-600 text-white rounded-lg hover:bg-purple-700 disabled:opacity-50 text-sm font-medium"
        >
          {preannotating ? 'Running...' : '⚡ Pre-annotate All'}
        </button>
        <a
          href={`/api/projects/${projectId}/export?format=data`}
          download
          className="px-5 py-2.5 bg-green-600 text-white rounded-lg hover:bg-green-700 text-sm font-medium"
        >
          📥 Export (data.json)
        </a>
        <a
          href={`/api/projects/${projectId}/export?format=raw`}
          download
          className="px-5 py-2.5 bg-gray-600 text-white rounded-lg hover:bg-gray-700 text-sm font-medium"
        >
          📋 Export (raw)
        </a>
        </div>
      </div>

      {/* Search results */}
      {searchResults && (
        <div className="mb-4 p-3 bg-blue-50 border border-blue-200 rounded-lg">
          {searching ? <p className="text-sm text-blue-600">Searching...</p> :
           searchResults.length === 0 ? <p className="text-sm text-gray-500">No results found for "{searchQ}"</p> :
           <>
             <p className="text-sm font-medium text-blue-800 mb-2">{searchResults.length} result(s) for "{searchQ}"</p>
             <div className="space-y-1 max-h-40 overflow-y-auto">
               {searchResults.map((r, i) => (
                 <div key={i} className="text-sm flex items-center gap-2">
                   <button onClick={() => navigate(`/projects/${projectId}/images/${encodeURIComponent(r.filename)}`)}
                     className="text-blue-600 hover:underline font-mono text-xs">{r.filename}</button>
                   <span className="text-gray-400">chain {r.chain_index}:</span>
                   <span className="text-gray-800 font-medium">{r.chain_text}</span>
                 </div>
               ))}
             </div>
           </>}
        </div>
      )}

      {/* Pre-annotation progress bar */}
      {taskStatus && taskStatus.status !== 'completed' && (
        <div className="mb-4 p-3 bg-purple-50 border border-purple-200 rounded-lg">
          <div className="flex items-center justify-between mb-1.5">
            <span className="text-sm font-medium text-purple-700">
              {taskStatus.status === 'failed' ? '❌ Failed' : '⚡ Pre-annotating...'}
            </span>
            <span className="text-xs text-purple-500">
              {taskStatus.completed} / {taskStatus.total_images}
              {taskStatus.errors.length > 0 && <span className="text-red-400 ml-1">({taskStatus.errors.length} errors)</span>}
            </span>
          </div>
          <div className="w-full bg-purple-200 rounded-full h-2.5 mb-1.5">
            <div
              className={`h-2.5 rounded-full transition-all duration-500 ${taskStatus.status === 'failed' ? 'bg-red-500' : 'bg-purple-600'}`}
              style={{ width: `${taskStatus.total_images > 0 ? (taskStatus.completed / taskStatus.total_images * 100) : 0}%` }}
            />
          </div>
          <div className="flex justify-between text-xs text-gray-400">
            <span>⏱ {formatTime(elapsed)}</span>
            {taskStatus.completed > 0 && taskStatus.status === 'running' && (
              <span>⏳ ~{formatTime(Math.max(0, Math.round(elapsed / taskStatus.completed * (taskStatus.total_images - taskStatus.completed))))} left</span>
            )}
            <span>{taskStatus.total_images > 0 ? Math.round(taskStatus.completed / taskStatus.total_images * 100) : 0}%</span>
          </div>
        </div>
      )}

      {error && <p className="text-red-500 mb-4 text-sm">{error}</p>}

      {loading && <LoadingSpinner text="Loading images..." />}

      {!loading && images.length === 0 && (
        <div className="text-center py-16 text-gray-400">
          <p className="text-lg">No images in this project</p>
        </div>
      )}

      {!loading && images.length > 0 && (
        <div className="grid grid-cols-2 sm:grid-cols-3 md:grid-cols-4 lg:grid-cols-5 gap-3">
          {images.map((img) => (
            <div
              key={img.id}
              onClick={() => navigate(`/projects/${projectId}/images/${encodeURIComponent(img.id)}`)}
              className="bg-white rounded-lg border border-gray-200 shadow-sm hover:shadow-md transition-shadow cursor-pointer overflow-hidden"
            >
              <div className="aspect-square bg-gray-100 relative">
                <img
                  src={getThumbnailUrl(projectId, img.id)}
                  alt={img.filename}
                  className="w-full h-full object-contain"
                  loading="lazy"
                />
                {/* Status badges */}
                <div className="absolute top-1 right-1 flex flex-col gap-0.5">
                  {img.pre_annotated && (
                    <span className="text-xs bg-purple-500 text-white px-1.5 py-0.5 rounded">AI</span>
                  )}
                  {img.user_modified && (
                    <span className="text-xs bg-orange-500 text-white px-1.5 py-0.5 rounded">Edited</span>
                  )}
                </div>
              </div>
              <div className="p-2">
                <p className="text-xs font-medium text-gray-700 truncate" title={img.filename}>
                  {img.filename}
                </p>
                {img.char_count > 0 && (
                  <p className="text-xs text-gray-400">{img.char_count} characters</p>
                )}
              </div>
            </div>
          ))}
        </div>
      )}
    </div>
  );
}
