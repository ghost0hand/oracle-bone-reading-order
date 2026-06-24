import { useEffect, useState, useCallback, useRef } from 'react';
import { useParams, useNavigate } from 'react-router-dom';
import { getImageWithAnnotations } from '../api/images';
import { startPreannotation, pollPreannotationTask } from '../api/annotations';
import { resolveCategories } from '../api/characters';
import { useAnnotationStore } from '../stores/annotationStore';
import AnnotationCanvas from '../components/annotation/AnnotationCanvas';
import CanvasToolbar from '../components/annotation/CanvasToolbar';
import BoxInspector from '../components/annotation/BoxInspector';
import SaveIndicator from '../components/annotation/SaveIndicator';
import LoadingSpinner from '../components/common/LoadingSpinner';
import { useAutoSave } from '../hooks/useAutoSave';
import { useUndoRedo } from '../hooks/useUndoRedo';

export default function AnnotationWorkspace() {
  const { projectId, filename } = useParams<{ projectId: string; filename: string }>();
  const navigate = useNavigate();
  const store = useAnnotationStore();
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [imageUrl, setImageUrl] = useState('');
  const [imgSize, setImgSize] = useState<{ w: number; h: number } | null>(null);
  const { canUndo, canRedo, takeSnapshot, undo, redo } = useUndoRedo();
  const [aiRunning, setAiRunning] = useState(false);
  const pollRef = useRef<ReturnType<typeof setInterval> | null>(null);

  // Reload annotations from server
  const reloadAnnotations = useCallback(async () => {
    if (!projectId || !filename) return;
    const decoded = decodeURIComponent(filename);
    try {
      const data = await getImageWithAnnotations(projectId, decoded);
      if (data.annotations) {
        store.loadAnnotations(
          data.annotations.characters,
          data.annotations.edges,
          data.annotations.chains,
        );
      }
    } catch { /* ignore reload errors */ }
  }, [projectId, filename, store]);

  // Per-image AI annotate
  const handleAiAnnotate = async () => {
    if (!projectId || !filename) return;
    setAiRunning(true);
    try {
      const fname = decodeURIComponent(filename);
      const { task_id } = await startPreannotation(projectId, {
        image_ids: [fname],
        det_conf: 0.2,
      });
      pollRef.current = setInterval(async () => {
        try {
          const status = await pollPreannotationTask(task_id);
          if (status.status === 'completed' || status.status === 'failed') {
            clearInterval(pollRef.current!);
            pollRef.current = null;
            setAiRunning(false);
            if (status.status === 'completed') {
              await reloadAnnotations();
            } else {
              store.setToast(`AI 标注失败: ${status.errors[0]?.error || '未知错误'}`);
              setTimeout(() => store.setToast(''), 4000);
            }
          }
        } catch { /* ignore poll errors */ }
      }, 2000);
    } catch (e: any) {
      setAiRunning(false);
      store.setToast('AI 标注启动失败: ' + (e.response?.data?.detail || e.message));
      setTimeout(() => store.setToast(''), 4000);
    }
  };

  // Cleanup poll on unmount
  useEffect(() => {
    return () => { if (pollRef.current) clearInterval(pollRef.current); };
  }, []);

  // Load data
  useEffect(() => {
    if (!projectId || !filename) return;
    const decoded = decodeURIComponent(filename);
    store.setProject(projectId, decoded);

    (async () => {
      try {
        setLoading(true);
        const data = await getImageWithAnnotations(projectId, decoded);
        setImageUrl(data.image.url);
        setImgSize({ w: data.image.width, h: data.image.height });
        if (data.annotations) {
          store.loadAnnotations(
            data.annotations.characters,
            data.annotations.edges,
            data.annotations.chains,
          );
        }
      } catch (e: any) {
        setError(e.message || 'Failed to load image');
      } finally {
        setLoading(false);
      }
    })();
  }, [projectId, filename]);

  // Resolve category strings → display characters
  const [resolved, setResolved] = useState<Record<string, string>>({});
  useEffect(() => {
    const cats = store.characters.map((c) => c.category).filter(Boolean);
    if (cats.length === 0) { setResolved({}); return; }
    let cancelled = false;
    resolveCategories(cats).then((m) => { if (!cancelled) setResolved(m); }).catch(() => {});
    return () => { cancelled = true; };
  }, [store.characters]);

  // Auto-save (runs when store becomes dirty)
  const saveStatus = useAutoSave(projectId || '', filename ? decodeURIComponent(filename) : '');

  // Wrap state-changing actions with undo snapshot
  const wrappedUpdateChar = useCallback(
    (id: number, updates: any) => {
      takeSnapshot({ characters: store.characters, edges: store.edges, chains: store.chains });
      store.updateCharacter(id, updates);
    },
    [store, takeSnapshot],
  );

  const wrappedAddEdge = useCallback(
    (source: number, target: number) => {
      takeSnapshot({ characters: store.characters, edges: store.edges, chains: store.chains });
      const ok = store.addEdge(source, target);
      if (ok) {
        store.setToast(`已连线 #${source}→#${target}`);
        setTimeout(() => store.setToast(''), 2000);
      } else {
        setTimeout(() => store.setToast(''), 3000);
      }
    },
    [store, takeSnapshot],
  );

  const wrappedRemoveEdge = useCallback(
    (source: number, target: number) => {
      takeSnapshot({ characters: store.characters, edges: store.edges, chains: store.chains });
      store.removeEdge(source, target);
    },
    [store, takeSnapshot],
  );

  const wrappedDeleteChar = useCallback(
    (id: number) => {
      takeSnapshot({ characters: store.characters, edges: store.edges, chains: store.chains });
      store.deleteCharacter(id);
      setTimeout(() => store.setToast(''), 2000);
    },
    [store, takeSnapshot],
  );

  const wrappedAddChar = useCallback(
    (bbox: [number, number, number, number]) => {
      takeSnapshot({ characters: store.characters, edges: store.edges, chains: store.chains });
      store.addCharacter(bbox);
      setTimeout(() => store.setToast(''), 2000);
    },
    [store, takeSnapshot],
  );

  const handleUndo = useCallback(() => {
    const prev = undo();
    if (prev) {
      store.loadAnnotations(prev.characters, prev.edges, prev.chains);
    }
  }, [undo, store]);

  const handleRedo = useCallback(() => {
    const next = redo();
    if (next) {
      store.loadAnnotations(next.characters, next.edges, next.chains);
    }
  }, [redo, store]);

  if (loading) return <LoadingSpinner text="Loading image..." />;
  if (error) return <div className="p-8 text-red-500">{error}</div>;
  if (!projectId || !filename || !imgSize) return null;

  return (
    <div className="flex flex-col h-screen">
      {/* Top bar */}
      <div className="flex items-center justify-between px-4 py-2 bg-white border-b border-gray-200 shrink-0">
        <div className="flex items-center gap-3">
          <button onClick={() => navigate(`/projects/${projectId}`)} className="text-blue-600 hover:underline text-sm">
            ← Back
          </button>
          <h2 className="font-semibold text-gray-800 text-sm">{decodeURIComponent(filename)}</h2>
          <SaveIndicator status={saveStatus} />
          <button
            onClick={handleAiAnnotate}
            disabled={aiRunning}
            className="px-3 py-1 text-xs rounded bg-purple-600 text-white hover:bg-purple-700 disabled:opacity-50 font-medium"
          >
            {aiRunning ? '⏳ AI 标注中...' : '🤖 AI 标注此页'}
          </button>
        </div>
        <CanvasToolbar
          mode={store.canvasMode}
          onModeChange={store.setCanvasMode}
          canUndo={canUndo}
          canRedo={canRedo}
          onUndo={handleUndo}
          onRedo={handleRedo}
        />
      </div>

      {/* Validation toast */}
      {store.lastToast && (
        <div className="absolute top-14 left-1/2 -translate-x-1/2 z-50 bg-red-600 text-white px-4 py-2 rounded-lg shadow-lg text-sm font-medium animate-pulse">
          ⚠ {store.lastToast}
        </div>
      )}

      {/* Main content: Canvas + Sidebar */}
      <div className="flex flex-1 overflow-hidden relative">
        {/* Canvas */}
        <div className="flex-1 relative bg-gray-200">
          <AnnotationCanvas
            imageUrl={imageUrl}
            imgWidth={imgSize.w}
            imgHeight={imgSize.h}
            characters={store.characters}
            edges={store.edges}
            chains={store.chains}
            resolved={resolved}
            selectedCharId={store.selectedCharId}
            selectedEdge={store.selectedEdge}
            canvasMode={store.canvasMode}
            sourceCharId={store.sourceCharId}
            onSelectChar={store.selectChar}
            onSelectEdge={store.selectEdge}
            onClearSelection={store.clearSelection}
            onUpdateCharacter={wrappedUpdateChar}
            onAddEdge={wrappedAddEdge}
            onRemoveEdge={wrappedRemoveEdge}
            onDeleteCharacter={wrappedDeleteChar}
            onSetSourceChar={store.setSourceChar}
            onModeChange={store.setCanvasMode}
            onAddCharacter={wrappedAddChar}
          />
        </div>

        {/* Sidebar */}
        <div className="w-80 bg-white border-l border-gray-200 overflow-y-auto shrink-0">
          <BoxInspector
            selectedCharId={store.selectedCharId}
            characters={store.characters}
            chains={store.chains}
            edges={store.edges}
            resolved={resolved}
            onUpdateCharacter={wrappedUpdateChar}
            onRemoveEdge={wrappedRemoveEdge}
            onAddEdge={wrappedAddEdge}
            onDeleteCharacter={wrappedDeleteChar}
            onSelectChar={store.selectChar}
            selectedEdge={store.selectedEdge}
          />
        </div>
      </div>
    </div>
  );
}
