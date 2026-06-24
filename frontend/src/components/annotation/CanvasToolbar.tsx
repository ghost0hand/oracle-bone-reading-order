import type { CanvasMode } from '../../types/annotation';

interface Props {
  mode: CanvasMode;
  onModeChange: (mode: CanvasMode) => void;
  canUndo: boolean;
  canRedo: boolean;
  onUndo: () => void;
  onRedo: () => void;
}

export default function CanvasToolbar({
  mode,
  onModeChange,
  canUndo,
  canRedo,
  onUndo,
  onRedo,
}: Props) {
  const btnClass = (active: boolean) =>
    `px-3 py-1.5 text-xs font-medium rounded border transition-colors ${
      active
        ? 'bg-blue-600 text-white border-blue-600'
        : 'bg-white text-gray-700 border-gray-300 hover:bg-gray-100'
    }`;

  return (
    <div className="flex items-center gap-2">
      <span className="text-xs text-gray-400 mr-1">Tool:</span>
      <button onClick={() => onModeChange('select')} className={btnClass(mode === 'select')}>
        🖱 Select
      </button>
      <button onClick={() => onModeChange('add_edge')} className={btnClass(mode === 'add_edge')}>
        🔗 Add Edge
      </button>
      <button onClick={() => onModeChange('add_box')} className={btnClass(mode === 'add_box')}>
        📦 Add Box
      </button>
      <button onClick={() => onModeChange('delete')} className={btnClass(mode === 'delete')}>
        🗑 Delete
      </button>
      <div className="w-px h-5 bg-gray-300 mx-1" />
      <button
        onClick={onUndo}
        disabled={!canUndo}
        className="px-2 py-1.5 text-xs border border-gray-300 rounded hover:bg-gray-100 disabled:opacity-30"
        title="Undo (Ctrl+Z)"
      >
        ↩
      </button>
      <button
        onClick={onRedo}
        disabled={!canRedo}
        className="px-2 py-1.5 text-xs border border-gray-300 rounded hover:bg-gray-100 disabled:opacity-30"
        title="Redo (Ctrl+Y)"
      >
        ↪
      </button>
    </div>
  );
}
