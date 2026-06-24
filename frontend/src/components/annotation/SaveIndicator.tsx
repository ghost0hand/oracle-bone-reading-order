interface Props {
  status: 'idle' | 'saving' | 'saved' | 'error';
}

export default function SaveIndicator({ status }: Props) {
  if (status === 'idle') return null;

  const config = {
    saving: { text: 'Saving...', color: 'text-yellow-600 bg-yellow-50' },
    saved: { text: '✓ Saved', color: 'text-green-600 bg-green-50' },
    error: { text: '✕ Save failed', color: 'text-red-600 bg-red-50' },
  }[status];

  return (
    <span className={`text-xs px-2 py-0.5 rounded ${config?.color || ''}`}>
      {config?.text}
    </span>
  );
}
