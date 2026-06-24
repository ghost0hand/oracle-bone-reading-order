import { useState, useEffect, useRef } from 'react';
import { saveAnnotations } from '../api/annotations';
import { useAnnotationStore } from '../stores/annotationStore';
import { DEBOUNCE_MS, SAVE_INDICATOR_DURATION_MS } from '../utils/constants';
import type { AnnotationSaveRequest } from '../types/annotation';

export type SaveStatus = 'idle' | 'saving' | 'saved' | 'error';

export function useAutoSave(
  projectId: string,
  filename: string,
): SaveStatus {
  const [status, setStatus] = useState<SaveStatus>('idle');
  const retryRef = useRef(0);
  const timerRef = useRef<ReturnType<typeof setTimeout> | null>(null);

  // Subscribe to store values we care about
  const characters = useAnnotationStore((s) => s.characters);
  const edges = useAnnotationStore((s) => s.edges);
  const chains = useAnnotationStore((s) => s.chains);
  const dirty = useAnnotationStore((s) => s.dirty);

  useEffect(() => {
    if (!dirty || !projectId || !filename) return;

    const doSave = async () => {
      setStatus('saving');
      try {
        const payload: AnnotationSaveRequest = { characters, edges, chains };
        await saveAnnotations(projectId, filename, payload);
        useAnnotationStore.getState().markClean();
        setStatus('saved');
        retryRef.current = 0;
        setTimeout(() => setStatus((s) => (s === 'saved' ? 'idle' : s)), SAVE_INDICATOR_DURATION_MS);
      } catch (e: any) {
        console.error('[autoSave] save failed', e?.response?.data?.detail || e);
        if (retryRef.current < 3) {
          retryRef.current++;
          setTimeout(doSave, 1000 * retryRef.current);
        } else {
          setStatus('error');
        }
      }
    };

    if (timerRef.current) clearTimeout(timerRef.current);
    timerRef.current = setTimeout(doSave, DEBOUNCE_MS);

    return () => {
      if (timerRef.current) clearTimeout(timerRef.current);
    };
  }, [dirty, characters, edges, chains, projectId, filename]);

  // Before unload warning
  useEffect(() => {
    const handler = (e: BeforeUnloadEvent) => {
      if (useAnnotationStore.getState().dirty) {
        e.preventDefault();
        e.returnValue = '';
      }
    };
    window.addEventListener('beforeunload', handler);
    return () => window.removeEventListener('beforeunload', handler);
  }, []);

  return status;
}
