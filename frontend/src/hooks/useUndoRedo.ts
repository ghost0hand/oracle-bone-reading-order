import { useState, useCallback } from 'react';
import { MAX_UNDO_STEPS } from '../utils/constants';

interface Snapshot {
  characters: any[];
  edges: any[];
  chains: any[];
}

export function useUndoRedo() {
  const [past, setPast] = useState<Snapshot[]>([]);
  const [future, setFuture] = useState<Snapshot[]>([]);

  const takeSnapshot = useCallback(
    (current: Snapshot): Snapshot => {
      setPast((prev) => [...prev.slice(-(MAX_UNDO_STEPS - 1)), current]);
      setFuture([]);
      return current;
    },
    [],
  );

  const undo = useCallback((): Snapshot | null => {
    if (past.length === 0) return null;
    const prev = past[past.length - 1];
    setPast((p) => p.slice(0, -1));
    setFuture((f) => [prev, ...f]);
    return prev;
  }, [past]);

  const redo = useCallback((): Snapshot | null => {
    if (future.length === 0) return null;
    const next = future[0];
    setFuture((f) => f.slice(1));
    setPast((p) => [...p, next]);
    return next;
  }, [future]);

  const clear = useCallback(() => {
    setPast([]);
    setFuture([]);
  }, []);

  return {
    canUndo: past.length > 0,
    canRedo: future.length > 0,
    takeSnapshot,
    undo,
    redo,
    clear,
  };
}
