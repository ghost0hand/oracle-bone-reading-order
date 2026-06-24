import { create } from 'zustand';
import type { Character, CanvasMode } from '../types/annotation';

// ---- Cycle / constraint detection ----

interface EdgeCheckResult {
  ok: boolean;
  toast: string;        // user-facing message (empty = success or silent)
  newEdges: [number, number][];  // resulting edges if ok
}

function checkAddEdge(
  currentEdges: [number, number][],
  source: number,
  target: number,
): EdgeCheckResult {
  // 1. Self-loop
  if (source === target) {
    return { ok: false, toast: '不能连接自身', newEdges: currentEdges };
  }

  // 2. Duplicate
  if (currentEdges.some(([u, v]) => u === source && v === target)) {
    return { ok: false, toast: '连线已存在', newEdges: currentEdges };
  }

  // Auto-remove: old outgoing edge from source, AND old incoming edge to target
  let edges = currentEdges.filter(([u, v]) => u !== source && v !== target);

  // Propose new edge
  edges = [...edges, [source, target]];

  // Cycle detection: DFS from target, see if we can reach source
  const adj = new Map<number, number>();
  for (const [u, v] of edges) adj.set(u, v);

  let cur: number | undefined = target;
  const visited = new Set<number>();
  while (cur !== undefined) {
    if (cur === source) {
      return { ok: false, toast: `连接 #${source}→#${target} 会产生环路`, newEdges: currentEdges };
    }
    if (visited.has(cur)) break;
    visited.add(cur);
    cur = adj.get(cur);
  }

  return { ok: true, toast: '', newEdges: edges };
}

export interface AnnotationState {
  // Data
  projectId: string;
  filename: string;
  characters: Character[];
  edges: [number, number][];
  chains: number[][];
  dirty: boolean; // has unsaved changes

  // UI State
  selectedCharId: number | null;
  selectedEdge: [number, number] | null;
  canvasMode: CanvasMode;
  sourceCharId: number | null; // for add_edge mode
  lastToast: string; // transient feedback message

  // Actions — data
  setProject: (projectId: string, filename: string) => void;
  loadAnnotations: (chars: Character[], edges: [number, number][], chains: number[][]) => void;
  updateCharacter: (id: number, updates: Partial<Character>) => void;
  addCharacter: (bbox: [number, number, number, number]) => void;
  deleteCharacter: (id: number) => void;
  addEdge: (source: number, target: number) => boolean;
  removeEdge: (source: number, target: number) => void;
  setEdges: (edges: [number, number][]) => void;
  setChains: (chains: number[][]) => void;
  markClean: () => void;

  // Actions — UI
  setCanvasMode: (mode: CanvasMode) => void;
  selectChar: (id: number | null) => void;
  selectEdge: (edge: [number, number] | null) => void;
  setSourceChar: (id: number | null) => void;
  clearSelection: () => void;
  setToast: (msg: string) => void;
}

export const useAnnotationStore = create<AnnotationState>((set) => ({
  projectId: '',
  filename: '',
  characters: [],
  edges: [],
  chains: [],
  dirty: false,

  selectedCharId: null,
  selectedEdge: null,
  canvasMode: 'select',
  sourceCharId: null,
  lastToast: '',

  setProject: (projectId, filename) =>
    set({ projectId, filename, characters: [], edges: [], chains: [], dirty: false, clearSelection: undefined }),

  loadAnnotations: (chars, edges, chains) =>
    set({ characters: chars, edges, chains, dirty: false, selectedCharId: null, selectedEdge: null }),

  updateCharacter: (id, updates) =>
    set((state) => ({
      characters: state.characters.map((c) => (c.id === id ? { ...c, ...updates } : c)),
      dirty: true,
      selectedCharId: id,
    })),

  addEdge: (source, target) => {
    let ok = false;
    set((state) => {
      const result = checkAddEdge(state.edges, source, target);
      if (!result.ok) {
        return { lastToast: result.toast };
      }
      ok = true;
      return {
        edges: result.newEdges,
        dirty: true,
        sourceCharId: null,
        lastToast: '',
      };
    });
    return ok;
  },

  addCharacter: (bbox: [number, number, number, number]) =>
    set((state) => {
      const maxId = state.characters.reduce((m, c) => Math.max(m, c.id), -1);
      const newChar: Character = {
        id: maxId + 1,
        bbox,
        category: '',
        confidence: 0,
        chain_id: 0,
        order_in_chain: 0,
        is_head: false,
      };
      return {
        characters: [...state.characters, newChar],
        dirty: true,
        selectedCharId: newChar.id,
        lastToast: `已添加节点 #${newChar.id}`,
      };
    }),

  deleteCharacter: (id) =>
    set((state) => ({
      characters: state.characters.filter((c) => c.id !== id),
      edges: state.edges.filter(([u, v]) => u !== id && v !== id),
      chains: state.chains.map((chain) => chain.filter((idx) => idx !== id)).filter((chain) => chain.length > 0),
      dirty: true,
      selectedCharId: null,
      selectedEdge: null,
      lastToast: `已删除节点 #${id}`,
    })),

  removeEdge: (source, target) =>
    set((state) => ({
      edges: state.edges.filter(([u, v]) => !(u === source && v === target)),
      dirty: true,
      selectedEdge: null,
    })),

  setEdges: (edges) => set({ edges, dirty: true }),
  setChains: (chains) => set({ chains, dirty: true }),
  markClean: () => set({ dirty: false }),

  setCanvasMode: (mode) => set({ canvasMode: mode, sourceCharId: null }),
  selectChar: (id) => set({ selectedCharId: id, selectedEdge: null }),
  selectEdge: (edge) => set({ selectedEdge: edge, selectedCharId: null }),
  setSourceChar: (id) => set({ sourceCharId: id }),
  clearSelection: () => set({ selectedCharId: null, selectedEdge: null, sourceCharId: null }),
  setToast: (msg) => set({ lastToast: msg }),
}));
