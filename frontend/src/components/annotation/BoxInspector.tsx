import CategoryDropdown from './CategoryDropdown';
import type { Character } from '../../types/annotation';
import { getChainColor } from '../../utils/color';

interface Props {
  selectedCharId: number | null;
  characters: Character[];
  chains: number[][];
  edges: [number, number][];
  resolved: Record<string, string>;
  selectedEdge: [number, number] | null;
  onUpdateCharacter: (id: number, updates: Partial<Character>) => void;
  onRemoveEdge: (source: number, target: number) => void;
  onAddEdge: (source: number, target: number) => void;
  onSelectChar: (id: number | null) => void;
}

/** Check if a character is a chain head (no incoming edge). */
function computeIsHead(charId: number, edges: [number, number][]): boolean {
  return !edges.some(([, v]) => v === charId);
}

/** Convert a category string to display form. "□" for unresolved. */
function toDisplay(category: string, resolved: Record<string, string>): string {
  const key = category?.trim() || '';
  if (!key || key === '?') return '□';
  return resolved[key] || category;
}

/** Compute chains from edges on-the-fly (always in sync). */
function computeChains(characters: Character[], edges: [number, number][]): number[][] {
  const inDegree = new Map<number, number>();
  const next = new Map<number, number>();
  const allIds = new Set(characters.map((c) => c.id));

  for (const [u, v] of edges) {
    next.set(u, v);
    inDegree.set(v, (inDegree.get(v) || 0) + 1);
    inDegree.set(u, inDegree.get(u) || 0);
  }

  const visited = new Set<number>();
  const chains: number[][] = [];

  // Start from nodes with no incoming edges
  const roots = [...allIds].filter((id) => (inDegree.get(id) || 0) === 0);
  for (const root of roots) {
    const chain: number[] = [];
    let cur: number | undefined = root;
    while (cur !== undefined && !visited.has(cur)) {
      visited.add(cur);
      chain.push(cur);
      cur = next.get(cur);
    }
    if (chain.length > 0) chains.push(chain);
  }

  // Any remaining unvisited nodes become singleton chains
  for (const id of allIds) {
    if (!visited.has(id)) chains.push([id]);
  }

  return chains;
}

export default function BoxInspector({
  selectedCharId, characters, chains, edges, resolved,
  selectedEdge, onUpdateCharacter, onRemoveEdge, onSelectChar,
}: Props) {
  const char = selectedCharId !== null ? characters.find((c) => c.id === selectedCharId) : null;

  // Build chain color map (connected components)
  const chainColors = new Map<number, string>();
  const visited = new Set<number>();
  let ci = 0;
  for (const c of characters) {
    if (visited.has(c.id)) continue;
    const stack = [c.id];
    const comp: number[] = [];
    while (stack.length) {
      const n = stack.pop()!;
      if (visited.has(n)) continue;
      visited.add(n);
      comp.push(n);
      for (const [u, v] of edges) {
        if (u === n && !visited.has(v)) stack.push(v);
        if (v === n && !visited.has(u)) stack.push(u);
      }
    }
    for (const n of comp) chainColors.set(n, getChainColor(ci));
    ci++;
  }

  // Compute chains from edges in real-time (always in sync)
  const liveChains = computeChains(characters, edges);
  const chainMembers = liveChains.find((ch) => ch.includes(selectedCharId ?? -1)) || [];

  return (
    <div className="p-4">
      <h3 className="text-sm font-semibold text-gray-700 mb-3">Inspector</h3>

      {!char && !selectedEdge && (
        <p className="text-xs text-gray-400">
          Click a character box to inspect it, or click an arrow to manage edges.
        </p>
      )}

      {/* Selected Edge */}
      {selectedEdge && !char && (
        <div className="space-y-3">
          <p className="text-xs font-medium text-gray-600">
            Edge: {selectedEdge[0]} → {selectedEdge[1]}
          </p>
          <button
            onClick={() => onRemoveEdge(selectedEdge[0], selectedEdge[1])}
            className="w-full px-3 py-1.5 text-xs bg-red-100 text-red-700 rounded hover:bg-red-200"
          >
            🗑 Delete Edge
          </button>
          <p className="text-xs text-gray-400">Press Delete key to remove</p>
        </div>
      )}

      {/* Selected Character */}
      {char && (
        <div className="space-y-3">
          <div>
            <label className="text-xs text-gray-500">Character #{char.id}</label>
            <div className="flex items-center gap-2 mt-1">
              <span className="text-2xl font-bold text-gray-900">
                {toDisplay(char.category, resolved)}
              </span>
              {char.confidence > 0 && (
                <span className="text-xs text-gray-400 bg-gray-100 px-1 rounded">
                  {Math.round(char.confidence * 100)}%
                </span>
              )}
            </div>
            {char.category && char.category !== '?' && (
              <p className="text-xs text-gray-400 mt-0.5 font-mono">{char.category}</p>
            )}
          </div>

          <div>
            <label className="text-xs text-gray-500">Category</label>
            <CategoryDropdown
              value={char.category}
              onChange={(v) => onUpdateCharacter(char.id, { category: v })}
            />
          </div>

          {/* Chain members as clickable badges */}
          <div>
            <label className="text-xs text-gray-500">
              Chain {char.chain_id} · Position {char.order_in_chain}
              {char.is_head ? ' (HEAD)' : ''}
            </label>
            {chainMembers.length > 0 && (
              <div className="mt-1 flex flex-wrap gap-1">
                {chainMembers.map((cid) => {
                  const m = characters.find((c) => c.id === cid);
                  const isCur = cid === char.id;
                  const display = toDisplay(m?.category || '', resolved);
                  return (
                    <button
                      key={cid}
                      onClick={() => onSelectChar(cid)}
                      className={`px-1.5 py-0.5 text-sm rounded border ${
                        isCur
                          ? 'bg-blue-100 border-blue-300 font-bold'
                          : 'bg-gray-50 border-gray-200 hover:bg-gray-100'
                      }`}
                      style={{ borderLeftColor: chainColors.get(cid) || undefined, borderLeftWidth: 3 }}
                    >
                      {display}
                    </button>
                  );
                })}
              </div>
            )}
          </div>

          <div>
            <label className="text-xs text-gray-500">Bounding Box</label>
            <div className="text-xs text-gray-600 grid grid-cols-2 gap-1 mt-1">
              <span>x: {Math.round(char.bbox[0])}</span>
              <span>y: {Math.round(char.bbox[1])}</span>
              <span>w: {Math.round(char.bbox[2])}</span>
              <span>h: {Math.round(char.bbox[3])}</span>
            </div>
          </div>

          {/* is_head computed from edges */}
          <div className="text-xs text-gray-500">
            {computeIsHead(char.id, edges) ?
              <span className="text-green-600 font-medium">📌 Chain Head (no incoming edge)</span> :
              <span className="text-gray-400">Not a head (has incoming edge)</span>}
          </div>
        </div>
      )}

      {/* Chains list — computed live from edges */}
      {liveChains.length > 0 && (
        <div className="mt-6 border-t pt-4">
          <h4 className="text-xs font-semibold text-gray-500 mb-2">
            Chains ({liveChains.length})
          </h4>
          <div className="space-y-3">
            {liveChains.map((chain, idx) => {
              const chainText = chain
                .map((cid) => {
                  const cat = characters.find((c) => c.id === cid)?.category || '?';
                  return toDisplay(cat, resolved);
                })
                .join('');
              // Individual characters for the grid
              const chars = chain.map((cid) => {
                const cat = characters.find((c) => c.id === cid)?.category || '?';
                return { id: cid, display: toDisplay(cat, resolved) };
              });
              return (
                <div key={idx} className="bg-gray-50 rounded p-2">
                  <div className="flex items-center gap-1 mb-1">
                    <span className="inline-block w-2.5 h-2.5 rounded-full shrink-0" style={{ backgroundColor: getChainColor(idx) }} />
                    <span className="text-xs text-gray-500">Chain {idx}</span>
                    <span className="text-xs text-gray-300">· {chain.length} chars</span>
                  </div>
                  {/* Character grid */}
                  <div className="flex flex-wrap gap-0.5">
                    {chars.map((ch) => (
                      <button
                        key={ch.id}
                        onClick={() => onSelectChar(ch.id)}
                        className="w-7 h-7 flex items-center justify-center text-sm border border-gray-300 bg-white rounded hover:bg-blue-50 hover:border-blue-300 transition-colors"
                        title={`#${ch.id}: ${ch.display}`}
                      >
                        {ch.display}
                      </button>
                    ))}
                  </div>
                  {/* Full text */}
                  <p className="text-xs text-gray-700 mt-1 font-serif truncate" title={chainText}>
                    {chainText}
                  </p>
                </div>
              );
            })}
          </div>
        </div>
      )}
    </div>
  );
}
