import { useState, useEffect, useRef } from 'react';
import { searchCharacters } from '../../api/characters';
import type { CharacterResult } from '../../types/annotation';
import { DEBOUNCE_MS } from '../../utils/constants';

interface Props {
  value: string;
  onChange: (value: string) => void;
  placeholder?: string;
}

export default function CategoryDropdown({ value, onChange, placeholder = 'Search category...' }: Props) {
  const [query, setQuery] = useState(value || '');
  const [results, setResults] = useState<CharacterResult[]>([]);
  const [open, setOpen] = useState(false);
  const [selectedIdx, setSelectedIdx] = useState(-1);
  const timerRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const containerRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    setQuery(value || '');
  }, [value]);

  useEffect(() => {
    if (!query || query.length < 1) {
      setResults([]);
      return;
    }
    if (timerRef.current) clearTimeout(timerRef.current);
    timerRef.current = setTimeout(async () => {
      try {
        const r = await searchCharacters(query);
        setResults(r.slice(0, 20));
        setOpen(r.length > 0);
        setSelectedIdx(-1);
      } catch {
        setResults([]);
      }
    }, DEBOUNCE_MS);
    return () => {
      if (timerRef.current) clearTimeout(timerRef.current);
    };
  }, [query]);

  useEffect(() => {
    const handler = (e: MouseEvent) => {
      if (containerRef.current && !containerRef.current.contains(e.target as Node)) {
        setOpen(false);
      }
    };
    document.addEventListener('mousedown', handler);
    return () => document.removeEventListener('mousedown', handler);
  }, []);

  const handleSelect = (char: CharacterResult) => {
    onChange(char.codepoint);
    setQuery(char.codepoint);
    setOpen(false);
  };

  const handleKeyDown = (e: React.KeyboardEvent) => {
    if (!open) return;
    if (e.key === 'ArrowDown') {
      e.preventDefault();
      setSelectedIdx((i) => Math.min(i + 1, results.length - 1));
    } else if (e.key === 'ArrowUp') {
      e.preventDefault();
      setSelectedIdx((i) => Math.max(i - 1, 0));
    } else if (e.key === 'Enter' && selectedIdx >= 0) {
      e.preventDefault();
      handleSelect(results[selectedIdx]);
    } else if (e.key === 'Escape') {
      setOpen(false);
    }
  };

  return (
    <div ref={containerRef} className="relative">
      <input
        type="text"
        value={query}
        onChange={(e) => {
          setQuery(e.target.value);
          onChange(e.target.value);
        }}
        onFocus={() => results.length > 0 && setOpen(true)}
        onKeyDown={handleKeyDown}
        placeholder={placeholder}
        className="w-full border border-gray-300 rounded-md px-2.5 py-1.5 text-sm focus:outline-none focus:ring-2 focus:ring-blue-400"
      />
      {open && results.length > 0 && (
        <div className="absolute z-50 top-full mt-1 left-0 right-0 bg-white border border-gray-200 rounded-md shadow-lg max-h-48 overflow-y-auto">
          {results.map((r, idx) => (
            <button
              key={r.id}
              className={`w-full text-left px-3 py-1.5 text-sm hover:bg-blue-50 flex items-center gap-2 ${
                idx === selectedIdx ? 'bg-blue-100' : ''
              }`}
              onClick={() => handleSelect(r)}
            >
              <span className="text-lg font-semibold">{r.codepoint}</span>
              {r.lidings.length > 0 && (
                <span className="text-xs text-gray-400">{r.lidings.join(', ')}</span>
              )}
            </button>
          ))}
        </div>
      )}
    </div>
  );
}
