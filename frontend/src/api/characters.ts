import client from './client';
import type { CharacterResult } from '../types/annotation';

export async function searchCharacters(query: string): Promise<CharacterResult[]> {
  const res = await client.get('/characters/search', { params: { q: query } });
  return res.data.results;
}

/** Batch resolve category strings to display characters. Returns a mapping. */
export async function resolveCategories(categories: string[]): Promise<Record<string, string>> {
  // Deduplicate and filter empty
  const unique = [...new Set(categories.filter((c) => c && c !== '?'))];
  if (unique.length === 0) return {};
  const res = await client.post('/characters/resolve', { categories: unique });
  return res.data.mapping;
}
