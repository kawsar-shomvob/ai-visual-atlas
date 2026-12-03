import type { FormatId, Resource } from '../data/types';
import { formats } from '../data/topics';

export const levelLabel = (l: Resource['level']) => (l === 1 ? 'Beginner' : l === 2 ? 'Intermediate' : 'Advanced');
export const formatLabel = (f: FormatId) => formats[f];

export function formatMinutes(min?: number): string {
  if (!min) return '';
  if (min < 60) return `${min} min`;
  const h = Math.floor(min / 60);
  const m = min % 60;
  return m ? `${h} h ${m} min` : `${h} h`;
}

/** "1 lab", "2 labs". Pass the plural form when adding an s is wrong. */
export const plural = (n: number, one: string, many = `${one}s`): string => `${n} ${n === 1 ? one : many}`;

/** Text used for client-side search: lowercase, one string per row. */
export const searchText = (r: Resource, sourceName: string) =>
  [r.title, r.summary, sourceName, r.group ?? '', ...(r.parts ?? []).map((p) => p.title)].join(' ').toLowerCase();
