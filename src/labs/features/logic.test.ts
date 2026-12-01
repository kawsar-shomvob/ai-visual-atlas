import { describe, expect, it } from 'vitest';
import { apiUrl, fmtPercent, intensity, pageUrl, parseFeature, validate, visible, window } from './logic';
import fixture from './fixtures/gpt2-small-6-res-jb-1234.json';

describe('parseFeature (real response, trimmed)', () => {
  const f = parseFeature({ ...fixture, layer: '6-res-jb' });
  it('reads descriptions and stats', () => {
    expect(f.layer).toBe(6);
    expect(f.index).toBe(1234);
    expect(f.descriptions[0]).toMatch(/electricity/i);
    expect(f.maxAct).toBeCloseTo(47.98, 1);
    expect(f.frac).toBeGreaterThan(0);
  });
  it('lists promoted tokens and sorts examples by strength', () => {
    expect(f.promotes.length).toBeGreaterThan(0);
    for (let i = 1; i < f.examples.length; i++) expect(f.examples[i - 1].max).toBeGreaterThanOrEqual(f.examples[i].max);
  });
  it('the strongest token of each example is the one named by maxIdx', () => {
    for (const ex of f.examples) expect(ex.tokens[ex.maxIdx]).toBe(' electricity');
  });
});

describe('helpers', () => {
  it('builds Neuronpedia URLs', () => {
    expect(apiUrl(6, 1234)).toBe('https://www.neuronpedia.org/api/feature/gpt2-small/6-res-jb/1234');
    expect(pageUrl(6, 1234)).toBe('https://www.neuronpedia.org/gpt2-small/6-res-jb/1234');
  });
  it('validates ranges', () => {
    expect(validate(0, 0)).toBeNull();
    expect(validate(11, 24575)).toBeNull();
    expect(validate(12, 0)).toMatch(/Layer/);
    expect(validate(0, 24576)).toMatch(/Feature/);
    expect(validate(1.5, 3)).toMatch(/Layer/);
  });
  it('windows tokens around the maximum', () => {
    const ex = { tokens: Array.from({ length: 40 }, (_, i) => `t${i}`), values: Array(40).fill(0), maxIdx: 20, max: 1 };
    const w = window(ex, 3, 2);
    expect(w.tokens).toEqual(['t17', 't18', 't19', 't20', 't21', 't22']);
    expect(w.tokens[w.maxIdx]).toBe('t20');
    expect(window({ ...ex, maxIdx: 0 }, 3, 2).maxIdx).toBe(0);
  });
  it('scales intensity into 0..1', () => {
    expect(intensity(5, 10)).toBe(0.5);
    expect(intensity(20, 10)).toBe(1);
    expect(intensity(-1, 10)).toBe(0);
    expect(intensity(1, 0)).toBe(0);
  });
  it('shows whitespace and formats percentages', () => {
    expect(visible('a\nb\tc')).toBe('a↵b→c');
    expect(fmtPercent(0.0002470016)).toBe('0.025%');
    expect(fmtPercent(0.5)).toBe('50.0%');
  });
});
