# Lab contract

How to add an interactive lab to AI Visual Atlas. Follow this exactly. Many labs are built in parallel, and the owner merges them by copying files.

## Stack

- Astro 5 (static output), TypeScript strict, vanilla DOM. No UI framework.
- Do not run `npm install`. Do not edit `package.json`. The only extra runtime dependency is `gpt-tokenizer` (tokenizer lab only). If you need another package, write the code yourself.
- Tests: Vitest. Files named `src/labs/<slug>/*.test.ts`. Run `npx vitest run src/labs/<slug>`.

## Files you own (and may create)

```
src/pages/labs/<slug>.astro      the page (uses layouts/Lab.astro)
src/labs/<slug>/logic.ts         pure logic, no DOM, no window
src/labs/<slug>/logic.test.ts    tests for the logic
src/labs/<slug>/main.ts          DOM code, exports init()
src/labs/<slug>/*.ts             any other modules
public/data/<slug>/*             static data files, if needed
scripts/<slug>-*.{py,mjs}        scripts that make the data files
```

Do not edit anything else (`src/styles/global.css`, `src/layouts/*`, `src/components/*`, `src/data/*`, `package.json`). Put lab-only CSS in a `<style>` block in your page file. Use `:global(...)` for elements that your TS creates.

## Page template

```astro
---
import Lab from '../../layouts/Lab.astro';
---
<Lab slug="tokenizer">
  <!-- intro paragraph, then the interactive area -->
  <div class="lab-grid"> ... </div>
  <Fragment slot="notes">
    <p>Short explanation of what the lab shows and how it works.</p>
  </Fragment>
</Lab>
<script>
  import { init } from '../../labs/tokenizer/main';
  init();
</script>
```

The slug must exist in `src/data/labs.ts`. The layout adds the title, the lede, "How it works" (your `notes` slot) and "Go deeper".

## Design rules

- Read `src/styles/global.css` first. Reuse its classes: `.panel`, `.panel-title`, `.plot`, `.controls`, `.field`, `.btn` (`.primary`, `.quiet`, `.sm`, `.icon`), `.seg`, `.chip`, `.tag`, `.callout`, `.table`, `.lab-grid`, `.fig`, `.mono`, `.num`, `.muted`, `.small`.
- Colours come from CSS variables only: `--paper --surface --sunken --ink --ink-2 --ink-3 --rule --accent --pos --neg --c1..--c6`. Never hard-code a hex colour in CSS. In canvas code, read the variables with `getComputedStyle(document.documentElement)` and redraw when `data-theme` changes (use a `MutationObserver` on `<html>`).
- Blue (`--pos`) means positive value or class A. Amber (`--neg`) means negative value or class B. Use `--accent` (vermilion) only for the one thing that matters on screen, such as the primary button or a selection.
- No gradients, no glows, no emoji, no icons that carry no meaning. Fonts are fixed: `--font-ui`, `--font-display` (headings only), `--font-mono` (numbers, token text, code). Use `.num` or `.mono` for numbers so digits align.
- Spacing is a 4px grid (`--s1` to `--s20`). Radius: `--r-control`, `--r-card`.
- Label figures like a notebook: `<p class="fig"><b>Fig. 1</b> Decision boundary</p>`.
- Copy: short plain sentences, sentence case, no exclamation marks, no hype words, no trailing period on short labels. Active voice. One term for one thing.

## Code rules

- Put all maths in `logic.ts`. It must run in Node without a browser. Test it.
- Use a seeded PRNG (for example mulberry32) so a lab gives the same result for the same seed. Show the seed or give a "Reset" button.
- Canvas: scale for `devicePixelRatio`, redraw on resize (`ResizeObserver`), and stop animation loops when the tab is hidden or the lab is off screen.
- Respect `prefers-reduced-motion`: no auto-playing animation when it is set. A manual "Step" or "Run" must still work.
- Every control is reachable by keyboard and has a text label. Key outputs sit in an `aria-live="polite"` region.
- The layout must work at 360px wide. Controls wrap. Canvases keep their aspect ratio.
- Do not block the main thread for more than 50ms in one task. Split long work across frames.
- No runtime network calls unless your brief says so. No analytics, no CDN scripts, no remote fonts or images.
- Never invent data. If a lab shows "real" data (for example a model output), a script in `scripts/` must produce it from a real run, and the notes must say how. If the data is hand-made, label it "illustrative" on screen.

## Done means

1. `npx vitest run src/labs/<slug>` passes.
2. `npx astro build` passes in your copy of the repo.
3. `npx astro check` reports 0 errors in your files.
4. You loaded the built page in a browser (if you have a browser tool) and checked: no console errors, controls work, both themes look right, 360px layout works. If you have no browser tool, say so.
5. Your final report lists: files created, what each control does, how you verified it, and known limits. Keep it short.
