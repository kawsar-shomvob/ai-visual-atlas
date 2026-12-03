# AI Visual Atlas

An index of 16 websites that explain AI and machine learning visually, broken down lesson by lesson, plus original interactive labs that re-create the core ideas in the browser.

- **Library**: every lesson, video, tool and article from the 16 sources, with topic, format and level filters. Saved and done marks stay in your browser.
- **Topics**: one page for each of the 10 topics. A topic page lists its lessons by source, and links the labs and paths that cover it. Each source has an "Open original" link.
- **Paths**: ordered routes through the library and the labs.
- **Labs**: ten pieces of original code, not copies of the sources.

| Lab | What it does | Real data? |
|---|---|---|
| Tokenizer | The four real GPT encodings, plus a from-scratch BPE trainer | Real encodings (`gpt-tokenizer`) |
| Neural network playground | Trains a small MLP on 2D datasets | Generated, seeded |
| Backprop by hand | Reverse-mode autodiff on a graph you can edit | None needed |
| Attention, step by step | Scaled dot-product attention by hand, and real GPT-2 heads | GPT-2 small (script in `scripts/`) |
| Next-token sampling | Temperature, top-k, top-p, min-p on real logits | GPT-2 small (script in `scripts/`) |
| Mixture-of-experts router | Top-k routing, capacity, load-balancing loss | Illustrative, labelled |
| Model viewer | Architecture, parameters and KV cache from any Hugging Face `config.json` | Live from Hugging Face |
| Embedding projector | PCA and t-SNE on Iris, digits and 549 real word vectors | Real (scikit-learn, model2vec) |
| Probability lab | Law of large numbers, CLT, Bayes, least squares, Markov chains | Simulated, seeded |
| Feature lookup | Sparse-autoencoder features from the Neuronpedia API | Live from Neuronpedia |

Every library entry links to the original. The site copies no text, images, videos or code from the sources.

**Live site:** https://kawsar-shomvob.github.io/ai-visual-atlas/ (GitHub Pages, rebuilt on every push to `main`)

## Stack

Astro 5 (static output), TypeScript, vanilla DOM, self-hosted fonts. No UI framework, no analytics, no runtime server.

## Commands

| Command | What it does |
|---|---|
| `npm run dev` | Dev server on port 4321 |
| `npm run build` | Static build into `dist/` |
| `npm run check` | Type check (`astro check`) |
| `npm test` | Unit tests (Vitest): lab logic and catalog integrity |
| `npm run links` | Request every outgoing URL and write `docs/link-report.json` |
| `npm run check:base` | After a build with `BASE_PATH` set: fail if any link ignores the base path |

## Layout

```
src/data/            sources, resources, topics, paths, labs (the catalog), and the data of each topic page
src/pages/           routes: home, library, topics/[slug], sources/[slug], paths/[slug], labs/*, about
src/labs/<slug>/     lab logic (pure, tested) and DOM code
src/components/      ResourceRow, SourcesTable, TokenPlate, header and footer
src/styles/          design tokens and shared component classes
docs/LAB_CONTRACT.md rules for adding a lab
scripts/             link checker and data scripts for labs
```

## Add or change a resource

Edit the files in `src/data/resources/`. The build fails on a duplicate ID, an unknown source, a bad URL or an empty summary. Write summaries in your own words. Run `npm run links` after a change.

## Add a topic

Add the ID to `TopicId` in `src/data/types.ts`, then add its label and blurb to `topics` in `src/data/topics.ts`. The ID is the URL (`/topics/<id>/`), so use lower-case words joined by hyphens. Tag at least one resource with it. The topic page, the topics list, the home page and the search index pick it up with no other change. The tests fail if a topic has no resource.

## Add a lab

Follow `docs/LAB_CONTRACT.md`. Register the lab in `src/data/labs.ts` and add its page under `src/pages/labs/`.

## Deploy

The site is static, and `dist/` is the whole output. It runs from the root of a domain or from a sub-path. Set `BASE_PATH` to pick the sub-path, and every link follows it through `src/lib/url.ts`.

**GitHub Pages (current).** `.github/workflows/pages.yml` runs the tests, the type check and the build, checks the base path, and deploys. It runs on every push to `main`. On the GitHub Free plan, Pages needs a public repo. One-time setup: Settings, Pages, Source: GitHub Actions. The workflow reads the base path (`/ai-visual-atlas`) from the repo settings.

**Vercel (optional).** Vercel detects Astro and serves `dist/` from the root. Headers and caching are in `vercel.json`.

```
npm i -g vercel
vercel login
vercel --prod
```

**Preview a Pages build locally.**

```
BASE_PATH=/ai-visual-atlas npm run build
BASE_PATH=/ai-visual-atlas npm run check:base
npm run preview
```
