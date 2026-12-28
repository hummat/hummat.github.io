# Tooling

## Versions

- Ruby: `.ruby-version` (read by Netlify and CI)
- Node.js: `.nvmrc` (read by Netlify and CI)

On Arch, `sudo pacman -S --needed ruby ruby-bundler ruby-erb base-devel` covers Ruby (Arch packages `erb`
separately and Jekyll fails to load without it). Keep gems out of the system directories with
`bundle config set --global path ~/.local/share/bundle`.

## Build & Serve

```bash
# Install dependencies
bundle install

# Serve locally (with live reload)
bundle exec jekyll serve

# Serve with drafts visible
bundle exec jekyll serve --drafts

# Build for production
bundle exec jekyll build
```

The site is served at `http://localhost:4000`. Output goes to `_site/` (do not edit directly).

## Linting & Formatting

```bash
# Markdown
npm run lint:md

# SCSS
npm run lint:scss

# JavaScript
npm run lint:js

# JavaScript unit tests
npm run test:js

# Format all (writes changes)
npm run format

# Check formatting (read-only, used in CI)
npm run format:check

# Build site
npm run test:site

# HTMLProofer (internal links only; requires build first)
npm run test:html
```

Linting scope notes:

- Markdown docs lint uses strict rules and excludes `_site/`, `node_modules/`, `_posts/`, `_drafts/`.
- Post and draft markdown is linted separately with a relaxed legacy profile to catch actionable issues (e.g. broken/empty links) without forcing large historical rewrites.
- SCSS/JS linters still exclude generated/asset-heavy paths such as `_site/`, `figures/`, `images/`, `data/`.

## Pre-commit Hooks

The hook lives in `.githooks/pre-commit`. On every commit:

1. **lint-staged** runs linters on staged files only (fast feedback)
2. **R2 upload** pushes staged files in `_assets/` to Cloudflare R2 (`R2_UPLOAD_ALL=1` opt-in uploads all)

No per-repo setup is needed: the global `core.hooksPath` from the dotfiles repo chains to `.githooks/`. Do **not** run `git config core.hooksPath .githooks` (see `ASSETS.md` for why).

lint-staged config lives in `package.json` under the `"lint-staged"` key. It runs markdownlint, stylelint, eslint, and prettier on the relevant staged file types.

Prettier is pinned to `~3.8`: 3.9 and later want to reformat existing posts.

## CI Workflow

`.github/workflows/lint.yml` runs on PRs to `netlify`:

| Job     | What it does                                                                    |
| ------- | ------------------------------------------------------------------------------- |
| `lint`  | workflow script tests, JS unit tests, markdownlint, stylelint, eslint, prettier |
| `build` | Jekyll build + HTMLProofer (needs lint to pass first)                           |

Stale runs are auto-cancelled when a new push arrives (`cancel-in-progress`).

## Assets (Cloudflare R2)

Assets are stored in Cloudflare R2, not in the repo. The pre-commit hook handles uploads automatically.

```bash
# Upload assets with an otherwise empty commit
R2_UPLOAD_ALL=1 git commit --allow-empty -m "Upload new assets"
```

See `ASSETS.md` for full details on asset management.

## Notebooks

```bash
# Activate environment
conda activate blog  # from environment.yml

# Run Jupyter
jupyter notebook

# Or JupyterLab
jupyter lab
```

Notebooks in `notebooks/` generate HTML figures to `figures/`.

## GitHub Labels

```bash
# Sync labels from labels.yml to GitHub
.github/scripts/sync-labels.sh
```

## Validation Checklist

Before committing:

1. `bundle exec jekyll build` — no errors
2. `bundle exec jekyll serve` — visual check
3. For notebook posts: re-run notebook, regenerate figures
4. For style changes: check responsive behavior

## Common Issues

| Issue                               | Solution                                                                                                   |
| ----------------------------------- | ---------------------------------------------------------------------------------------------------------- |
| Build fails with Liquid error       | Check template syntax in `_includes/` or post                                                              |
| Missing image                       | Verify R2 upload; check URL path                                                                           |
| MathJax not rendering               | Add `mathjax: true` to front matter                                                                        |
| Plotly chart not loading            | Add `jquery: true` and verify `data-include` URL                                                           |
| Draft link 404s after editing draft | Draft dates come from file mtime, so `touch`/re-save changes the draft URL. Verify the link after editing. |
| Formulas in a post stay raw         | See the MathJax note in `content.md`                                                                       |
