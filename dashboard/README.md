# Dashboard

The interactive Quarto dashboard for this project lives here and is deployed to
GitHub Pages at:

**https://USERNAME.github.io/egg-milk-shock-persistence/**

## Contents

| File | What it is |
|---|---|
| `index.qmd` | The dashboard source |
| `_quarto.yml` | Quarto project configuration |

## What it shows

- The raw and transformed series (price levels and monthly log changes)
- The main estimation results: preferred models, coefficients, ψ(1) with its
  bootstrap interval, and residual diagnostics
- The impulse responses and the out of sample forecast comparison

## Rendering it locally

Quarto 1.5 or later is required (<https://quarto.org/docs/download/>). The
dashboard reads the files in `../data/clean/` and `../output/tables/`, so run
the analysis pipeline first:

```bash
python code/run_all.py        # from the repository root
quarto render dashboard       # writes the site to dashboard/_site/
quarto preview dashboard      # opens it in a browser with live reload
```

## Deployment

The site is published to GitHub Pages from the `gh-pages` branch by the
workflow in `.github/workflows/publish.yml`, which re-renders the dashboard on
every push to `main`.
