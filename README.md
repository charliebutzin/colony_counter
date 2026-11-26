# Colony Counter AI 🦠

A science fair project by Charlie Butzin: a web app that counts bacterial colonies
on agar plate images using [Cellpose](https://github.com/MouseLand/cellpose).

Upload one or more plate images, drag a box around the area to count, and click
**Analyze All Images**. The app outlines every colony it finds, shows the counts in
a table, and lets you download all results (images + CSV) as a ZIP file.

## Run it

```bash
conda activate cellpose          # or: pip install -r requirements.txt
streamlit run app/colony_counter.py
```

A GPU is used if available (`gpu=True`); otherwise Cellpose runs on the CPU (slower).

> **Model note:** the code asks for `cyto3`, but Cellpose 4.x only ships the
> Cellpose-SAM model (`cpsam`) and silently falls back to it. Results produced with
> Cellpose 4.0.8 therefore come from **Cellpose-SAM**.

## Folder layout

| Folder | What's in it |
|---|---|
| `app/` | The current app (`colony_counter.py`) |
| `archive/` | Earlier versions of the app, kept for the record |
| `data/` | Plate images and Cellpose outputs (**not in git**) |
| `results/` | Evaluation images (**not in git**) |
| `docs/` | Prototype sketches and screenshots (**not in git**) |
| `learning/` | Python practice exercises |

## Version history

The git history replays how the app evolved, from the first Streamlit prototype
(March 1, 2026) to the current version (March 30, 2026).
