# Kaunas UAV localization workflows

The workflows cover synthetic data generation, embedding model training, and localization of DJI photographs. The main data flow is **3D renders → Pix2Pix masks → training and gallery embeddings → RGB query localization**. Use the similarity reports to inspect individual matches.

Run the Python commands from the repository root in the project's Python environment. Replace the example paths with your own directories and checkpoints. Append `--help` to an entry point to see its options. The DJI workflows use ExifTool and the segmentation assets specified in their configuration files.

| Workflow | Input | Output |
|---|---|---|
| [Image generation](#1-render-synthetic-views) | Grid manifests and 3D scene assets | Rendered semantic views organized by grid cell |
| [Pix2Pix](#2-translate-rendered-masks) | Rendered views and a Pix2Pix generator checkpoint | One TAR of translated PNG masks per cell |
| [Training](#3-train-and-compare-embedding-models) | Extracted training and validation cell folders | TileTransformer checkpoints and validation metrics |
| [RGB localization](#4-build-the-gallery-and-localize-dji-photographs) | DJI photographs, reference embeddings, and the embedding checkpoint | Ranked matches, maps, and top-10 reports |
| [Similarity reports](#5-inspect-individual-matches) | One DJI photograph and nearby cell TARs, or an existing example case | Cosine similarity, SSIM, and geographic comparisons |

## 1. Render synthetic views

The renderer uses the bundled Kaunas train and validation manifests by default. Scene assets default to the sibling `data-gen` project. Use `--assets-dir` to point to a different copy, and `--train-grid` and `--val-grid` to supply custom manifests.

```powershell
python workflows/image_generation/render_grid.py --output-root "./rendered/Kaunas-30"
```

To select another 124 training cells and 31 validation cells, pass the dataset root containing the existing `train` and `val` splits. This command writes manifests for disjoint cells. Add `--render` to render them in the same run.

```powershell
python workflows/image_generation/generate_extra_kaunas_cells.py --existing-root "./rendered/Kaunas-30" --output-root "./rendered/Kaunas-30-extra"
```

## 2. Translate rendered masks

Run this for each split or gallery you want to translate. Pass the **Pix2Pix generator checkpoint** here.

```powershell
python workflows/pix2pix/pix2pix_inference_generation.py --input "./rendered/Kaunas-30/train" --checkpoint "./checkpoints/best.pt" --output "./translated/train"
```

For training, extract each TAR into its own cell folder under the corresponding train or validation root. Preserve the `row_..._cell_...` folder names and the image filenames, which carry position and azimuth metadata. The TARs can also go directly into the gallery embedding generator.

## 3. Train and compare embedding models

Supply separate roots of extracted cell folders for training and validation. Keep the geographically held-out test region separate. Both sampling modes use three distinct cells per batch, so the batch size must be divisible by three. At batch size 240, each cell contributes 80 images.

```powershell
python workflows/training/mainv2.py --train-dir "./extracted/train" --val-dir "./extracted/validation" --batch-size 240 --sampling grid
python workflows/training/mainv2.py --train-dir "./extracted/train" --val-dir "./extracted/validation" --batch-size 240 --sampling grid-azimuth
```

- `grid` samples images at any azimuth.
- `grid-azimuth` uses one shared 30° window across the three cells. It spans three consecutive headings at 15° intervals and wraps at 360°.

The selected mode applies to both splits. Training batches change each epoch and validation batches stay fixed within a run. Checkpoints are written under `workflows/training/checkpoints/<sampling>/` as `epoch_XXXX.pt`, `best.pt`, and `final.pt`. The retrieval evaluator compares checkpoints using the same validation queries and gallery.

```powershell
python workflows/training/evaluate_retrieval.py --val-dir "./extracted/validation" --checkpoints "./workflows/training/checkpoints/grid/best.pt" "./workflows/training/checkpoints/grid-azimuth/best.pt" --output "./validation_retrieval.json"
```

On Slurm, submit from the training directory. The launcher reads the extracted splits from `$HOME/data/train` and `$HOME/data/validation`. Set `VENV_PATH` if your virtual environment is elsewhere and substitute your assigned GPU partition.

```bash
cd workflows/training
sbatch --partition=6530P train_grid.slurm grid 240
sbatch --partition=6530P train_grid.slurm grid-azimuth 240
```

## 4. Build the gallery and localize DJI photographs

Generate the gallery from extracted cell folders **or** translated cell TARs. Use a separate embedding directory for each checkpoint and gallery.

```powershell
python workflows/rgb_localization/generate_tile_embeddings_folders_parallel.py --input "./extracted/gallery" --checkpoint "./workflows/training/checkpoints/grid/best.pt" --output-dir "./embeddings_grid"
python workflows/rgb_localization/generate_tile_embeddings_tar_parallel.py --input "./translated/gallery" --checkpoint "./workflows/training/checkpoints/grid/best.pt" --output-dir "./embeddings_grid_tar"
```

Each cell produces a `.pt` shard containing `embeddings`, `filenames`, `relative_paths`, and `folder`. Use the **same embedding checkpoint** when encoding the queries. Put the RGB photographs directly in the case directory. For the PDF, provide the extracted gallery images corresponding to the embeddings.

```powershell
python workflows/rgb_localization/run_gallery_maps.py --case-dir "./queries" --embedding-dir "./embeddings_grid" --gallery-image-dir "./extracted/gallery" --checkpoint "./workflows/training/checkpoints/grid/best.pt" --output-dir "./localization_grid"
```

The runner reads DJI metadata, dewarps and crops each query to the configured vertical field of view, segments it, and searches the supplied embedding gallery by cosine similarity. It writes a `top100.csv` and a top-10 PDF per query. The PDFs include cosine similarity, SSIM, and geographic and azimuth differences. The query-centred maps show heading arrows and similarity colours. Maps extend to ±150 m or ±2,000 m on each axis and are saved in the top-level `150/` and `2000/` output folders.

The runner defaults to `test-pipeline/config.json`. Set `--legacy-dir` or `--config` to use a different installation. Use `--no-ortho` for offline maps or `--no-report` to skip the PDF when the gallery images are unavailable.

## 5. Inspect individual matches

The nearby TAR report uses the query's GPS position and the 15° heading bins bracketing its recorded azimuth. It selects nearby candidates from the cell TARs, computes their embeddings with the supplied checkpoint, and writes a CSV and PDFs ranked separately by cosine similarity and SSIM. It computes query and candidate embeddings at runtime.

```powershell
python workflows/similarity_reports/run_nearby_tar_report.py --image "./queries/DJI_example.JPG" --archive-dir "./translated/gallery" --radius 20 --checkpoint "./workflows/training/checkpoints/grid/best.pt" --output-dir "./nearby_grid"
```

For the example-case pipeline, use a folder containing a JPEG with the same basename as the folder. Set the asset and checkpoint paths in [similarity_reports/config.json](similarity_reports/config.json) or supply a configuration with `--config`.

```powershell
python workflows/similarity_reports/run_pipeline.py "./cases/DJI_example"
```

Use `--similarity-only` to reuse completed preprocessing, segmentation, and candidate preparation. Use `--reports-only` to rebuild PDFs from existing scores, or `--database-only` to search the configured gallery with an existing query embedding.

See [Project requirements](../PROJECT_REQUIREMENTS.md) for the geographic split, sampling rules, and report requirements.
