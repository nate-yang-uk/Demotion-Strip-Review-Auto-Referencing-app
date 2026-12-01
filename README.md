# AOSLO Strip Review

**Auto Quality for clusters** automatically runs the full registration and averaging pipeline for each approved cluster. It estimates motion from the confocal channel, applies the same correction to fluorescence, and selects a registration result for each pair of averages.

**Auto Quality for clusters** → review the generated cluster averages (optional) → **Build montage…** → **Save montage…**

To start a new recording, first click **Find reference candidates** and **Approve all remaining**. You can approve the candidates as a batch or reject individual references first.

## Quick start on Windows

1. Open PowerShell in the folder containing `strip_review_app.py`. Python 3.14 was used to test this app.
2. Install the dependencies and launch the app.

   ```powershell
   python -m venv .venv
   .\.venv\Scripts\python.exe -m pip install -r requirements.txt
   .\.venv\Scripts\python.exe strip_review_app.py
   ```

3. Click **Open recording folder** and choose the folder containing the two synchronized AVI files. The app pairs matching `SLO0` (confocal) and `SLO1` (fluorescence) filenames. You can also drop the files on the **Confocal** and **Fluorescence** rows or use **Browse**. Paired TIFF stacks work too.
4. Set **First frame** and **Frames** to choose the frame range.

## Build and export a montage

1. Click **Find reference candidates**, then **Approve all remaining** in **Clusters**. Set **Max. clusters** before approving if you want to cap the number of references. A value of `0` keeps all candidates available.
2. Click **Auto Quality for clusters**. The app compares full-frame translation, single-reference strips, and strips with local 2D patches for each cluster and builds its paired averages.
3. Optionally, click a cluster thumbnail to inspect its confocal and fluorescence averages and per-pixel coverage in **Quality**. Use **Export cluster averages** if you want to save the individual results.
4. Click **Build montage…**. If the editor asks you to review suggested joins, approve the confocal pairs that align. Use matching landmarks for joins that need a manual correction. Check both channels in **Final montage…**, then click **Save montage…** in the montage editor.

For a single average or a quick check on a short frame range, use **Auto Quality** in the main registration panel. In **Quality**, inspect the recommended result and click **Export averages + AVIs** to save it beside the input recording. The export folder opens when saving finishes.

## Review or correct frames

- To choose the reference yourself, scroll over **Reference** to preview frames. Select **Strip registration** or **Full-frame translation** under **Mode**, then click **Analyse**.
- From **Quality**, click **Review registered frames** to inspect the alignment from Auto Quality. Click the image to select the strip at that location. Use the arrow keys to move it by 1 pixel or **Shift + arrow** for ¼ pixel.
- Press **Q** or **E** to move to the previous or next frame. Press **A** to accept the selected strip or **D** to exclude it. Use **O** for the confocal overlay and **S** for the strip overlay.
- Use **Edit frame landmarks…** when several features in a frame need realignment. Press **Space** to enter landmark mode and mark corresponding features in the reference and moving images. **F** toggles the fused view. Click **Apply to frame** to apply the correction.
- Open **Show final averages** to watch the preview update as you edit. In **Quality**, use **Refresh after edits** to rebuild the selected average before exporting.

## Optional tools

- **Interleave Correction** aligns alternating scanlines when the correction is supported by the confocal data. Use it before registration if you see alternating-line misalignment.
- **Display detail** previews background removal. **Spectrum** lets you inspect the spatial frequency profile and preview filtering of selected bands. Spectral preview filtering is separate from the exported average.
- **Test RPE patch** compares all usable frames with a subset ranked by confocal detail in a region you select. If the subset gives a better result, use **Average selected frames** to rebuild the paired averages.
- **Compute → Auto** uses an NVIDIA GPU when CUDA is available and falls back to CPU. For optional NVIDIA GPU support, run the following from the same folder with a CUDA 13 compatible driver.

  ```powershell
  .\.venv\Scripts\python.exe -m pip install -r requirements-gpu.txt
  ```

## What the paired export contains

- Confocal and fluorescence averages as float TIFFs and PNG previews.
- Coverage maps and a separate background-removed fluorescence image.
- Synchronized corrected AVIs in uncompressed 8-bit grayscale (`Y800`), readable with Fiji's built-in AVI reader.
- `registration.json` with the settings, source frame numbers, and corrected AVI intensity limits.
