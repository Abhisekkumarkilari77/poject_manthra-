# Jupyter & Google Colab Notebooks

## Files
- `QACS_IDS_Colab_and_Jupyter.ipynb` — End-to-end runnable notebook for both **local Jupyter** and **Google Colab**.

## Running in Local Jupyter
1. From the repository root (`d:\final_year_sample`):
   ```bash
   jupyter lab
   # or: jupyter notebook
   ```
2. Open `notebooks/QACS_IDS_Colab_and_Jupyter.ipynb` and run the cells from top to bottom.
   - Cell 1 automatically detects the repository root and sets `cwd` and `sys.path`.

## Running in Google Colab
1. Upload this repository to Google Drive (or push to GitHub and `!git clone` it inside Colab).
2. Open `notebooks/QACS_IDS_Colab_and_Jupyter.ipynb` in Google Colab.
3. Run the setup cells:
   - Mounts Google Drive (if selected).
   - Installs Python dependencies from `requirements.txt` and `libarchive-tools` (`bsdtar`, required for streaming UNSW-NB15 ZIPs on Linux).
4. Run **Synthetic End-to-End Demo** (no external ZIPs needed) or **Real-Data Pipeline** (with `Data_sets/` placed in the repo or linked from Google Drive).
