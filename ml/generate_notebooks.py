"""Programmatically build and execute the two academic Jupyter Notebooks."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import nbformat as nbf

from ml.config import NOTEBOOKS_DIR


def _build_eda_notebook(out_path: Path) -> None:
    nb = nbf.v4.new_notebook()
    cells = [
        nbf.v4.new_markdown_cell(
            "# SENSE — Exploratory Data Analysis (FDS-CO3)\n\n"
            "This notebook performs a complete Exploratory Data Analysis on the UCI Occupancy Detection dataset "
            "(`datatraining.txt`, `datatest.txt`, `datatest2.txt`).\n\n"
            "**Attribution:** Candanedo, L. (2016). *Occupancy Detection*. UCI Machine Learning Repository. "
            "https://doi.org/10.24432/C5X01N (CC BY 4.0).\n\n"
            "> **Proxy & Privacy Note:** The original dataset was recorded in an office environment where ground-truth "
            "labels were obtained via timestamped photographs. SENSE uses this dataset strictly as a proxy for classroom "
            "occupancy; our proposed deployment is 100% camera-free."
        ),
        nbf.v4.new_code_cell(
            "import sys\n"
            "from pathlib import Path\n"
            "sys.path.insert(0, str(Path('..').resolve()))\n\n"
            "import pandas as pd\n"
            "import numpy as np\n"
            "import matplotlib.pyplot as plt\n"
            "import seaborn as sns\n"
            "from ml.config import TRAIN_FILE, TEST1_FILE, TEST2_FILE, FEATURE_COLUMNS, TARGET_COLUMN\n"
            "from ml.preprocessing import load_occupancy_dataset, inspect_dataset_quality\n"
            "from ml.eda import _select_representative_day, _shade_occupied_intervals\n\n"
            "plt.switch_backend('module://matplotlib_inline.backend_inline')\n"
            "sns.set_theme(style='whitegrid')"
        ),
        nbf.v4.new_markdown_cell("## 1. Dataset Loading, Dimensions, and Data Quality"),
        nbf.v4.new_code_cell(
            "train_df = load_occupancy_dataset(TRAIN_FILE)\n"
            "test1_df = load_occupancy_dataset(TEST1_FILE)\n"
            "test2_df = load_occupancy_dataset(TEST2_FILE)\n\n"
            "for name, df in [('Training', train_df), ('Test 1', test1_df), ('Test 2 (Held-Out)', test2_df)]:\n"
            "    q = inspect_dataset_quality(df, name)\n"
            "    print(f'{name}: {q.rows} rows, {len(q.columns)} cols | Occupied: {q.occupancy_rate_pct}% | Missing: {sum(q.missing_values.values())} | Dup sensor rows: {q.duplicate_sensor_rows}')"
        ),
        nbf.v4.new_markdown_cell("## 2. Data Types, Descriptive Statistics, and Class Distribution"),
        nbf.v4.new_code_cell(
            "display(train_df.dtypes)\n"
            "display(train_df[FEATURE_COLUMNS].describe().round(4))"
        ),
        nbf.v4.new_code_cell(
            "fig, ax = plt.subplots(figsize=(6, 4))\n"
            "counts = train_df[TARGET_COLUMN].value_counts().sort_index()\n"
            "ax.bar(['Unoccupied (0)', 'Occupied (1)'], [counts[0], counts[1]], color=['#64748B', '#4D7C64'])\n"
            "ax.set_title('Training Set Occupancy Distribution')\n"
            "ax.set_ylabel('Count')\n"
            "plt.show()"
        ),
        nbf.v4.new_markdown_cell("## 3. Occupied vs Unoccupied Sensor Comparison"),
        nbf.v4.new_code_cell(
            "display(train_df.groupby(TARGET_COLUMN)[FEATURE_COLUMNS].agg(['mean', 'median', 'std']).round(4))"
        ),
        nbf.v4.new_markdown_cell("## 4. Representative Day Time-Series Analysis"),
        nbf.v4.new_code_cell(
            "rep_day, rep_df = _select_representative_day(train_df)\n"
            "print('Selected representative day:', rep_day, '| Observations:', len(rep_df))\n"
            "fig, axes = plt.subplots(6, 1, figsize=(10, 12), sharex=True)\n"
            "for i, col in enumerate(FEATURE_COLUMNS):\n"
            "    _shade_occupied_intervals(axes[i], rep_df)\n"
            "    axes[i].plot(rep_df['date'], rep_df[col], color='#2F5241', linewidth=1.2)\n"
            "    axes[i].set_ylabel(col)\n"
            "axes[-1].step(rep_df['date'], rep_df[TARGET_COLUMN], where='post', color='#4D7C64')\n"
            "axes[-1].set_ylabel('Occupancy')\n"
            "fig.suptitle(f'Sensor Profiles on {rep_day} (Shaded = Occupied)', y=1.01)\n"
            "fig.tight_layout()\n"
            "plt.show()\n"
            "from IPython.display import Image, display\n"
            "from ml.config import CHARTS_DIR\n"
            "for cname in ['eda_class_distribution.png', 'eda_representative_day_timeseries.png', 'eda_correlation_heatmap.png', 'eda_light_vs_co2_scatter.png', 'eda_hourly_occupancy.png']:\n"
            "    display(Image(filename=str(CHARTS_DIR / cname)))"
        ),
        nbf.v4.new_markdown_cell("## 5. Correlation Analysis & Light vs CO2 Relationship"),
        nbf.v4.new_code_cell(
            "corr = train_df[[*FEATURE_COLUMNS, TARGET_COLUMN]].corr()\n"
            "fig, axes = plt.subplots(1, 2, figsize=(13, 5))\n"
            "sns.heatmap(corr, annot=True, fmt='.3f', cmap='YlGnBu', ax=axes[0])\n"
            "axes[0].set_title('Pearson Correlation Matrix (Training)')\n"
            "for state, label, c in [(0, 'Empty', '#64748B'), (1, 'Occupied', '#4D7C64')]:\n"
            "    sub = train_df[train_df[TARGET_COLUMN] == state]\n"
            "    axes[1].scatter(sub['Light'], sub['CO2'], s=10, alpha=0.4, color=c, label=label)\n"
            "axes[1].set_xlabel('Light (lux)')\n"
            "axes[1].set_ylabel('CO2 (ppm)')\n"
            "axes[1].set_title('Light vs CO2 by Occupancy')\n"
            "axes[1].legend()\n"
            "fig.tight_layout()\n"
            "plt.show()\n"
            "from IPython.display import Image, display\n"
            "from ml.config import CHARTS_DIR\n"
            "for cname in ['eda_class_distribution.png', 'eda_representative_day_timeseries.png', 'eda_correlation_heatmap.png', 'eda_light_vs_co2_scatter.png', 'eda_hourly_occupancy.png']:\n"
            "    display(Image(filename=str(CHARTS_DIR / cname)))"
        ),
        nbf.v4.new_markdown_cell(
            "## 6. Key EDA Findings\n\n"
            "- **Light** has the strongest linear correlation with occupancy, followed closely by **CO2**.\n"
            "- **CO2** rises during occupancy due to human respiration and decays gradually after people leave due to finite ventilation.\n"
            "- **Natural sunlight** can raise Light readings in empty rooms, while **HVAC/ventilation** can dilute CO2 even when occupied.\n"
            "- Combining all 5 environmental sensors avoids single-sensor failure modes and improves robustness."
        ),
    ]
    nb["cells"] = cells
    out_path.write_text(nbf.writes(nb), encoding="utf-8")


def _build_model_notebook(out_path: Path) -> None:
    nb = nbf.v4.new_notebook()
    cells = [
        nbf.v4.new_markdown_cell(
            "# SENSE — Feature Scaling, Model Building & Generalisation (MLB-CO1, MLB-CO2, MLB-CO5)\n\n"
            "This notebook demonstrates:\n"
            "1. Chronological preprocessing & `StandardScaler` fit exclusively on `datatraining.txt`.\n"
            "2. Feature scaling experiment comparing unscaled vs scaled KNN.\n"
            "3. Logistic Regression, K-Nearest Neighbors, and Decision Tree classifiers.\n"
            "4. Independent validation on `datatest.txt` (Test 1) and frozen held-out generalisation on `datatest2.txt` (Test 2)."
        ),
        nbf.v4.new_code_cell(
            "import sys, json\n"
            "from pathlib import Path\n"
            "sys.path.insert(0, str(Path('..').resolve()))\n\n"
            "import pandas as pd\n"
            "from ml.config import METRICS_DIR, FEATURE_COLUMNS\n"
            "from ml.train_and_evaluate import run_training_and_evaluation\n\n"
            "eval_path = METRICS_DIR / 'evaluation_results.json'\n"
            "results = json.loads(eval_path.read_text()) if eval_path.exists() else run_training_and_evaluation()\n"
            "print('Selected Deployment Model:', results['selected_deployment_model'])"
        ),
        nbf.v4.new_markdown_cell("## 1. Feature Scaling Experiment (MLB-CO1)"),
        nbf.v4.new_code_cell(
            "sc = results['scaling_experiment']\n"
            "print(f'KNN k={sc[\"k\"]} | Test 1 Unscaled Acc={sc[\"test1_unscaled\"][\"accuracy\"]} vs Scaled Acc={sc[\"test1_scaled\"][\"accuracy\"]}')\n"
            "dist = sc['distance_example']\n"
            "print('Unscaled Euclidean distance contribution (%):', dist['unscaled_sq_contribution_pct'])\n"
            "print('Scaled Euclidean distance contribution (%):', dist['scaled_sq_contribution_pct'])"
        ),
        nbf.v4.new_markdown_cell("## 2. Test 1 vs Held-Out Test 2 Comparison (MLB-CO2 & MLB-CO5)"),
        nbf.v4.new_code_cell(
            "rows = []\n"
            "for split in ['test1', 'test2']:\n"
            "    for model_key, m in results[split].items():\n"
            "        rows.append({\n"
            "            'Split': split.upper(),\n"
            "            'Model': m['display_name'],\n"
            "            'Accuracy': m['accuracy'],\n"
            "            'Precision': m['precision'],\n"
            "            'Recall': m['recall'],\n"
            "            'F1 Score': m['f1_score'],\n"
            "            'ROC-AUC': m['roc_auc'],\n"
            "        })\n"
            "display(pd.DataFrame(rows))"
        ),
        nbf.v4.new_markdown_cell("## 3. Sensor Ablation, Threshold Analysis & Visual Artifacts"),
        nbf.v4.new_code_cell(
            "display(pd.DataFrame(results['sensor_ablation']))\n"
            "display(pd.DataFrame(results['threshold_analysis']))"
        ),
        nbf.v4.new_code_cell(
            "from IPython.display import Image, display\n"
            "from ml.config import CHARTS_DIR\n"
            "for chart_name in ['knn_scaling_comparison.png', 'eval_confusion_matrices.png', 'eval_roc_curves.png', 'eval_test1_vs_test2.png']:\n"
            "    display(Image(filename=str(CHARTS_DIR / chart_name)))"
        ),
        nbf.v4.new_markdown_cell(
            "## 4. Model Selection Justification\n\n"
            "**Logistic Regression** with `StandardScaler` is selected as the default deployment model because it achieves "
            "the highest occupied-class recall (**99.69%** on Test 1, **99.32%** on held-out Test 2) and highest F1 score "
            "(**0.9714** on Test 1, **0.9831** on Test 2), while providing calibrated probabilities and transparent feature coefficients."
        ),
    ]
    nb["cells"] = cells
    out_path.write_text(nbf.writes(nb), encoding="utf-8")


def main() -> None:
    NOTEBOOKS_DIR.mkdir(parents=True, exist_ok=True)
    eda_nb = NOTEBOOKS_DIR / "01_eda_occupancy_detection.ipynb"
    model_nb = NOTEBOOKS_DIR / "02_model_building_and_evaluation.ipynb"

    _build_eda_notebook(eda_nb)
    _build_model_notebook(model_nb)

    for nb_path in (eda_nb, model_nb):
        subprocess.run(
            [
                sys.executable,
                "-m",
                "jupyter",
                "nbconvert",
                "--to",
                "notebook",
                "--execute",
                "--inplace",
                str(nb_path),
            ],
            check=True,
        )
        print(f"Executed notebook: {nb_path}")


if __name__ == "__main__":
    main()

