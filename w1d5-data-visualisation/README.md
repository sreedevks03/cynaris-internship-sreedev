# W1D5 – Data Visualisation

## Overview
This project demonstrates data visualization using Matplotlib and Seaborn on the Iris dataset.

## Project Structure

```text
w1d5-data-visualisation/
├── outputs/
│   ├── histograms.png
│   ├── boxplots.png
│   ├── scatter_plot.png
│   └── correlation_heatmap.png
├── visualization.py
├── visualization_report.md
├── README.md
└── requirements.txt
```

## Requirements
- NumPy
- Pandas
- Matplotlib
- Seaborn
- Scikit-learn

## Run the Project

Activate the virtual environment from the main repository:

```powershell
..\..\venv\Scripts\Activate.ps1
```

Install dependencies:

```powershell
python -m pip install -r requirements.txt
```

Run:

```powershell
python visualization.py
```

## Output
The script generates four visualization images inside the `outputs/` folder.

## Learning Outcomes
- Creating histograms and boxplots
- Understanding scatter plots
- Visualizing feature correlations
- Saving plots as image files