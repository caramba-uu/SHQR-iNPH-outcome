<h1 align="center">
SHQR iNPH outcome
</h1>
<h2 align="center">(Predicting improvement after shunt surgery in idiopathic normal pressure hydrocephalus)</h2>

---
### Setting up the environment
To create the environment. <br>
```bash
pixi install
```
To export the pixi environment to Jupyter Notebook. <br>
```bash
pixi run python -m ipykernel install --user --name=project_inph
```
To start Jupyter. <br>
```bash
pixi run jupyter lab
```
<br>

---


### Data
The data can be collected from the Swedish Hydrocephalus Quality Registry (SHQR). The export shall be kept in the folder [data](data) as `raw_SHQR_export.xlsx`. To try the code without the real data, a fake export with the same structure can be created with

```bash
python scripts/make_dummy_data.py
```

### Running the analysis
The notebooks are run in the order below. <br>
1. [Data cleaning](1_data_cleaning.ipynb) <br>
2. [Modelling and algorithm comparison, including stacking](2_modelling.ipynb) <br>
3. [Random forest results, subgroups, conformal prediction and decision curve analysis](3_random_forest_results.ipynb) <br>
4. [Sensitivity analyses](4_sensitivity_analyses.ipynb) <br>
5. [Baseline characteristics, tables (Excel) and figures (png)](5_tables_and_figures.ipynb) <br>

The settings (seed, data split, hyperparameter grids, number of parallel jobs) are given in [settings.json](settings.json). The conformal prediction figures in notebook 5 use [conformal-eval](https://github.com/pharmbio/conformal-eval), which is downloaded to `scripts/plot_utils` by the notebook.

### Using the trained models
The trained logistic regression and random forest (with its conformal predictor) are in the folder [models](models). The input is a csv file with one row per patient and the columns of [dummy_model_input.csv](models/dummy_model_input.csv). <br>
```bash
pixi run python models/predict.py --input models/dummy_model_input.csv --confidence 0.95 --output models/predictions.csv
```
The output gives the probability of improvement and the predicted label of both models, and the conformal p-values and prediction set of the random forest at the chosen confidence. <br>

## Citation
Manuscript submitted; citation will be added after publication.
