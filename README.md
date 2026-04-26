# GBM-DAM-Analysis

Computational analysis pipeline for integrative transcriptomics and machine learning analysis of DAM-like macrophages in glioblastoma.

## Requirements

- Python 3.12+
- Key packages: `scanpy`, `pandas`, `numpy`, `scipy`, `scikit-survival`, `lifelines`, `matplotlib`, `seaborn`, `rdkit`, `meeko`, `vina`, `gseapy`
- See individual scripts for specific imports

## Scripts

| Script | Description |
|--------|-------------|
| `01_extract_and_organize.py` | Data extraction and directory organization |
| `02_scRNA_analysis.py` | Single-cell RNA-seq analysis (Scanpy): clustering, TAM identification, DAM scoring |
| `03_fig1e_enrichment.py` | GO Biological Process and KEGG pathway enrichment analysis |
| `04_step2_clinical_validation.py` | Kaplan-Meier survival and ROC analysis in TCGA-GBM |
| `05_step2_visualization_landscape.py` | Immune landscape heatmap and correlation visualization |
| `06_step3_lasso_model.py` | LASSO Cox regression for prognostic signature construction |
| `07_step4_external_validation.py` | External validation in CGGA cohort (KM, ROC, risk distribution) |
| `08_step4_univariate_forest.py` | Univariate Cox regression forest plot |
| `09_step5_prepare_TIDE_input.py` | Risk score calculation and group stratification for immune analysis |
| `10_step5_immune_analysis_local.py` | Immune signature scoring and checkpoint expression analysis |
| `11_step5_drug_targets.py` | Drug target expression comparison between risk groups |
| `12_supplementary_validation.py` | Bootstrap resampling, Y-randomization, and multivariate Cox validation |
| `13_multimodel_comparison.py` | Multi-model benchmarking (LASSO, Ridge, Elastic Net, RSF, Stepwise Cox) |
| `14_drug_sensitivity_prediction.py` | Computational drug sensitivity prediction (oncoPredict-style) |
| `15_molecular_docking.py` | Molecular docking with AutoDock Vina (CSF1R, TGFBR1) |
| `16_nomogram.py` | Nomogram construction, calibration curves, and decision curve analysis |

## Data Sources

- **scRNA-seq**: GEO accession [GSE131928](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE131928)
- **TCGA-GBM**: [UCSC Xena](https://xenabrowser.net/) (STAR TPM)
- **CGGA**: [CGGA portal](http://www.cgga.org.cn/) (mRNAseq_693)
- **Protein structures**: PDB IDs 4R7H (CSF1R), 3TZM (TGFBR1)

## Usage

Scripts are numbered in execution order. Place raw data files in a `data/` directory at the same level as the scripts, then run sequentially:

```bash
python 01_extract_and_organize.py
python 02_scRNA_analysis.py
# ... and so on
```

Results are saved to `results/` subdirectories.
