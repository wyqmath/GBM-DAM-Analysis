import pandas as pd
import numpy as np
import os
import sys
import zipfile

# ================= Configuration =================
WORK_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(WORK_DIR, "data")
RESULT_DIR = os.path.join(WORK_DIR, "results", "step5_Immuno_Drug")
MODEL_DIR = os.path.join(WORK_DIR, "results", "step3_Prognostic_Model")

# File paths
COEF_FILE = os.path.join(MODEL_DIR, "Final_LASSO_Coefficients.csv")
TCGA_RAW_FILE = os.path.join(DATA_DIR, "TCGA-GBM.star_tpm.tsv_unitlog2(tpm+1).gz")
TCGA_SURV_FILE = os.path.join(DATA_DIR, "TCGA-GBM.survival.tsv.gz")
MAP_FILE = os.path.join(DATA_DIR, "gencode.v36.annotation.gtf.gene.probemap")
CGGA_ZIP = os.path.join(DATA_DIR, "CGGA.mRNAseq_693.RSEM-genes.20200506.txt.zip")

if not os.path.exists(RESULT_DIR):
    os.makedirs(RESULT_DIR)

# ================= Core Processing Functions =================

def load_coefficients():
    """Load and clean coefficient file"""
    print(f" Loading coefficient file: {COEF_FILE}")
    # First column is gene name (index), second column is coefficient
    df = pd.read_csv(COEF_FILE, index_col=0) 


    
    # Fix column names
    df.index.name = 'Gene'
    df.columns = ['Coefficient']
    
    # Reset index for downstream processing
    df = df.reset_index()
    print(f"    Coefficients loaded: {len(df)} genes")
    print(f"      Example: {df.head(1).to_dict('records')}")
    return df

def load_id_mapping():
    """Load Ensembl ID -> Gene Symbol mapping (strip version numbers)"""
    print(f" Loading ID mapping: {MAP_FILE}")
    # probemap format: id <tab> gene <tab> ...
    # Read only the first two columns
    map_df = pd.read_csv(MAP_FILE, sep='\t', header=None, usecols=[0, 1], names=['id', 'gene'])
    
    # Strip version numbers (ENSG000001.5 -> ENSG000001)
    map_df['id_clean'] = map_df['id'].str.split('.').str[0]
    
    # Build mapping dict: clean_id -> gene
    id_map = dict(zip(map_df['id_clean'], map_df['gene']))
    print(f"    Mapping complete: {len(id_map)}  entries (key example: {list(id_map.keys())[0]})")
    return id_map

def calculate_risk_score(expr_df, coef_df, dataset_name):
    """Calculate RiskScore"""
    # Ensure genes are in index (expr_df is gene x sample)
    common_genes = [g for g in coef_df['Gene'] if g in expr_df.index]
    
    if len(common_genes) < len(coef_df):
        missing = set(coef_df['Gene']) - set(common_genes)
        print(f"   ️ {dataset_name} Missing model genes: {missing}")
    
    # Extract subset
    sub_expr = expr_df.loc[common_genes]
    
    # Calculate
    risk = pd.Series(0.0, index=expr_df.columns)
    for gene in common_genes:
        coef = coef_df.loc[coef_df['Gene'] == gene, 'Coefficient'].values[0]
        risk += sub_expr.loc[gene] * coef
        
    print(f"    {dataset_name} Risk Score calculated (based on {len(common_genes)} genes)")
    return risk

def process_tcga(coef_df, id_map):
    print(f"\n Processing TCGA (Ensembl -> Symbol)...")

    # 1. Read raw data
    df = pd.read_csv(TCGA_RAW_FILE, sep='\t', index_col=0)
    print(f"   Raw sample count: {df.shape[1]}")

    # 1b. Filter: keep tumor samples (01/02), remove normal tissue (11)
    tumor_cols = [c for c in df.columns if c.split('-')[3][:2] in ('01', '02')]
    normal_cols = [c for c in df.columns if c.split('-')[3][:2] == '11']
    if normal_cols:
        print(f"   Removed {len(normal_cols)} normal tissue samples: {normal_cols}")
    df = df[tumor_cols]

    # 1c. Filter: keep only samples with survival data
    surv = pd.read_csv(TCGA_SURV_FILE, sep='\t')
    surv_ids = set(surv['sample'].values)
    has_surv = [c for c in df.columns if c in surv_ids]
    no_surv = [c for c in df.columns if c not in surv_ids]
    if no_surv:
        print(f"   Removed {len(no_surv)} samples without survival data: {no_surv}")
    df = df[has_surv]
    print(f"   Filtered sample count: {df.shape[1]}")
    
    # 2. Clean index (strip version numbers)
    df.index = df.index.astype(str).str.split('.').str[0]
    print(f"   Index Cleaned Example: {df.index[0]}")
    
    # 3. Map to gene symbols
    df['Symbol'] = df.index.map(id_map)
    
    # 4. Remove unmatched rows
    df_clean = df.dropna(subset=['Symbol'])
    print(f"   ID mapping: {len(df_clean)} / {len(df)} matched")
    
    # 5. Handle duplicate genes (average)
    df_final = df_clean.groupby('Symbol').mean()
    
    # 6. Calculate Risk
    risk = calculate_risk_score(df_final, coef_df, "TCGA")
    
    # 7. Export TIDE input
    out_file = os.path.join(RESULT_DIR, "TCGA_for_TIDE.txt")
    df_final.to_csv(out_file, sep='\t')
    print(f"    TIDE file exported: {out_file}")
    
    return risk

def process_cgga(coef_df):
    print(f"\n Processing CGGA (ZIP)...")
    
    # Find the correct file in zip
    target_file = None
    with zipfile.ZipFile(CGGA_ZIP, 'r') as z:
        for filename in z.namelist():
            # Exclude __MACOSX and require .txt
            if filename.endswith('.txt') and '__MACOSX' not in filename:
                target_file = filename
                break
        
        if not target_file:
            print(" Error: No valid txt file found in ZIP")
            return None
            
        print(f"    Reading file from ZIP: {target_file}")
        with z.open(target_file) as f:
            df = pd.read_csv(f, sep='\t')

    # Process column names
    # CGGA 693 format: Gene_Name, Gene_ID, Sample1, Sample2...

    if 'Gene_Name' in df.columns:
        df = df.set_index('Gene_Name')
    elif 'Gene_name' in df.columns:
        df = df.set_index('Gene_name')
    else:
        # Assume first column is index
        df = df.set_index(df.columns[0])
        
    # Remove Gene_ID column if present
    if 'Gene_ID' in df.columns:
        df = df.drop(columns=['Gene_ID'])
    
    # Remove duplicate indices
    df = df.groupby(df.index).mean()
    
    # Log2 transform check
    if df.max().max() > 100:
        print("   Max > 100, applying Log2(x+1)...")
        df = np.log2(df + 1)
        
    # Calculate Risk
    risk = calculate_risk_score(df, coef_df, "CGGA")
    
    # Export TIDE input
    out_file = os.path.join(RESULT_DIR, "CGGA_for_TIDE.txt")
    df.to_csv(out_file, sep='\t')
    print(f"    TIDE file exported: {out_file}")
    
    return risk

# ================= Main Pipeline =================

def main():
    # 1. Prepare
    coef_df = load_coefficients()
    id_map = load_id_mapping()
    
    # 2. Process
    tcga_risk = process_tcga(coef_df, id_map)
    cgga_risk = process_cgga(coef_df)
    
    if tcga_risk is None or cgga_risk is None:
        print(" Processing interrupted. Check errors above.")
        return

    # 3. Stratify and save
    cutoff = tcga_risk.median()
    print(f"\n Risk Cutoff (TCGA Median): {cutoff:.4f}")
    
    tcga_meta = pd.DataFrame({'RiskScore': tcga_risk, 'RiskGroup': np.where(tcga_risk > cutoff, 'High', 'Low'), 'Dataset': 'TCGA'})
    cgga_meta = pd.DataFrame({'RiskScore': cgga_risk, 'RiskGroup': np.where(cgga_risk > cutoff, 'High', 'Low'), 'Dataset': 'CGGA'})
    
    full_meta = pd.concat([tcga_meta, cgga_meta])
    meta_out = os.path.join(RESULT_DIR, "Clinical_Risk_Groups_Merged.csv")
    full_meta.to_csv(meta_out)
    
    print(f"\n Complete. Upload txt files to TIDE website.")

if __name__ == "__main__":
    main()