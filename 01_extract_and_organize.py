import os
import tarfile
import zipfile
import shutil
import glob

# ================= Configuration =================
BASE_DIR = "./data"
DIRS = {
    "scRNA": os.path.join(BASE_DIR, "scRNA_extracted"),
    "CGGA": os.path.join(BASE_DIR, "CGGA_extracted"),
    "TCGA": BASE_DIR
}

for d in DIRS.values():
    os.makedirs(d, exist_ok=True)

print("Starting data extraction and organization...")

# ------------------------------------------------
# 1. Process scRNA-seq (GSE131928_RAW.tar)
# ------------------------------------------------
tar_path = os.path.join(BASE_DIR, "GSE131928_RAW.tar")
if os.path.exists(tar_path):
    print(f"Extracting scRNA-seq data: {tar_path} ...")
    print(f"   Target directory: {DIRS['scRNA']}")
    try:
        with tarfile.open(tar_path, "r:") as tar:
            members = [m for m in tar.getmembers() if "10X" in m.name]
            if not members:
                print("   Warning: No files explicitly marked '10X' found in tar. Extracting all.")
                tar.extractall(path=DIRS['scRNA'])
            else:
                print(f"   Mixed dataset, extracting {len(members)} 10X Genomics files...")
                tar.extractall(path=DIRS['scRNA'], members=members)
        print("   scRNA extraction complete.")
    except Exception as e:
        print(f"   Extraction failed: {e}")
else:
    print(f"Not found: {tar_path}")

# ------------------------------------------------
# 2. Process CGGA (Zip files)
# ------------------------------------------------
cgga_files = glob.glob(os.path.join(BASE_DIR, "CGGA*.zip"))
for zip_path in cgga_files:
    print(f"Extracting CGGA data: {os.path.basename(zip_path)} ...")
    try:
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(DIRS['CGGA'])
        print("   Extraction complete.")
    except Exception as e:
        print(f"   Extraction failed: {e}")

# ------------------------------------------------
# 3. Check extraction results
# ------------------------------------------------
print("\nFile structure inspection:")

sc_files = os.listdir(DIRS['scRNA'])
sc_files.sort()
print(f"   scRNA directory contains {len(sc_files)} files. First 5:")
for f in sc_files[:5]:
    print(f"      - {f}")

print("\nStep 1.1 data preparation complete.")
