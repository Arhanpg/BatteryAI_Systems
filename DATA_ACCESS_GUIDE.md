# Data access and artifact policy

The canonical Phase 1 model-ready data is generated locally and may be tracked through Git LFS. A GitHub file view that shows a small pointer object is **not** the dataset.

From a clone, verify before running any experiment:

```powershell
git lfs install
git lfs pull
git lfs ls-files --size
Get-Item .\outputs\phase1\model_ready_all_sources.csv
```

The expected local CSV is hundreds of MB, not a 134-byte pointer. Run:

```powershell
$py = '.\path\to\python.exe'
& $py -B .\research\audit_repository.py --data-root 'D:\Battery datasett'
```

Raw CALCE, MIT/Stanford, and XJTU source archives remain outside the Git repository. The repository stores source inventory, extraction provenance, checksums/manifests, small result tables, and code. It does not claim that LFS pointers or incomplete local data are usable evidence.
