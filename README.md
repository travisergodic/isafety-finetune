# iSafety Bench Finetuning

## Download iSafety Data
```bash
sudo apt install git-lfs
git lfs install
git clone https://hf-mirror.com/datasets/raiyaanabdullah/isafety-bench
cd isafety-bench
git lfs pull
```

## Preprare Dataset
```bash
python ${prjt_root}/preprocess/make_isafety_ds.py
```


## Fine-tuning
1. **PSFT**
  ```bash
  cd ${prjt_root}/verl
  bash recipe/psft/run_psft_isafety_ngpu_3b.sh
  ```

