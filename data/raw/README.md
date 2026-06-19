# Raw dataset

Place the corpus Excel file here as `dataset.xlsx`.

Original filename: `тексты и саммари_202605081509.xlsx`

The file is ~166 MB. For **GitHub**, use Git LFS:

```bash
git lfs install
git lfs track "data/raw/*.xlsx"
git add .gitattributes data/raw/dataset.xlsx
```

Without LFS, GitHub rejects files over 100 MB.
