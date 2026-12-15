# Dataset source

**Medical Transcriptions** (`mtsamples.csv`), compiled by Tara Boyle from https://mtsamples.com

- Original page: https://www.kaggle.com/datasets/tboyle10/medicaltranscriptions
- Licence: listed as CC0 (public domain) in the `clinspacy` R documentation:
  https://search.r-project.org/CRAN/refmans/clinspacy/html/dataset_mtsamples.html
  (Please confirm the licence box on the Kaggle page yourself.)
- Public GitHub copy used for automatic download:
  https://raw.githubusercontent.com/salgadev/medical_transcriptions/master/mtsamples.csv
- MD5: `d8547837775283c95b8a70119da806f8` (identical for both)

## Structure (verified)
4,999 rows, 6 columns: `Unnamed: 0`, `description`, `medical_specialty` (target), `sample_name`,
`transcription` (input), `keywords`. 33 missing transcriptions, 1,068 missing keywords.

## Getting the file
Run the notebook: it downloads the file into `data/` if it is missing. Or download it from Kaggle and
place it at `data/mtsamples.csv`. The CSV is excluded from Git by `.gitignore`; the app does not need it.
