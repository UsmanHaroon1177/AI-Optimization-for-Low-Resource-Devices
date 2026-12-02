# Datasets (raw data removed 2026-10-12 to free disk space)

The contents of `data/raw/` were deleted locally. This is the inventory of what was there,
so it can be re-downloaded. Kept: `raw/asr/eval/` (evaluation results),
`raw/asr/user_recordings/`, `raw/asr/symptoms_tts/sentences.txt`, and dataset READMEs/schemas.
`data/processed/` and the scripts in `data/` were not touched.

| Dataset | Size | Files | Contents |
|---|---|---|---|
| asr | 3.03 GB | 73 | `cv` (Common Voice, HF cache), `eval`, `parquet-data`, `symptoms_tts`, `user_recordings` |
| DermaCon-IN | 1.67 GB | 2,699 | `Dataset0`, `Dataset1`, `METADATA` |
| DermNet | 0.07 GB | 849 | Atopic Dermatitis, Eczema, Poison Ivy / Contact Dermatitis, Psoriasis / Lichen Planus |
| DermNet_full_mirror | 0.13 GB | 2,590 | `DermNet` (HF cache) |
| DoctorSkinDisease | 0.05 GB | 849 | `Data set-20250810T125436Z-1-001` |
| Fitzpatrick17k | 0.02 GB | 240 | Contact_Dermatitis, Psoriasis, Seborrheic_Dermatitis, Vitiligo (see `download_f17k.py`, `download_f17k_atlas.py`) |
| MEMI-DS | 0.18 GB | 393 | `crops`, `masks` (see `build_memi_crops.py`) |
| negatives | 2.83 GB | 31,317 | `dtd`, `lfw_home`, `oxford_pets`, `val2017` (COCO) |
| SCIN | 1.09 GB | 889 | `images` |
| SkinDiseaseBD | 0.95 GB | 1,810 | `aug512`, `raw` (see `label_skindiseasebd.py`) |
| SkinDiseaseImage | 0.51 GB | 6,691 | Eczema, Atopic Dermatitis, Psoriasis / Lichen Planus, Tinea / Fungal infections |
| SkinDisNet | 0.04 GB | 1,297 | `Preprocessed` |

Total removed: about 10.5 GB, 49,698 files.
