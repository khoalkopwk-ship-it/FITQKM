FITQKM - Stage 2B pilot reference masks
30 independent rough polygon outlines traced from source images at a 200px view.
Not approved ground truth. Verify/edit full masks, especially necklines, cuff gaps, hems and low contrast edges.
15 train / 5 validation / 10 held-out pilot test, one test sample for each of 10 supported groups.
The original product images are NOT included. Use the existing 100_Anh_Quan_Ao_Nam dataset root.
labels.csv stores source and mask SHA-256, relative paths and split. Mask PNGs match EXIF-corrected original resolution.
Use product_labeler.py to review and approve. --allow-pilot is only for reproducing the pilot experiment; do not report pilot metrics as final independently approved test accuracy.
