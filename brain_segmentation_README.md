Quick Brain Tumor Segmentation

This Streamlit app allows you to upload a brain MRI image and (optionally) a mask to run quick segmentation methods.

Requirements

- Python 3.8+
- See `requirements.txt` for packages

Main features

- Upload MRI image
- Upload corresponding mask (optional)
- Fast Otsu segmentation
- Simple thresholding
- Lightweight U-Net with optional quick training on uploaded pair

How to run

1. Create a virtual environment
2. pip install -r requirements.txt
3. Run: streamlit run brain_tumor_segmentation.py

Notes

- IMG_SIZE reduced to 128 for faster processing.
- If you don't have a mask, use the Fast Otsu method for quick results.
