import os
import io
import cv2
import numpy as np
import streamlit as st
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split

try:
    from tensorflow.keras.models import Model
    from tensorflow.keras.layers import Input, Conv2D, MaxPooling2D, UpSampling2D, concatenate
    from keras.optimizers import Adam
    TF_AVAILABLE = True
except Exception:
    TF_AVAILABLE = False
    # handle TF not available: disable DL UI or use classical methods

# ----------------------------
# SETTINGS
# ----------------------------
IMG_SIZE = 128  # Image Size (reduced for faster processing)
DATA_DIR = "C:/Users/lenovo/Downloads/Brain Tumer Segmentation/images"
MASK_DIR = "C:/Users/lenovo/Downloads/Brain Tumer Segmentation/masks" 

# ----------------------------
# FUNCTIONS
# ----------------------------

def load_images(img_dir, mask_dir):
    images = []
    masks = []
    for img_name in os.listdir(img_dir):
        img_path = os.path.join(img_dir, img_name)
        mask_path = os.path.join(mask_dir, img_name)
        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        if img is not None and mask is not None:
            img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
            mask = cv2.resize(mask, (IMG_SIZE, IMG_SIZE))
            images.append(img)
            masks.append(mask)
    images = np.array(images) / 255.0
    masks = np.array(masks) / 255.0
    images = images[..., np.newaxis]
    masks = masks[..., np.newaxis]
    return images, masks


def read_uploaded_image(uploaded_file):
    # read file-like uploaded MRI and return resized grayscale image (uint8)
    file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
    img = cv2.imdecode(file_bytes, cv2.IMREAD_GRAYSCALE)
    if img is None:
        return None
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    return img


def read_uploaded_mask(uploaded_file):
    # read file-like uploaded mask and return resized binary mask (0/1)
    try:
        file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
        mask = cv2.imdecode(file_bytes, cv2.IMREAD_GRAYSCALE)
    except Exception:
        return None
    if mask is None:
        return None
    mask = cv2.resize(mask, (IMG_SIZE, IMG_SIZE))
    # Binarize: if mask is already 0/255 or soft, threshold it
    _, mask_bin = cv2.threshold(mask, 127, 1, cv2.THRESH_BINARY)
    return mask_bin


def simple_threshold_segmentation(image):
    blurred = cv2.GaussianBlur(image, (5, 5), 0)
    _, thresh = cv2.threshold(blurred, 45, 255, cv2.THRESH_BINARY)
    return thresh


def fast_otsu_segmentation(image, mask=None):
    # Use Otsu thresholding; if mask provided, compute threshold only within mask region
    if mask is not None:
        # mask expected to be 0/1
        masked_pixels = image[mask.astype(bool)]
        if masked_pixels.size == 0:
            # fallback to full image
            _, th = cv2.threshold(image, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        else:
            # compute Otsu threshold value on masked pixels
            try:
                val, _ = cv2.threshold(masked_pixels, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            except Exception:
                val = 0
            # apply threshold to whole image using computed val
            _, th = cv2.threshold(image, val, 255, cv2.THRESH_BINARY)
    else:
        _, th = cv2.threshold(image, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # Morphological cleanup
    kernel = np.ones((3, 3), np.uint8)
    th = cv2.morphologyEx(th, cv2.MORPH_OPEN, kernel, iterations=1)
    th = cv2.morphologyEx(th, cv2.MORPH_CLOSE, kernel, iterations=1)
    return th


def build_unet():
    inputs = Input((IMG_SIZE, IMG_SIZE, 1))

    # lightweight U-Net for faster training
    c1 = Conv2D(8, (3, 3), activation='relu', padding='same')(inputs)
    c1 = Conv2D(8, (3, 3), activation='relu', padding='same')(c1)
    p1 = MaxPooling2D((2, 2))(c1)
    
    c2 = Conv2D(16, (3, 3), activation='relu', padding='same')(p1)
    c2 = Conv2D(16, (3, 3), activation='relu', padding='same')(c2)
    p2 = MaxPooling2D((2, 2))(c2)

    
    c3 = Conv2D(32, (3, 3), activation='relu', padding='same')(p2)
    c3 = Conv2D(32, (3, 3), activation='relu', padding='same')(c3)

    u1 = UpSampling2D((2, 2))(c3)
    u1 = concatenate([u1, c2])
    c4 = Conv2D(16, (3, 3), activation='relu', padding='same')(u1)

    u2 = UpSampling2D((2, 2))(c4)
    u2 = concatenate([u2, c1])
    c5 = Conv2D(8, (3, 3), activation='relu', padding='same')(u2)

    outputs = Conv2D(1, (1, 1), activation='sigmoid')(c5)

    model = Model(inputs=[inputs], outputs=[outputs])
    model.compile(optimizer=Adam(), loss='binary_crossentropy', metrics=['accuracy'])
    return model


def plot_results(image, mask, prediction):
    fig, axs = plt.subplots(1, 3, figsize=(12, 4))
    axs[0].imshow(image.squeeze(), cmap='gray')
    axs[0].set_title('Original MRI')
    if mask is None:
        axs[1].imshow(np.zeros_like(image).squeeze(), cmap='gray')
        axs[1].set_title('Ground Truth (none)')
    else:
        axs[1].imshow(mask.squeeze(), cmap='gray')
        axs[1].set_title('Ground Truth')

    axs[2].imshow(prediction.squeeze(), cmap='gray')
    axs[2].set_title('Predicted Mask')
    for ax in axs:
        ax.axis('off')
    st.pyplot(fig)

# ----------------------------
# STREAMLIT APP
# ----------------------------

def main():
    st.title("Brain Tumor Segmentation")

    menu = ["Simple Thresholding", "Fast Otsu", "Deep Learning (U-Net)"]
    choice = st.sidebar.selectbox("Select Method", menu)

    uploaded_file = st.file_uploader("Upload a Brain MRI Image", type=['png', 'jpg', 'jpeg'])
    uploaded_mask_file = st.file_uploader("Upload corresponding mask (optional)", type=['png', 'jpg', 'jpeg'])

    if uploaded_file is not None:
        # read image and optional mask
        uploaded_file.seek(0)
        image = read_uploaded_image(uploaded_file)
        if image is None:
            st.error("Could not read uploaded image")
            return
        st.image(image, caption='Uploaded MRI', use_container_width=True)

        mask = None
        if uploaded_mask_file is not None:
            uploaded_mask_file.seek(0)
            mask = read_uploaded_mask(uploaded_mask_file)
            if mask is None:
                st.warning("Uploaded mask could not be read or is invalid. Ignoring mask.")
            else:
                # show mask nicely scaled to 0-255
                st.image((mask * 255).astype(np.uint8), caption='Uploaded Mask', use_container_width=True)

        if choice == "Simple Thresholding":
            segmented = simple_threshold_segmentation(image)
            st.image(segmented, caption='Thresholded Tumor', use_container_width=True)

        elif choice == "Fast Otsu":
            segmented = fast_otsu_segmentation(image, mask=mask)
            st.image(segmented, caption='Fast Otsu Segmentation', use_container_width=True)

        elif choice == "Deep Learning (U-Net)":
            if not TF_AVAILABLE:
                st.error("TensorFlow/Keras is not available. Cannot run Deep Learning (U-Net) segmentation.")
                return

            st.info("Running a lightweight U-Net. For speed, a quick in-memory training on the uploaded pair is available if you uploaded a mask.")

            if mask is not None:
                quick_train = st.checkbox("Quick train on uploaded image+mask (fast, few epochs)")
            else:
                quick_train = False

            if quick_train and mask is not None:
                # build tiny dataset from uploaded pair with simple augmentations
                imgs = []
                msks = []
                pairs = [(image, mask)]
                # augment flips
                for img0, m0 in pairs:
                    imgs.append(img0)
                    msks.append(m0)
                    imgs.append(np.fliplr(img0))
                    msks.append(np.fliplr(m0))
                    imgs.append(np.flipud(img0))
                    msks.append(np.flipud(m0))

                X = np.array(imgs) / 255.0
                y = np.array(msks)
                X = X[..., np.newaxis]
                y = y[..., np.newaxis]

                model = build_unet()
                model.fit(X, y, epochs=6, batch_size=2, verbose=0)

                input_img = image / 255.0
                input_img = input_img[np.newaxis, ..., np.newaxis]
                pred_mask = model.predict(input_img)[0]
                pred_mask = (pred_mask > 0.5).astype(np.uint8)
                plot_results(image, mask[..., np.newaxis], pred_mask)

            else:
                # fallback: train on dataset from DATA_DIR (may be slow) or show fast methods
                st.info("Loading dataset from disk and training U-Net (this may take longer). If you'd like a faster run, upload a mask and enable quick training.")
                images, masks = load_images(DATA_DIR, MASK_DIR)
                if len(images) == 0:
                    st.error("No dataset found on disk. Upload a mask to use quick training or add dataset files to DATA_DIR.")
                    return
                X_train, X_test, y_train, y_test = train_test_split(images, masks, test_size=0.2, random_state=42)

                model = build_unet()
                model.fit(X_train, y_train, validation_data=(X_test, y_test), epochs=5, batch_size=8)

                input_img = image / 255.0
                input_img = input_img[np.newaxis, ..., np.newaxis]
                pred_mask = model.predict(input_img)[0]
                pred_mask = (pred_mask > 0.5).astype(np.uint8)

                # if user uploaded mask, show it; otherwise pass None
                plot_results(image, mask[..., np.newaxis] if mask is not None else None, pred_mask)

if __name__ == '__main__':
    main()
