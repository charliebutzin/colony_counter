import streamlit as st 
import pandas as pd
import numpy as np
import tifffile as tiff
import matplotlib.pyplot as plt
from cellpose import models, utils, plot
from PIL import Image
import time
from streamlit_cropper import st_cropper
import io
import zipfile


# print(help(st_cropper))  # Print the help documentation for st_cropper
# --- FUNCTIONS (The Engine) ---

@st.cache_resource 
def load_cellpose_model():
    return models.CellposeModel(pretrained_model='cyto3', gpu=True)

def process_image_from_img(model, img, flow_threshold=0.4):
    masks, flows, styles = model.eval(img, diameter=None, flow_threshold=flow_threshold)
    return img, masks

def create_visualization(img, masks):
    outlines = utils.outlines_list(masks)
    mask_RGB = plot.mask_overlay(img, masks)
    count = masks.max()
    
    fig, ax = plt.subplots(figsize=(10, 10))
    ax.set_title(f'colony number: {count}', size=30)
    ax.imshow(mask_RGB)
    
    for o in outlines:
        ax.plot(o[:, 0], o[:, 1], color='white', lw=0.5)
        ax.plot(o[:, 0].mean(), o[:, 1].mean(), 'kx', markersize=3)
    
    ax.set_axis_off()
    return fig

# -----------------------

box_color = "#FF0000"
model = load_cellpose_model()

st.header(":rainbow[Colony Counter AI] :microbe:", text_alignment="center")

# Session state to avoid recounting
if "processed_files" not in st.session_state:
    st.session_state.processed_files = {}

# Table placeholder
table_placeholder = st.empty()

uploaded_files = st.sidebar.file_uploader(
    "Upload image file", accept_multiple_files=True,
    type=["png", "tiff", "jpg", "tif"]
)

cropped_images = {}

if uploaded_files:
    for uploaded_file in uploaded_files:

        img = Image.open(uploaded_file)

        # ---- DEFAULT SELECTION = WHOLE IMAGE ----
        width, height = img.size
        cropped_img = st_cropper(
            img,
            box_color=box_color,
            aspect_ratio=None,
            default_coords=(0, img.width-1, 0, img.height-1)
        )

        cropped_images[uploaded_file.name] = np.array(cropped_img)

        # Display original preview
        fig1, ax = plt.subplots(figsize=(6,6))
        ax.set_title(uploaded_file.name, size=20)
        ax.set_axis_off()
        ax.imshow(cropped_img)
        # st.pyplot(fig1)

    # -------- ANALYZE BUTTON AT VERY BOTTOM --------
    if st.button("Analyze Images"):

        results_data = []
        zip_buffer = io.BytesIO()
        zip_file = zipfile.ZipFile(zip_buffer, "w")

        for file_name, cropped_numpy in cropped_images.items():

            # ---- DO NOT RECOUNT IF ALREADY PROCESSED ----
            if file_name in st.session_state.processed_files:
                count = st.session_state.processed_files[file_name]["count"]
                fig2 = st.session_state.processed_files[file_name]["fig"]
            else:
                img, masks = process_image_from_img(
                    model=model,
                    img=cropped_numpy,
                    flow_threshold=0.4
                )
                count = int(masks.max())
                fig2 = create_visualization(img, masks)

                # Save to session
                st.session_state.processed_files[file_name] = {
                    "count": count,
                    "fig": fig2
                }

            results_data.append({
                "File Name": file_name,
                "Colony Count": count
            })

            # Add image to ZIP
            img_buf = io.BytesIO()
            fig2.savefig(img_buf, format="png", bbox_inches='tight')
            zip_file.writestr(f"counted_{file_name}.png", img_buf.getvalue())

            # --- SIDE BY SIDE DISPLAY ---
            left_col, right_col = st.columns(2)

            with left_col:
                fig_crop, ax1 = plt.subplots(figsize=(8,8))
                ax1.set_title(f"{file_name} (Cropped)", size=20)
                ax1.imshow(cropped_numpy)
                ax1.set_axis_off()
                st.pyplot(fig_crop)

            with right_col:
                st.pyplot(fig2)

        zip_file.close()

        # -------- DISPLAY TABLE --------
        results_df = pd.DataFrame(results_data)
        table_placeholder.dataframe(
            results_df,
            use_container_width=True,
            hide_index=True
        )

        results_df
        # -------- ADD CSV INTO ZIP --------
        csv_bytes = results_df.to_csv(index=False).encode("utf-8")

        with zipfile.ZipFile(zip_buffer, "a") as zip_file:
            zip_file.writestr("colony_counts.csv", csv_bytes)

        zip_buffer.seek(0)

        # -------- SINGLE DOWNLOAD BUTTON --------
        st.download_button(
            label="Download All Results (ZIP)",
            data=zip_buffer.getvalue(),
            file_name="colony_counter_results.zip",
            mime="application/zip"
        )


        