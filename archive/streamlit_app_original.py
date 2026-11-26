import streamlit as st
import pandas as pd
import numpy as np
import tifffile as tiff
import matplotlib.pyplot as plt
from cellpose import models, utils, plot
from PIL import Image

# --- FUNCTIONS (The Engine) ---

@st.cache_resource # This keeps the model in memory so it doesn't reload every time
def load_cellpose_model():
    return models.CellposeModel(pretrained_model='cyto3', gpu=True)

def process_image(model, image_bytes, flow_threshold=0.4):
    # Load the image from the uploaded bytes
    img = tiff.imread(image_bytes)
    
    # Run segmentation
    masks, flows, styles = model.eval(img, diameter=None, flow_threshold=flow_threshold)
    return img, masks

def create_visualization(img, masks):
    """Generates the figure with outlines and centers."""
    outlines = utils.outlines_list(masks)
    mask_RGB = plot.mask_overlay(img, masks)
    count = masks.max()
    
    # Create the Matplotlib figure
    fig, ax = plt.subplots(figsize=(10, 10))
    ax.set_title(f'colony number: {count}',size = 30)
    ax.imshow(mask_RGB)
    
    for o in outlines:
        ax.plot(o[:, 0], o[:, 1], color='white', lw=0.5)
        ax.plot(o[:, 0].mean(), o[:, 1].mean(), 'kx', markersize=3)
    
    ax.set_axis_off()
    return fig


# load the model
model = load_cellpose_model()

#title

st.header(":rainbow[Colony Counter AI] :microbe:", text_alignment="center")

#fileupload

uploaded_files = st.file_uploader(
    "Upload image file", accept_multiple_files=True, type=["png", "tiff", "jpg", "tif"]
)

for uploaded_file in uploaded_files:
    #st.write(uploaded_file.name)

    img, masks = process_image(model=model, image_bytes=uploaded_file, flow_threshold=0.4)

    fig2 = create_visualization(img, masks)
    
    fig1, ax = plt.subplots(figsize=(10,10))
    ax.set_title(uploaded_file.name, size=30)
    ax.set_axis_off()
    ax.imshow(img)
    # st.pyplot(fig)

    #columns

    left_co, right_co = st.columns(2)
    with left_co:
        st.pyplot(fig1)
    with right_co:
        st.pyplot(fig2)


#WAIT

import time


with st.spinner("Wait for it...", show_time=True):
    time.sleep(1)
st.success("Done!")
st.button("Rerun")
