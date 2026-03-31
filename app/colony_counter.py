# IMPORT PACKAGES
import streamlit as st 
import pandas as pd
import numpy as np
import tifffile as tiff
import matplotlib.pyplot as plt
from cellpose import models, utils, plot
from PIL import Image
from streamlit_cropper import st_cropper
import io
import zipfile

# PAGE LAYOUT SETTINGS
st.set_page_config(layout="wide")

# DEFINING FUNCTIONS
@st.cache_resource 
def load_cellpose_model():
    return models.CellposeModel(pretrained_model='cyto3', gpu=True)

def process_image_from_img(model, img, flow_threshold=0.4):
    masks, flows, styles = model.eval(img, diameter=None, flow_threshold=flow_threshold)
    return img, masks

def create_visualization_image(img, masks):
    outlines = utils.outlines_list(masks)
    mask_RGB = plot.mask_overlay(img, masks)
    count = masks.max()
    
    fig, ax = plt.subplots(figsize=(10, 10)) 
    ax.imshow(mask_RGB)
    for o in outlines:
        ax.plot(o[:, 0], o[:, 1], color='white', lw=0.5)
    ax.set_axis_off()
    
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches='tight', pad_inches=0)
    plt.close(fig)
    return Image.open(buf), int(count)

def my_box_center(img, aspect_ratio=None):
    w, h = img.size
    side = min(w, h) * 0.6
    return {'left': (w-side)//2, 'top': (h-side)//2, 'width': side, 'height': side}

# PERSONILIZATION
box_color = "#FF0000"
model = load_cellpose_model()

# Centered 70px Rainbow Header
# Centered 70px Rainbow Header
st.markdown(
    """
    <div style='text-align: center;'>
        <h1 style='font-size: 70px; background: linear-gradient(to right, red, orange, green, blue, indigo, violet); -webkit-background-clip: text; -webkit-text-fill-color: transparent; margin-bottom: 0px;'>
            Colony Counter AI 🦠
        </h1>
        <div style='height: 5px; background: linear-gradient(to right, red, orange, yellow, green, blue, indigo, violet); width: 100%; border-radius: 5px;'></div>
    </div>
    <br>
    """, 
    unsafe_allow_html=True
)


# CREATE CACHE
if "processed_files" not in st.session_state:
    st.session_state.processed_files = {}
if "zip_data" not in st.session_state:
    st.session_state.zip_data = None
if "results_df" not in st.session_state:
    st.session_state.results_df = None

uploaded_files = st.sidebar.file_uploader("Upload image file", accept_multiple_files=True, type=["png", "tiff", "jpg", "tif"])

# LOOP
cropped_inputs = {} 

if uploaded_files:
    for uploaded_file in uploaded_files:
        img_original = Image.open(uploaded_file)

        # 1. Create a smaller copy purely for the UI layout
        img_display = img_original.copy()
        img_display.thumbnail((600, 600), Image.Resampling.LANCZOS)
        
        # 2. Calculate the scale ratios to map coordinates later
        scale_w = img_original.width / img_display.width
        scale_h = img_original.height / img_display.height
        
        # 3. Fixed Columns with tight middle spacer
        # left_col, spacer, right_col = st.columns([5, 2.5, 5], vertical_alignment="center")
        left_col, spacer, right_col = st.columns([4, 1, 4], vertical_alignment="center")

        with left_col:
            # Centered file name
            st.markdown(f"<div style='text-align: center; width: 100%;'><h3>{uploaded_file.name}</h3></div>", unsafe_allow_html=True)
            
            crop_box = st_cropper(
                img_display,
                box_color=box_color,
                aspect_ratio=None,
                default_coords=(0, img_display.width-2, 0, img_display.height-2),
                return_type = 'box',
                # should_resize_image=True, 
                box_algorithm=my_box_center,
                key=f"crop_{uploaded_file.name}"
            )
            
            # 4. Map the thumbnail coordinates back to the high-res original
            left = int(crop_box['left'] * scale_w)
            top = int(crop_box['top'] * scale_h)
            right = int((crop_box['left'] + crop_box['width']) * scale_w)
            bottom = int((crop_box['top'] + crop_box['height']) * scale_h)
            
            # 5. Crop the original high-res image
            cropped_img_high_res = img_original.crop((left, top, right, bottom))
            
            # 6. Resize a version ONLY for consistent internal sizing if desired
            # (Using 1024x1024 or keeping original crop size is better for AI than 500x500)
            cropped_img_final = cropped_img_high_res.convert("RGB")
            # cropped_img_final = cropped_img_high_res.resize((500, 500), Image.Resampling.LANCZOS)
            
            # Store the final high-res (or cleanly resized) image in the dictionary for the model
            cropped_inputs[uploaded_file.name] = cropped_img_final



        # ARROW
        with spacer:
            st.markdown(
                """
                <div style='text-align: center; display: flex; align-items: center; justify-content: center; height: 100%;'>
                    <h1 style='
                        font-size: 10vw; /* Scales with screen width */
                        min-size: 50px;
                        max-size: 200px;
                        background: linear-gradient(to right, red, orange, yellow, green, blue, indigo, violet);
                        -webkit-background-clip: text;
                        -webkit-text-fill-color: transparent;
                        line-height: 1;
                        margin: 0;
                    '>&#10142;</h1>
                </div>
                """, 
                unsafe_allow_html=True
            )

        with right_col:
            if uploaded_file.name in st.session_state.processed_files:
                res = st.session_state.processed_files[uploaded_file.name]
                # Centered result title
                st.markdown(f"<div style='text-align: center; width: 100%;'><h3>Colony Number: {res['count']}</h3></div>", unsafe_allow_html=True)
                st.image(res["img"], use_container_width=True)
            else:
                # Placeholder to keep alignment
                st.write("") 
                st.info("Adjust the red box on the left.")

    st.divider()

    # ONE BUTTON AT THE END FOR ANALYZE
    if st.button("Analyze All Images", use_container_width=True):
        results_list = []
        zip_buffer = io.BytesIO()
        
        with zipfile.ZipFile(zip_buffer, "w") as zip_file:
            # file_name is the key, high_res_crop is the value from our dictionary
            for file_name, high_res_crop in cropped_inputs.items():
                with st.spinner(f'Processing {file_name}....'):
                    # convert the high-res PIL image to numpy for Cellpose
                    cropped_numpy = np.array(high_res_crop)

                    # Run the model on the high-res data
                    img_res, masks = process_image_from_img(model=model, img=cropped_numpy)
                    res_img, count = create_visualization_image(img_res, masks)
                    
                    # Save results to session state
                    st.session_state.processed_files[file_name] = {"count": count, "img": res_img}
                    results_list.append({"File Name": file_name, "Colony Count": count})
                    
                    # Save the high-res result to ZIP
                    img_buf = io.BytesIO()
                    res_img.save(img_buf, format="PNG")
                    zip_file.writestr(f"counted_{file_name}.png", img_buf.getvalue())

            df = pd.DataFrame(results_list)
            csv_bytes = df.to_csv(index=False).encode("utf-8")
            zip_file.writestr("colony_counts.csv", csv_bytes)

        # update state and refresh
        zip_buffer.seek(0)
        st.session_state.zip_data = zip_buffer.getvalue()
        st.session_state.results_df = df
        st.rerun()

    # DISPLAY DATA FRAME/TABLE
    if st.session_state.results_df is not None:
        st.markdown("<h3 style='text-align: center;'>Data Table</h3>", unsafe_allow_html=True)
        st.dataframe(st.session_state.results_df, use_container_width=True, hide_index=True)

        st.download_button(
            label="Download All Results (ZIP)",
            data=st.session_state.zip_data,
            file_name="colony_counter_results.zip",
            mime="application/zip",
            key="final_zip_download",
            use_container_width=True
        )
