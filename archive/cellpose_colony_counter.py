#%%
from cellpose import models
import cv2
import tifffile as tiff

#%%
import torch
print(torch.cuda.is_available())
print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else "No GPU")


#%%
#
model = models.CellposeModel(pretrained_model='cyto')
img = cv2.imread('103124-003-1.tif', cv2.IMREAD_GRAYSCALE)

masks, flows, styles, diams = model.eval(img, diameter=None, channels=[0,0])

print('Colony count:', masks.max())  
# %%
# load model
model = models.CellposeModel(pretrained_model='cyto3')

# load image
img = tiff.imread('103124-003-1.tif')

print("Image shape:", img.shape)

# run segmentation
masks, flows, styles = model.eval(
    img,
    diameter=None
)

# count colonies
count = masks.max()

print("Colonies detected:", count)
# %%
