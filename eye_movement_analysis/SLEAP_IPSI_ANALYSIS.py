import numpy as np
import matplotlib.pyplot as plt
import h5py
import cv2
import pandas as pd
import seaborn as sns
import os
from scipy.ndimage import convolve
import matplotlib as mpl
from matplotlib import font_manager

exp_type = "calc_im"  # "ephys" or "calc_im"
if exp_type == "ephys":
    fps = 142
elif exp_type == "calc_im":
    fps = 120
else:
    raise ValueError("exp_type must be 'ephys' or 'calc_im'")


# Manually create a font property using the full path
arial_font = font_manager.FontProperties(fname='/bucket/ReiterU/common/fonts/arial.ttf')

# Set default font family to use this font
mpl.rcParams['font.family'] = arial_font.get_name()

# Set other style settings
mpl.rcParams.update({
    'font.size': 7,
    'axes.titlesize': 7,
    'legend.fontsize': 7,
    'pdf.fonttype': 42,
    'ps.fonttype': 42,
    'axes.linewidth': 0.5,
    'xtick.major.width': 0.5,
    'xtick.major.size': 2,
    'xtick.minor.size': 2,
    'xtick.minor.width': 0.5,
    'ytick.major.width': 0.5,
    'ytick.minor.width': 0.5,
    'ytick.major.size': 2,
    'ytick.minor.size': 2,
})
mpl.rcParams['font.family'] = arial_font.get_name()
cm=1/2.54

predictions_path='/bucket/ReiterU/kostas/EYE_TRACKING_ANALYSIS_STUFF/SLEAP_TOMO_DATA/IPSI/video_predictions/'
os.listdir(predictions_path)
the_paths=[predictions_path+i for i in os.listdir(predictions_path)]

mm1s=np.load('tomo_cam_cals.npy')

save_path='/home/k/k-tsaridis/SQUID_EPHYS/VISION_PAPER_SUPP/SLEAP_figures/'

os.makedirs(save_path, exist_ok=True)

window_size=15
gen_save_path='/home/k/k-tsaridis/SQUID_EPHYS/SLEAP_IPSI_EYE_TRACKING/TOMO_DATA/analysis/'
DISTANCES=[]
ALL_Xs=[]
ALL_Ys=[]
TOTAL_FRAMES=[]
example_frames=[]
for data_index in range(len(the_paths)):
    
    test_path=the_paths[data_index]
    # Load the dataset
    with h5py.File(test_path, 'r') as f:
        edge_names = f['edge_names'] 
        edge_names=edge_names[...]    
        tracks=f['tracks']
        tracks=tracks[...][0]
        node_names=f['node_names']
        node_names=node_names[...]
        video_path=f['video_path']
        video_path=video_path[...]
    
    ##############################################
    #Load a representative frame of the corresponding video

    video_path_str = video_path.item()
    new_prefix = '/bucket/ReiterU/kostas/EYE_TRACKING_ANALYSIS_STUFF/'  # Replace this with your desired path

    # Find the index of "Desktop/"
    index = video_path_str.index('Desktop/') + len('Desktop/')

    # Construct the new path
    new_path = new_prefix + video_path_str[index:]
    video_path_str=new_path
    
    cap = cv2.VideoCapture(video_path_str)
    
    # Open the video file
    cap = cv2.VideoCapture(video_path_str)
    
    # Check if video opened successfully
    if not cap.isOpened():
        print("Error: Could not open video.")
    else:
        # Set the frame index if you want a specific frame
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        frame_index = 8  # Change this to the desired frame index
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
    
        # Read the frame
        ret, frame = cap.read()
    
        if ret:
            # Frame is loaded as a matrix (NumPy array)
            frame_matrix = frame  # This is the matrix you need
            print("Frame loaded successfully.")
        else:
            print("Error: Could not read the frame.")
    
    # Release the video capture object
    cap.release()
    
    
    video_base = os.path.basename(video_path_str)
    TOTAL_FRAMES.append(total_frames)
    temp_save_path=gen_save_path+video_base+'/plots'
    os.makedirs(temp_save_path,exist_ok=True)
    ####################################################
    
    
    mean_X=np.mean(tracks[0,:4,:],axis=0)
    mean_Y=np.mean(tracks[1,:4,:],axis=0)

    
    running_X=np.convolve(mean_X,np.ones(window_size)/window_size,mode='same')
    running_Y=np.convolve(mean_Y,np.ones(window_size)/window_size,mode='same')
    running_X=running_X[8:-8]
    running_Y=running_Y[8:-8]

    ALL_Xs.append(running_X)
    ALL_Ys.append(running_Y)
    
    indices = np.arange(running_X.shape[0])
    
    plt.figure(figsize=(20,15))
    plt.scatter(running_X,running_Y,c=indices,cmap='viridis')
    plt.xlabel('X pixels')
    plt.ylabel('Y pixels')
    colorbar=plt.colorbar()
    colorbar.set_label('Frame number')
    plt.savefig(temp_save_path+'/centroid_dist.png')
    plt.show()


    plt.figure(figsize=(20,15))
    plt.scatter(range(len(running_X)),running_X,label='centroid_X')
    plt.scatter(range(len(running_Y)),running_Y,label='centroid_Y')

    plt.xlabel('Frame number')
    plt.ylabel('position (pixels)')
    plt.legend()
    plt.savefig(temp_save_path+'/centroid_over_time.png')
    plt.show()




    frame=np.mean(frame_matrix,axis=2)
    example_frames.append(frame)
    plt.figure(figsize=(20,15))
    plt.imshow(frame,cmap='gray')
    plt.scatter(running_X,running_Y,c=indices,cmap='viridis')
    plt.xlabel('X pixels')
    plt.ylabel('Y pixels')
    colorbar=plt.colorbar()
    colorbar.set_label('Frame number')
    plt.savefig(temp_save_path+'/centroid_dist_over_frame.png')
    plt.show()


    distances = np.sqrt(np.diff(running_X)**2 + np.diff(running_Y)**2)
    DISTANCES.append(distances)

the_index = 2
running_X = ALL_Xs[the_index]
mean_X = np.nanmean(running_X)
running_Y = ALL_Ys[the_index]
mean_Y = np.nanmean(running_Y)
window_size = 170
indices = np.arange(running_X.shape[0])

# Flip the image vertically
img = example_frames[the_index]
flipped_img = np.flipud(img)
img_height = img.shape[0]

# Flip Y coordinates
flipped_Y = img_height - running_Y
flipped_mean_Y = img_height - mean_Y

# Plot
plt.figure(figsize=(3*cm,3*cm))
plt.imshow(flipped_img, cmap='gray', origin='upper')
sc = plt.scatter(running_X[::50], flipped_Y[::50], c=indices[::50], cmap='viridis', s=0.5)
plt.xlim([mean_X - window_size / 2, mean_X + window_size / 2])
plt.ylim([flipped_mean_Y - window_size / 2, flipped_mean_Y + window_size / 2])
plt.axis('off')

# Custom colorbar with 4 ticks
cbar = plt.colorbar(sc,pad=0.02,shrink=0.84)
cbar.set_ticks([fps*60*2,fps*60*4,fps*60*6])
cbar.ax.set_yticklabels([2,4,6])
cbar.set_label('time (min)')
plt.savefig(save_path + '/TOMO_IPSI_track.svg', format='svg', dpi=900, bbox_inches='tight', pad_inches=0)
plt.show()

camera_aspect_ratio=example_frames[the_index].shape[0]/example_frames[the_index].shape[1]
width=6*cm
height=width*camera_aspect_ratio
the_index = 2
plt.figure(figsize=(width,height))
plt.imshow(example_frames[the_index],cmap='gray')
plt.gca().invert_xaxis()
plt.axis('off')
plt.savefig(save_path+'/TOMO_IPSI_CAMERA_FRAME.svg',format='svg',dpi=900)
plt.show()

def normalize_by_neighbors(matrix, N):
    # Create an NxN filter (kernel) with ones
    kernel = np.ones((N, N))
    # Apply the convolution to sum the NxN neighbors
    normalized_matrix = convolve(matrix, kernel, mode='constant', cval=0)
    return normalized_matrix


# In[22]:


pr_mats=[]
for data_index in range(len(the_paths)):

    test_path=the_paths[data_index]
    # Load the dataset
    with h5py.File(test_path, 'r') as f:
        edge_names = f['edge_names'] 
        edge_names=edge_names[...]    
        tracks=f['tracks']
        tracks=tracks[...][0]
        node_names=f['node_names']
        node_names=node_names[...]
        video_path=f['video_path']
        video_path=video_path[...]
    
    ##############################################
    #Load a representative frame of the corresponding video

    video_path_str = video_path.item()
    new_prefix = '/bucket/ReiterU/kostas/EYE_TRACKING_ANALYSIS_STUFF/'  # Replace this with your desired path

    # Find the index of "Desktop/"
    index = video_path_str.index('Desktop/') + len('Desktop/')

    # Construct the new path
    new_path = new_prefix + video_path_str[index:]
    video_path_str=new_path    
    cap = cv2.VideoCapture(video_path_str)
    
    # Open the video file
    cap = cv2.VideoCapture(video_path_str)
    
    # Check if video opened successfully
    if not cap.isOpened():
        print("Error: Could not open video.")
    else:
        # Set the frame index if you want a specific frame
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        frame_index = 5000  # Change this to the desired frame index
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
    
        # Read the frame
        ret, frame = cap.read()
    
        if ret:
            # Frame is loaded as a matrix (NumPy array)
            frame_matrix = frame  # This is the matrix you need
            print("Frame loaded successfully.")
        else:
            print("Error: Could not read the frame.")
    
    # Release the video capture object
    cap.release()


    frame=np.mean(frame_matrix,axis=2)

    pr_mat=np.zeros_like(frame)
    Xs=ALL_Xs[data_index]
    Ys=ALL_Ys[data_index]
    for point in range(len(Xs)):
        if np.isnan(Xs[point])!=True:
            x=int(Xs[point])
            y=int(Ys[point])
            pr_mat[y][x]+=1
    pr_mat/=TOTAL_FRAMES[data_index]
    
# Now normalize pr_mat using a chosen NxN neighborhood (e.g., N=3)
    N = 10  # Adjust N as needed
    pr_mat_normalized = normalize_by_neighbors(pr_mat, N)
    pr_mats.append(pr_mat_normalized)
    dist_center=np.where(pr_mat_normalized==np.max(pr_mat_normalized))
    center_X=int(dist_center[0][0])
    center_Y=int(dist_center[1][0])
    width=150
    plt.imshow(frame[center_X-width:center_X+width,center_Y-width:center_Y+width],cmap='gray')
    plt.imshow(pr_mat_normalized[center_X-width:center_X+width,center_Y-width:center_Y+width],alpha=0.5)
    cbar=plt.colorbar(orientation='horizontal',pad=0.02,shrink=0.81)
    cbar.set_label('Pr (%)')
    plt.xticks([])
    plt.yticks([])
    plt.show()

the_index = 2
pr_mat_normalized=pr_mats[the_index]
frame=example_frames[the_index]
window_size = 170

# Flip the image vertically
img = example_frames[the_index]
flipped_img = np.flipud(img)
img_height = img.shape[0]

dist_center=np.where(pr_mat_normalized==np.max(pr_mat_normalized))
center_X=int(dist_center[0][0])
center_Y=int(dist_center[1][0])
width=int(window_size/2)
plt.figure(figsize=(3*cm,3*cm))
plt.imshow(frame[center_X-width:center_X+width,center_Y-width:center_Y+width],cmap='gray')
plt.imshow(pr_mat_normalized[center_X-width:center_X+width,center_Y-width:center_Y+width],alpha=0.5)
cbar=plt.colorbar(pad=0.02,shrink=0.84)
cbar.set_label('Pr (%)')
plt.axis('off')
plt.savefig(save_path + '/TOMO_IPSI_PR.svg', format='svg', dpi=900, bbox_inches='tight', pad_inches=0)
plt.show()

adjust_Xs=[]
adjust_Ys=[]
min_frames=int(fps*60*5)
for i in range(len(ALL_Xs)):
    adjust_X=ALL_Xs[i]
    adjust_X=adjust_X-np.nanmean(adjust_X)
    adjust_X=adjust_X/mm1s[i]
    adjust_Y=ALL_Ys[i]
    adjust_Y=adjust_Y-np.nanmean(adjust_Y)
    adjust_Y=adjust_Y/mm1s[i]

    plt.figure(figsize=(10,8))
    ax=plt.gca()
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    plt.plot(range(len(adjust_X)),adjust_X,label='Azimuth move')
    plt.plot(range(len(adjust_Y)),adjust_Y,label='Elevation move')
    plt.xticks(np.arange(0,len(adjust_X),min_frames),(np.arange(0,len(adjust_X),min_frames)/(fps*60)).astype(int))
    plt.xlabel('Time (min)')
    plt.ylabel('drift (mm)')
    plt.legend()
    plt.ylim([-0.5,0.5])
    plt.show()
    adjust_Xs.append(adjust_X)
    adjust_Ys.append(adjust_Y)
np.save('TOMO_IPSI_X.npy',adjust_Xs)
np.save('TOMO_IPSI_Y.npy',adjust_Ys)

adjust_X=adjust_Xs[the_index]
adjust_Y=adjust_Ys[the_index]

plt.figure(figsize=(2.7*cm,2.7*cm))
ax=plt.gca()
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
plt.plot(range(len(adjust_X[::60])),adjust_X[::60],label='Azimuthal drift')
plt.plot(range(len(adjust_Y[::60])),adjust_Y[::60],label='Elevational drift')
#plt.xticks(np.arange(0,len(adjust_X),min_frames),(np.arange(0,len(adjust_X),min_frames)/(fps*60)).astype(int))
#plt.xlabel('Time (min)')
#plt.ylabel('drift (mm)')
#plt.legend()
plt.ylim([-0.5,0.5])
plt.xlim([0,len(adjust_X[::60])])
plt.xticks([fps*60*2/60,fps*60*4/60,fps*60*6/60],[2,4,6])
ax.set_xticklabels([2,4,6],fontproperties=arial_font)
plt.yticks([-0.5,0,0.5])
ax.set_yticklabels([-0.5,0,0.5],fontproperties=arial_font)
plt.savefig(save_path + 'TOMO_IPSI_displacement.svg', format='svg', dpi=900)
plt.show()

the_index=2
adjust_X = np.array(adjust_Xs[the_index])
adjust_Y = np.array(adjust_Ys[the_index])

# Find first non-NaN index where both X and Y are valid
valid = ~np.isnan(adjust_X) & ~np.isnan(adjust_Y)
first_valid_idx = np.argmax(valid)  # first True

x0 = np.nanmean(adjust_X)
y0 = np.nanmean(adjust_Y)

# 2D displacement from that point
disp = np.sqrt((adjust_X - x0)**2 + (adjust_Y - y0)**2)

plt.figure(figsize=(2.5*cm, 2.5*cm))
ax = plt.gca()
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)

plt.plot(range(len(disp)), disp, linewidth=1,color='black')

plt.ylim([0,1])
plt.xticks([fps*60*2,fps*60*4,fps*60*6], [2, 4, 6])
ax.set_xticklabels([2, 4, 6], fontproperties=arial_font)
plt.yticks([ 0, 1.0])
ax.set_yticklabels([0,1], fontproperties=arial_font)

plt.savefig(save_path + 'TOMO_IPSI_displacement.svg', format='svg', dpi=600)
plt.show()

target_hz = 6
window = int(np.round(fps / target_hz))  # window in frames

# Exclude first dataset
adjust_Xs_sub = adjust_Xs[1:]
adjust_Ys_sub = adjust_Ys[1:]
n_animals = len(adjust_Xs_sub)

# Prepare data containers
disp_values = []
disp_animals = []

for i in range(n_animals):
    x = np.array(adjust_Xs_sub[i])
    y = np.array(adjust_Ys_sub[i])
    
    valid = ~np.isnan(x) & ~np.isnan(y)
    x = x[valid]
    y = y[valid]
    
    if len(x) < window + 1:
        print(f"Animal {i+2}: not enough valid data, skipping.")
        continue

    # Displacement from start (full time series)
    # Displacement from mean
    displacement = np.sqrt((x - np.nanmean(x))**2 + (y - np.nanmean(y))**2)

    disp_values.extend(displacement.tolist())
    disp_animals.extend([str(i + 1)] * len(displacement))

# Boxplot only
fig, ax1 = plt.subplots(figsize=(3.6/2.54, 3/2.54))  # width=3.6 cm, height=3 cm

df_disp = pd.DataFrame({
    'Animal': disp_animals,
    'Distance (mm)': disp_values
})

palette = sns.color_palette('Set2', n_colors=n_animals)

sns.boxplot(x='Animal', y='Distance (mm)', data=df_disp,
            ax=ax1, palette=palette, linewidth=0.5,showfliers=False,
            fliersize=1, width=0.6)  # optional: control outlier size & box width

ax1.set_ylabel('', fontproperties=arial_font)
ax1.set_xlabel('')
ax1.set_xticks(range(n_animals))
ax1.set_xticklabels([str(i + 1) for i in range(n_animals)], fontproperties=arial_font,fontsize=7)
ax1.set_yticklabels([])
ax1.set_yticks([0, 0.5, 1])
ax1.set_ylim([-0.1, 1])
ax1.grid(False)
ax1.spines['right'].set_visible(False)
ax1.spines['top'].set_visible(False)

plt.tight_layout(pad=0.05)
plt.savefig(save_path + 'CALCIUM_SUMM_SLEAP_VIOLIN_ONLY.svg', format='svg', dpi=600)
plt.show()

from skimage import exposure  # needed for exposure.rescale_intensity

the_index = 2
pr_mat_normalized = pr_mats[the_index]
frame = example_frames[the_index]
window_size = int(5*mm1s[the_index])

# --- Preprocessing ---
image = example_frames[the_index]
p5, p95 = np.percentile(image, (5, 99))
image_subtle = exposure.rescale_intensity(image, in_range=(p5, p95))
img = image_subtle

# --- Center of max probability ---
dist_center = np.where(pr_mat_normalized == np.max(pr_mat_normalized))
center_X = int(dist_center[0][0])
center_Y = int(dist_center[1][0])
width = int(window_size / 2)

# --- Crop image and heatmap ---
frame_crop = frame[center_X - width:center_X + width, center_Y - width:center_Y + width]
heatmap_crop = pr_mat_normalized[center_X - width:center_X + width, center_Y - width:center_Y + width]

# --- Plot ---
fig, ax = plt.subplots(figsize=(2.1*cm, 2.1*cm))

# Plot image
ax.imshow(frame_crop, origin='lower', cmap='gray')
# Overlay heatmap
ax.imshow(heatmap_crop, origin='lower', alpha=0.65)

# Remove axes
ax.axis('off')

# Save figure
plt.tight_layout(pad=0.05)
plt.savefig(save_path + '/TOMO_IPSI_PR.svg', format='svg', dpi=600)
plt.savefig(save_path + '/TOMO_IPSI_PR.pdf', format='pdf', dpi=600)

plt.show()
fig2, ax2 = plt.subplots(figsize=(2.1*cm, 2.1*cm))
ax2.imshow(frame_crop, origin='lower', cmap='gray')
ax2.axis('off')
plt.tight_layout(pad=0.05)
plt.savefig(save_path + '/TOMO_IPSI_GRAYSCALE.svg', format='svg', dpi=600)
plt.savefig(save_path + '/TOMO_IPSI_GRAYSCALE.pdf', format='pdf', dpi=600)
plt.show()

import matplotlib.patches as mpatches

# Create dummy lines to match the legend entries
az_patch = mpatches.Patch(color='C0', label='Azimuthal drift')
el_patch = mpatches.Patch(color='C1', label='Elevational drift')

# Create a figure just for the legend
fig_legend = plt.figure(figsize=(2/2.54, 1/2.54))  # Adjust size as needed
plt.legend(handles=[az_patch, el_patch], loc='center', frameon=False)
plt.axis('off')

# Save the legend as its own SVG
legend_path = save_path + '/TOMO_IPSI_displacement_legend.svg'
plt.savefig(legend_path, format='svg', dpi=900, bbox_inches='tight', pad_inches=0)
plt.close(fig_legend)

