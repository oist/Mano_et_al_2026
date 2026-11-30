import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from scipy import ndimage as ndi
from matplotlib.ticker import MaxNLocator
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import scipy.spatial.distance as dist
import scipy.cluster.hierarchy as sch
import cv2
from roifile import roiread

def get_ett3(signal, neuron_id, stim_rising_edges, angle_table, ori,  window, baseline_window, subsampling=1):
    """
    event trigered trace
    """
    rows = []
    time_range = np.arange(window[0], window[1], subsampling)
    baseline_time_range = np.arange(baseline_window[0], baseline_window[1], subsampling)
    angle_table_np = angle_table.to_records(index=True)

    matching_rows = angle_table_np[(angle_table_np["ori"] == ori)]
    for k, row in enumerate(matching_rows):
        t = stim_rising_edges[row.index]
        segment = signal[neuron_id, t + time_range]
        baseline_segment = signal[neuron_id, t + baseline_time_range]
        if np.all(np.isnan(baseline_segment)):
            z = np.full(segment.shape, np.nan)
        else:
            z = (segment - np.nanmean(baseline_segment)) / np.nanstd(baseline_segment)
        rows.append(pd.DataFrame({
            "ori": ori,
            "trial": k,
            "time": time_range,
            "y": z
        }))

    return pd.concat(rows, ignore_index=True)

def compute_qi(df_raw, neuron_id):
    df = df_raw[df_raw.index.get_level_values('trial') != 0]
    M = []
    oris = df.index.get_level_values("ori").unique()
    for o in oris:
        df_filtered = df.xs((o, neuron_id), level=["ori", "neuron"])
        mat = df_filtered.reset_index().pivot(index="trial", columns="time", values="y").to_numpy()
        M.append(mat)
    M = np.hstack(M)
    M = M[~np.all(np.isnan(M), axis=1)] # remove trials with NaN values
    a = np.var(np.nanmean(M, axis=0)) # variance of the trial-averaged response over time
    b = np.mean(np.nanvar(M, axis=1))
    qi = a / b
    nan_ratio = np.isnan(M).sum() / M.size
    v = np.percentile(np.nanvar(M, axis=0), 90)

    return qi, v, nan_ratio

def compute_qi2(m):
    a = np.var(np.nanmean(m, axis=0)) # variance of the trial-averaged response over time
    b = np.mean(np.nanvar(m, axis=1))
    qi = a / b
    nan_ratio = np.isnan(m).sum() / m.size
    v = np.percentile(np.nanvar(m, axis=0), 90)
    return qi, v, nan_ratio

def plot_response(df, neuron_id, stimulus_train, figsize=(6,2.5), vmin=-0.1, vmax=0.3, cmap_name="bone_r", figsavename=None):
    oris = df.index.get_level_values("ori").unique()
    time = df.index.get_level_values("time").unique()

    fig, axs = plt.subplots(3, len(oris), figsize=figsize, dpi=300, gridspec_kw={'height_ratios': [1, 1, 0.25]})
    for (k, o) in enumerate(oris):
        df_filtered = df.xs((neuron_id, o), level=["neuron", "ori"])
        mat = df_filtered.reset_index().pivot(index="trial", columns="time", values="y").to_numpy()
        axs[0][k].imshow(mat, vmin=vmin, vmax=vmax, cmap=cmap_name, aspect="auto", interpolation="nearest")
        if k == 0:
            axs[0][k].set_ylabel("Trials")
            axs[0][k].yaxis.set_major_locator(MaxNLocator(integer=True))
        else:
            axs[0][k].set_yticks([])
        axs[0][k].set_title(f"{o}")
        axs[0][k].set_xticks([])

        mean = np.nanmean(mat, axis=0)
        error = np.nanstd(mat, axis=0)
        mean = ndi.uniform_filter1d(mean, size=3)
        error = ndi.uniform_filter1d(error, size=3)
        axs[1][k].plot(time, mean, color="k", lw=1)
        axs[1][k].fill_between(time, mean-error, mean+error, color="k", alpha=0.2, linewidth=0, antialiased=True)
        axs[1][k].set_xticks([])
        if k == 0:
            axs[1][k].set_ylabel("activity (z)")
        else:
            axs[1][k].set_yticks([])
        axs[1][k].set_ylim([time[0], time[-1]])
        axs[1][k].set_ylim([vmin, vmax])
        for sp in ["top", "right", "bottom", "left"]:
            axs[1][k].spines[sp].set_visible(False)

        # show a stimulus train
        t2 = np.linspace(time[0], time[-1], stimulus_train.size) / 1000
        axs[2,k].plot(t2, stimulus_train, color="gray", lw=1)
        axs[2,k].set_ylabel("")
        axs[2,k].set_yticks([])
        axs[2,k].set_xlabel("time (s)")
        axs[2,k].set_xlim([t2[0], t2[-1]])
        axs[2,k].set_ylim([-0.25, 1.25])
        for sp in ["top", "right", "bottom", "left"]:
            axs[2,k].spines[sp].set_visible(False)

    plt.tight_layout()
    if figsavename is not None:
        plt.savefig(figsavename, bbox_inches='tight')
    plt.show()

def plot_response2(df, neuron_id, stimulus_train, vmin=-0.05, vmax=0.25, cmap_name="bwr", figsize=(6,2.5), figsavename=None, show_plot=True):
    oris = df.index.get_level_values("ori").unique()
    M = []
    for (k, o) in enumerate(oris):
        df_filtered = df.xs((neuron_id, o), level=["neuron", "ori"])
        mat = df_filtered.reset_index().pivot(index="trial", columns="time", values="y").to_numpy()
        if k == len(oris) - 1:
            mat = mat[:, int(0/50):int(12000/50)]
        else:
            mat = mat[:, int(0/50):int(8000/50)]
        M.append(mat)
    M = np.hstack(M)

    fig = plt.figure(figsize=figsize, dpi=300)
    gs = gridspec.GridSpec(4, 1, height_ratios=[0.5, 0.8, 0.2, 0.2])

    ax = fig.add_subplot(gs[0, 0])
    ax.imshow(M, vmin=vmin, vmax=vmax, cmap=cmap_name, aspect="auto", interpolation="nearest")
    #ax.set_ylabel("Trials")
    ax.set_xticks([])
    ax.set_yticks([])

    t = np.arange(M.shape[1])
    mean = np.nanmean(M, axis=0)
    error = np.nanstd(M, axis=0)
    mean = ndi.uniform_filter1d(mean, size=3)
    error = ndi.uniform_filter1d(error, size=3)
    ax = fig.add_subplot(gs[1, 0])
    ax.plot(t, mean, color="k", lw=1)
    ax.fill_between(t, mean-error, mean+error, color="k", alpha=0.2, linewidth=0, antialiased=True)
    # ax.set_ylabel("Activity")
    ax.set_ylim([vmin, vmax])
    ax.set_xlim([t[0], t[-1]])
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ["top", "right", "bottom", "left"]:
        ax.spines[sp].set_visible(False)

    ax = fig.add_subplot(gs[2, 0])
    t2 = np.linspace(t[0], t[-1], stimulus_train.size)
    ax.plot(t2, stimulus_train, color="gray", lw=1)
    ax.set_xlim(t[0], t[-1])
    ax.set_ylim(-0.25, 1.25)
    ax.axis("off")

    # show arrows
    t = np.arange(stimulus_train.size)
    ax = fig.add_subplot(gs[3, 0])
    bbox = ax.get_position()
    fig_width, fig_height = fig.get_size_inches()
    display_aspect = (bbox.width * fig_width) / (bbox.height * fig_height)
    for (k, o) in enumerate(oris):
        offset = 6000 + k * 8000
        dx, dy = (-1) * 0.25 * t.size / display_aspect * np.cos(np.deg2rad(o)), 0.5 * np.sin(np.deg2rad(o))
        # ax.arrow(offset - dx, -dy, 2*dx, 2*dy, fc='k', ec='k', shape="full", lw=1.0)
        x0, y0 = offset - dx, -dy      # start point
        x1, y1 = offset + dx,  dy      # end point
        ax.plot([x0, x1], [y0, y1], color='k', lw=1.0, solid_capstyle="round")
    ax.set_xlim([t[0], t[-1]])
    ax.set_ylim([-1,1])
    ax.axis("off")

    plt.show()

def plot_response2_2(df, neuron_id, stimulus_train, vmin1=-1, vmin2=-1, vmax1=1, vmax2=1,
                     cmap_name="bone_r", figsize=(6,2.5), figsavename=None, show_plot=True):
    oris = df.index.get_level_values("ori").unique()
    M = []
    for (k, o) in enumerate(oris):
        df_filtered = df.xs((neuron_id, o), level=["neuron", "ori"])
        mat = df_filtered.reset_index().pivot(index="trial", columns="time", values="y").to_numpy()
        if k == len(oris) - 1:
            mat = mat[:, int(0/50):int(12000/50)]
        else:
            mat = mat[:, int(0/50):int(8000/50)]
        M.append(mat)
    M = np.hstack(M)

    fig = plt.figure(figsize=figsize, dpi=300)
    gs = gridspec.GridSpec(4, 1, height_ratios=[0.5, 0.8, 0.2, 0.2])

    ax = fig.add_subplot(gs[0, 0])
    ax.imshow(M, vmin=vmin1, vmax=vmax1, cmap=cmap_name, aspect="auto", interpolation="nearest")
    #ax.set_ylabel("Trials")
    ax.set_xticks([])
    ax.set_yticks([])

    t = np.arange(M.shape[1])
    mean = np.nanmean(M, axis=0)
    error = np.nanstd(M, axis=0)
    mean = ndi.uniform_filter1d(mean, size=3)
    error = ndi.uniform_filter1d(error, size=3)
    ax = fig.add_subplot(gs[1, 0])
    ax.plot(t, mean, color="k", lw=1)
    ax.fill_between(t, mean-error, mean+error, color="k", alpha=0.2, linewidth=0, antialiased=True)
    # ax.set_ylabel("Activity")
    ax.set_ylim([vmin2, vmax2])
    ax.set_xlim([t[0], t[-1]])
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ["top", "right", "bottom", "left"]:
        ax.spines[sp].set_visible(False)

    ax = fig.add_subplot(gs[2, 0])
    t2 = np.linspace(t[0], t[-1], stimulus_train.size)
    ax.plot(t2, stimulus_train, color="gray", lw=1)
    ax.set_xlim(t[0], t[-1])
    ax.set_ylim(-0.25, 1.25)
    ax.axis("off")

    # show arrows
    t = np.arange(stimulus_train.size)
    ax = fig.add_subplot(gs[3, 0])
    bbox = ax.get_position()
    fig_width, fig_height = fig.get_size_inches()
    display_aspect = (bbox.width * fig_width) / (bbox.height * fig_height)
    for (k, o) in enumerate(oris):
        offset = 6000 + k * 8000
        dx, dy = (-1) * 0.25 * t.size / display_aspect * np.cos(np.deg2rad(o)), 0.5 * np.sin(np.deg2rad(o))
        # ax.arrow(offset - dx, -dy, 2*dx, 2*dy, fc='k', ec='k', shape="full", lw=1.0)
        x0, y0 = offset - dx, -dy      # start point
        x1, y1 = offset + dx,  dy      # end point
        ax.plot([x0, x1], [y0, y1], color='k', lw=1.0, solid_capstyle="round")
    ax.set_xlim([t[0], t[-1]])
    ax.set_ylim([-1,1])
    ax.axis("off")

    if figsavename:
        plt.savefig(figsavename, bbox_inches='tight')
        print(f"Figure saved as {figsavename}")
    plt.show()

def plot_clustering(df, cluster_cmap, stimulus_train, oris, vmin=0, vmax=1, colormap_name="bone_r",
                    dt=0.05, figsize=(5,5), figsavename=None):

    def _configure_axis(ax, label, yticks, ylim):
        ax.set_ylabel(label, labelpad=-10)
        ax.set_yticks(yticks)
        ax.tick_params(axis='y', pad=2)
        ax.set_ylim(ylim)
        ax.set_xticks([])
        for sp in ["top", "right", "bottom"]:
            ax.spines[sp].set_visible(False)

    df_sorted = df.sort_values(by='cluster')
    data = df_sorted.filter(regex="^time_").to_numpy()
    cluster_ids = df_sorted["cluster"]

    fig = plt.figure(figsize=figsize, dpi=300)
    gs = fig.add_gridspec(4, 3, width_ratios=[0.02, 1, 0.03], height_ratios=[0.04, 0.04, 1, 0.04], wspace=0.05, hspace=0.05)

    # Cluster Color Annotations
    ax = fig.add_subplot(gs[2, 2])
    for k, i in enumerate(cluster_ids):
        ax.add_patch(mpatches.Rectangle((0, data.shape[0] - k - 1), 1, 1, color=cluster_cmap[i]))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, data.shape[0])
    ax.axis('off')

    # Plot Heatmaps
    ax = fig.add_subplot(gs[2, 1])
    ax.imshow(data, cmap=colormap_name, vmin=vmin, vmax=vmax, aspect='auto', interpolation="nearest")
    ax.axis("off")
    
    # plot stimulus train
    t = np.arange(stimulus_train.size)
    ax = fig.add_subplot(gs[1, 1])
    ax.plot(t, stimulus_train, color="gray", lw=0.75)
    ax.set_xlim([t[0], t[-1]])
    ax.set_ylim([-0.25, 1.25])
    ax.axis("off")

    # show arrows
    ax = fig.add_subplot(gs[0, 1])
    bbox = ax.get_position()
    fig_width, fig_height = fig.get_size_inches()
    display_aspect = (bbox.width * fig_width) / (bbox.height * fig_height)
    for (k, o) in enumerate(oris):
        offset = 6000 + k * 8000
        dx, dy = (-1) * 0.25 * t.size / display_aspect * np.cos(np.deg2rad(o)), 0.5 * np.sin(np.deg2rad(o))
        # ax.arrow(offset - dx, -dy, 2*dx, 2*dy, fc='k', ec='k', shape="full", lw=1.0)
        x0, y0 = offset - dx, -dy      # start point
        x1, y1 = offset + dx,  dy      # end point
        ax.plot([x0, x1], [y0, y1], color='k', lw=1.0, solid_capstyle="round")
    ax.set_xlim([t[0], t[-1]])
    ax.set_ylim([-1,1])
    ax.axis("off")

    # Draw the scale bar
    ax = fig.add_subplot(gs[3, 1])
    ax.plot([t[-5000], t[-1]], [-0.5,-0.5], color='black', lw=2)
    ax.text(t[-2500], 0.8, '5 sec', color='black', ha='center', va='center', rotation=0)
    ax.set_xlim(t[0], t[-1])
    ax.set_ylim(-1, 1)
    ax.axis("off")

    ax = fig.add_subplot(gs[2, 0])
    _configure_axis(ax, "Neurons", [0, data.shape[0]], [data.shape[0], 0])

    if figsavename:
        plt.savefig(figsavename, bbox_inches='tight')
        print(f"Figure saved as {figsavename}")
    plt.show()

def plot_cluster_average(df, cluster_cmap, stimulus_train, oris, ymin=0, ymax=1, figsize=(5,5), figsavename=None):
    def _plot_stimulus_train(axis, t, y):
        axis.plot(t, y, color="gray", lw=0.75)
        axis.set_xlim([t[0], t[-1]])
        axis.set_ylim([-0.25, 1.25])
        axis.axis("off")

    def _configure_axis(ax, label, yticks, ylim, labelpad=0, aspect=10):
        ax.set_aspect(aspect)
        ax.yaxis.set_label_position("right")
        ax.yaxis.tick_right()
        ax.set_ylabel(label, labelpad=labelpad)
        ax.set_yticks(yticks)
        ax.set_ylim(ylim)
        ax.set_xticks([])
        ax.spines['top'].set_visible(False)
        ax.spines['bottom'].set_visible(False)
        ax.spines['left'].set_visible(False)

    time_cols = [col for col in df.columns if col.startswith("time_")]
    means = df.groupby('cluster')[time_cols].mean()
    num_clusters = means.shape[0]
    t = np.arange(int(means.shape[1]))

    fig = plt.figure(figsize=figsize, dpi=300)
    gs = fig.add_gridspec(num_clusters+3, 2,
                          width_ratios=[1, 0.05],
                          height_ratios=[0.4, 0.3] + [1,] * num_clusters + [0.3],
                          wspace=0.05, hspace=0.1)

    # Draw dendrogram
    D = dist.pdist(means, metric="cosine")
    Z = sch.linkage(D, method="complete")
    ax = fig.add_subplot(gs[2:num_clusters+2,1])
    with plt.rc_context({'lines.linewidth': 0.5}):
        sch.dendrogram(Z, orientation='left', ax=ax, no_labels=True, color_threshold=0, above_threshold_color='gray')
    ax.set_xticks([])
    ax.set_yticks([])
    ax.invert_yaxis()
    ax.invert_xaxis()
    for sp in ["top", "right", "bottom", "left"]:
        ax.spines[sp].set_visible(False)

    for (k, c) in enumerate(sorted(df["cluster"].unique())):
        ax = fig.add_subplot(gs[k+2, 0])
        y = means.loc[c]
        ax.plot(t, y, color="k", zorder=11, linewidth=1)
        ax.fill_between(t, ymin, y, color=cluster_cmap[c], zorder=10, alpha=0.8, linewidth=0, antialiased=True)
        ax.vlines(np.arange(80, 2640, 160), ymin, ymax, colors="lightgray", linestyles="dashed", lw=0.5)
        ax.set_xlim([t[0], t[-1]])
        ax.set_ylim([ymin, ymax])
        ax.axis("off")

    # show arrows
    t = np.arange(stimulus_train.size)
    ax = fig.add_subplot(gs[0, 0])
    bbox = ax.get_position()
    fig_width, fig_height = fig.get_size_inches()
    display_aspect = (bbox.width * fig_width) / (bbox.height * fig_height)
    for (k, o) in enumerate(oris):
        offset = 6000 + k * 8000
        dx, dy = (-1) * 0.25 * t.size / display_aspect * np.cos(np.deg2rad(o)), 0.5 * np.sin(np.deg2rad(o))
        # ax.arrow(offset - dx, -dy, 2*dx, 2*dy, fc='k', ec='k', shape="full", lw=1.0)
        x0, y0 = offset - dx, -dy      # start point
        x1, y1 = offset + dx,  dy      # end point
        ax.plot([x0, x1], [y0, y1], color='k', lw=1.0, solid_capstyle="round")
    ax.set_xlim([t[0], t[-1]])
    ax.set_ylim([-1,1])
    ax.axis("off")

    t = np.arange(stimulus_train.size)
    ax = fig.add_subplot(gs[1, 0])
    ax.plot(t, stimulus_train, color="gray", lw=0.75)
    ax.set_xlim([t[0], t[-1]])
    ax.set_ylim([-0.25, 1.25])
    ax.axis("off")

    # Draw the scale bar
    ax = fig.add_subplot(gs[num_clusters+2, 0])
    ax.plot([t[-5000], t[-1]], [-0.5,-0.5], color='black', lw=2)
    ax.text(t[-2500], 0.8, '5 sec', color='black', ha='center', va='center', rotation=0)
    ax.set_xlim(t[0], t[-1])
    ax.set_ylim(-1, 1)
    ax.axis("off")

    if figsavename:
        plt.savefig(figsavename, bbox_inches='tight')
        print(f"Figure saved as {figsavename}")
    plt.show()

def show_spatial_distribution(template_file, roifile, df, cluster_color_lut, vmin=None, vmax=None, figsize=(1.5, 1.5), figsavename=None):
    template = cv2.imread(template_file, -1)
    rois = roiread(roifile)
    rois = sorted(rois, key=lambda x: x.name)
    contours = [r.subpixel_coordinates.astype("int") for r in rois]
    coms = [r.subpixel_coordinates.mean(axis=0) for r in rois]

    img = template.copy().astype("float")
    if vmin is None:
        vmin = np.percentile(img, 1)
    if vmax is None:
        vmax = np.percentile(img, 99)
    img = 255 * (img - vmin) / (vmax - vmin)
    img = np.clip(img, 0, 255).astype("uint8")
    img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)

    sub_df = df.copy()
    for (i, r) in sub_df.iterrows():
        cluster = r["cluster"]
        if cluster > 0:
            c = cluster_color_lut[cluster]
            c = [int(255 * v) for v in c]
            cv2.drawContours(img, contours, contourIdx=r["neuron"], color=c, thickness=-1, lineType=cv2.LINE_AA)

    fig, ax = plt.subplots(figsize=figsize, dpi=300)
    ax.axis("off")
    ax.imshow(img)
    plt.tight_layout()
    if figsavename:
        plt.savefig(figsavename, bbox_inches='tight')
    plt.show()
