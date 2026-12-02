import argparse
from typing import Callable, List, Tuple

import cv2
import matplotlib.pyplot as plt
import numpy as np
import scipy.io
import utils
from mpl_toolkits.axes_grid1 import make_axes_locatable
from skimage.util import random_noise

try:
    import solutions as programming
except ImportError:
    import programming

left_img_name = "face-left.png"
right_img_name = "face-right.png"
left_mask_name = "face-left-mask.png"


def runHW(fns: List[Tuple[str, Callable]]):
    """
    runHW is the "main" interface that lets you execute all the
    walkthroughs and challenges in this homework. It lists a set of
    functions corresponding to the problems that need to be solved.

    This file also serves as specifications for the functions
    you are asked to implement. In some cases, your submissions will be
    autograded.  Thus, it is critical that you adhere to all the specified
    function signatures.

    Before your submssion, make sure you can run all functions without any
    error.

    Usage:
    python runHW -h                               : show help and list all the registered functions
    python runHW --run_fn honesty                 : execute a specific function
    python runHW --run_fn honesty walkthrough1    : execute a set of specific functions
    python runHW --run_all                        : execute all the registered functions
    """
    np.set_printoptions(precision=4, suppress=True)

    for fn_name, fn_callable in fns:
        utils.print_banner(fn_name)
        fn_callable()
        utils.print_banner()
        print()


# --------------------------------------------------------------------------
# Challenge 1: Uncalibrated Stereo
# --------------------------------------------------------------------------
def challenge1a():
    # Load calibration points
    D = scipy.io.loadmat(utils.get_data_path("point_correspondences.mat"))
    X_world = D["X_world"]  # type:np.ndarray
    uv = D["uv"]  # type:np.ndarray

    # Estimate projection matrix
    P = programming.estimate_P(uv, X_world)
    reproj_error = programming.reprojection_error(uv, X_world, P)

    print("Reprojection Error: %.2fpx" % reproj_error)
    print()

    # Extract the intrinsics
    K = utils.extract_intrinsics(P)
    print("Intrinsics: ")
    print(K)

    np.save(utils.get_result_path("K"), K)


def challenge1b():
    # Load intrinsics from above
    K = np.load(utils.get_result_path("K.npy"))  # type:np.ndarray

    img_left = utils.imread(utils.get_data_path(left_img_name), rgb=True)
    img_right = utils.imread(utils.get_data_path(right_img_name), rgb=True)

    uv1, uv2 = utils.sift_matches(img_left, img_right)

    F, inlier_idx, residual = programming.estimate_F_RANSAC(uv1, uv2)
    print("Mean error on inliers: %.2fpx" % residual[inlier_idx].mean())
    print("Number of inliers: %d" % len(inlier_idx))

    E = programming.estimate_E(F, K)
    R, t = utils.extract_RT(E, K, uv1[inlier_idx, :], uv2[inlier_idx, :])

    np.savez(
        utils.get_result_path("challenge1b"),
        F=F,
        E=E,
        R=R,
        t=t,
        inlier_idx=inlier_idx,
        uv1=uv1,
        uv2=uv2,
    )

    ## Interactively test the fundamental matrix
    img_left = (img_left.astype(np.float32) / 255) ** (1 / 2.2)
    img_right = (img_right.astype(np.float32) / 255) ** (1 / 2.2)
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(12, 6))
    fig.suptitle("Press q to Exit")

    ax0.imshow(img_left)
    ax0.set_title("Click a point here...")
    ax0.axis("off")

    ax1.imshow(img_right)
    ax1.set_title("...check the epiline")
    ax1.axis("off")

    def button_handler(event):
        ax0.clear()
        ax0.imshow(img_left)
        ax0.set_title("Click a point here...")
        ax0.axis("off")

        ax1.clear()
        ax1.imshow(img_right)
        ax1.set_title("...check the epiline")
        ax1.axis("off")

        x, y = event.xdata, event.ydata
        ax0.plot(x, y, "ro", ms=4)
        line = programming.point_to_epiline(np.array([[x, y]]), F).squeeze()
        utils.draw_line(ax1, line, img_right.shape)
        ax1.set_xlim([0, img_right.shape[1]])
        ax1.set_ylim([img_right.shape[0], 0])

        fig.canvas.draw()
        fig.canvas.flush_events()

    fig.canvas.mpl_connect("button_press_event", button_handler)
    fig.tight_layout()
    plt.show()


def challenge1c():
    """
    Compute dense point correspondences using template matching.
    """
    Z_MIN = 5.5  # Minimum depth
    Z_MAX = 9  # Maximum depth

    img_left = utils.imread(
        utils.get_data_path(left_img_name), normalize=True, rgb=True
    )
    img_right = utils.imread(
        utils.get_data_path(right_img_name), normalize=True, rgb=True
    )
    mask = utils.imread(utils.get_data_path(left_mask_name), cv2.IMREAD_GRAYSCALE) > 128

    # Convert to gray scale
    img_left_gray = cv2.cvtColor(img_left, cv2.COLOR_RGB2GRAY)
    img_right_gray = cv2.cvtColor(img_right, cv2.COLOR_RGB2GRAY)

    D = np.load(utils.get_result_path("challenge1b.npz"))
    F = D["F"]  # type:np.ndarray

    pts_in_img_right = None

    # Uncomment to load dense point correspondences
    # D = np.load(utils.get_result_path("challenge1c.npz"))
    # pts_in_img_right = D["pts_in_img_right"]

    if pts_in_img_right is None:
        pts_in_img_right = programming.dense_point_correspondences(
            img_left_gray, img_right_gray, F, programming.window_size, mask
        )

    # Load intrinsics
    K = np.load(utils.get_result_path("K.npy"))  # type:np.ndarray

    # Load pose
    pose = np.load(utils.get_result_path("challenge1b.npz"))
    R, t = pose["R"], pose["t"]

    # Compute depth
    X_world, _, _ = utils.triangulate_point_cloud(
        img_left=img_left, pts_in_img_right=pts_in_img_right, K=K, R=R, t=t
    )
    depth = X_world[2, :].reshape(img_left.shape[:2])
    valid_depth_mask = mask & (depth >= Z_MIN) & (depth <= Z_MAX) & np.isfinite(depth)

    # Filter out values beyond max disparity
    depth[~valid_depth_mask] = np.nan

    # Set up visualization
    depth = utils.interpolate_2d(depth, method="linear", target="invalid")
    depth_vis = plt.cm.turbo(
        (depth - np.nanmin(depth)) / (np.nanmax(depth) - np.nanmin(depth))
    )[
        ..., :3
    ]  # ignore alpha channel
    img_left_vis = utils.gamma_correction(img_left, 3.0, 1.0)

    # Plot
    fig = plt.figure()
    ax = fig.gca()
    im = ax.imshow(depth, cmap="turbo")
    ax.imshow(depth_vis * 0.5 + img_left_vis * 0.5)
    ax.axis("off")
    divider = make_axes_locatable(ax)
    cax = divider.append_axes("right", size="5%", pad=0.05)
    cbar = plt.colorbar(im, cax=cax)
    cbar.set_label("Depth [m]", rotation=270, labelpad=15)
    fig.suptitle("Depth Map (Linearly Interpolated)")
    fig.tight_layout()
    fig.savefig(
        utils.get_result_path(f"challenge1c.png"),
        dpi=192,
    )
    plt.show()

    depth[~valid_depth_mask] = np.nan
    np.savez(utils.get_result_path("challenge1c"), depth=depth)


def show_pointclouds(
    pointclouds: List[np.ndarray],
    colors: List[np.ndarray],
    titles: List[str],
    saveas: str,
    init_view={"elev": 0, "azim": 0, "roll": 0},
    ax_equal: bool = True,
):
    fig = plt.figure(figsize=(12, 8))

    ax0 = None
    for i, (pcd, color, title) in enumerate(zip(pointclouds, colors, titles)):
        ax = fig.add_subplot(1, len(pointclouds), i + 1, projection="3d")
        ax.scatter(*pcd.T, s=2, c=color)
        ax.axis("off")
        if ax_equal:
            ax.axis("equal")
        ax.view_init(**init_view, vertical_axis="z")
        ax.set_title(title, fontsize=10)
        if ax0 is None:
            ax0 = ax
        else:
            plt.setp(ax, xlim=ax0.get_xlim(), ylim=ax0.get_ylim(), zlim=ax0.get_zlim())

    fig.tight_layout()
    fig.savefig(
        utils.get_result_path(f"{saveas}.png"),
        dpi=192,
    )
    plt.show()


def pointcloud1():
    img_left = utils.imread(
        utils.get_data_path(left_img_name), normalize=True, rgb=True
    )
    img_left = utils.gamma_correction(img_left, 3.0, 1.0)
    mask = utils.imread(utils.get_data_path(left_mask_name), cv2.IMREAD_GRAYSCALE) > 128
    K = np.load(utils.get_result_path("K.npy"))  # type:np.ndarray
    D = np.load(utils.get_result_path("challenge1c.npz"))
    depth = D["depth"]
    valid_depth_mask = mask & np.isfinite(depth)

    pcd, color = utils.depthmap_to_pointcloud(
        depth, K=K, color=img_left, mask=valid_depth_mask
    )

    show_pointclouds(
        pointclouds=[pcd],
        colors=[color],
        titles=[
            "Pointcloud",
        ],
        saveas="pointcloud1",
        init_view={"elev": -62, "azim": -88, "roll": 0},
    )


def challenge2a(
    DIAMETER,
    SIGMA_S,
    SIGMA_B,
):
    """
    Apply bilateral filtering to an RGB image.
    """

    # Load image data
    img = utils.imread(
        utils.get_data_path("blocks-img.png"),
        normalize=True,
        rgb=True,
        flag=cv2.IMREAD_GRAYSCALE,
    )
    img = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    img = random_noise(img, mode="poisson")

    # RGB display images
    print(
        f"running bilateral filter on grayscale image with (diameter={DIAMETER}, sigma_s={SIGMA_S}, sigma_b={SIGMA_B}))"
    )
    img_filtered = programming.bilateral_filter(
        img.astype(np.float32),
        diameter=DIAMETER,
        sigma_b=SIGMA_B,
        sigma_s=SIGMA_S,
    )
    img_blurred = cv2.GaussianBlur(
        img,
        (DIAMETER, DIAMETER),
        SIGMA_S,
    )
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(12, 5))
    ax1.imshow(img, cmap="gray", vmin=0, vmax=1)
    ax2.imshow(img_filtered, cmap="gray", vmin=0, vmax=1)
    ax3.imshow(img_blurred, cmap="gray", vmin=0, vmax=1)
    ax1.set_title("Noisy Image", fontsize=10)
    ax2.set_title(
        f"Bilateral Filter\n(diameter={DIAMETER}, sigma_s={SIGMA_S}, sigma_b={SIGMA_B})",
        fontsize=10,
    )
    ax3.set_title(
        f"Gaussian Filter\n(diameter={DIAMETER}, sigma_s={SIGMA_S})",
        fontsize=10,
    )
    ax1.axis("off")
    ax2.axis("off")
    ax3.axis("off")
    fig.tight_layout()
    fig.savefig(
        utils.get_result_path(f"challenge2a.png"),
        dpi=192,
    )
    plt.show()


def challenge2b(
    DIAMETER,
    SIGMA_S,
    SIGMA_B,
    verbose=False,
    savefile="challenge2b",
):
    """
    Apply bilateral filtering to a depth map.
    """

    Z_MIN = 0.25  # Minimum depth
    Z_MAX = 0.4  # Maximum depth

    # Load image data
    depth = np.load(utils.get_data_path("blocks-depth.npy"))
    depth_gt = np.load(utils.get_data_path("blocks-depth-gt.npy"))

    # Filter
    print(
        f"running bilateral filter on depth map with (diameter={DIAMETER}, sigma_s={SIGMA_S}, sigma_b={SIGMA_B}))"
    )
    depth_filtered = programming.bilateral_filter(
        depth,
        diameter=DIAMETER,
        sigma_s=SIGMA_S,
        sigma_b=SIGMA_B,
    )
    depth_blurred = cv2.GaussianBlur(
        depth,
        (DIAMETER, DIAMETER),
        SIGMA_S,
    )

    # Compute errors
    if verbose:
        filtered_error = np.abs(depth_filtered - depth_gt)
        blurred_error = np.abs(depth_blurred - depth_gt)
        filtered_error_mae = filtered_error.mean()
        blurred_error_mae = blurred_error.mean()
        MIN_ERROR = np.nanmin((filtered_error, blurred_error))
        MAX_ERROR = np.nanmax((filtered_error, blurred_error))
        print(f"Bilateral filter depth MAE [m]: {filtered_error_mae:0.2E}")
        print(f"Gaussian filter depth MAE [m]: {blurred_error_mae:0.2E}")

    # Plotting
    img = utils.imread(
        utils.get_data_path("blocks-img.png"),
        normalize=True,
        rgb=True,
    )

    layout = [
        ["img", "img", "img"],
        ["noisy", "filtered", "blurred"],
    ]
    if verbose:
        layout.append(["clean", "filtered_error", "blurred_error"])
    fig, axes = plt.subplot_mosaic(
        layout,
        layout="tight",
        figsize=(14, 6),
    )

    axes["img"].imshow(img)
    im2 = axes["noisy"].imshow(depth, cmap="turbo", vmin=Z_MIN, vmax=Z_MAX)
    im3 = axes["filtered"].imshow(depth_filtered, cmap="turbo", vmin=Z_MIN, vmax=Z_MAX)
    im4 = axes["blurred"].imshow(depth_blurred, cmap="turbo", vmin=Z_MIN, vmax=Z_MAX)
    if verbose:
        im5 = axes["clean"].imshow(depth_gt, cmap="turbo", vmin=Z_MIN, vmax=Z_MAX)
        im6 = axes["filtered_error"].imshow(
            filtered_error, cmap="turbo", vmin=MIN_ERROR, vmax=MAX_ERROR
        )
        im7 = axes["blurred_error"].imshow(
            blurred_error, cmap="turbo", vmin=MIN_ERROR, vmax=MAX_ERROR
        )

    divider2 = make_axes_locatable(axes["noisy"])
    divider3 = make_axes_locatable(axes["filtered"])
    divider4 = make_axes_locatable(axes["blurred"])
    if verbose:
        divider5 = make_axes_locatable(axes["clean"])
        divider6 = make_axes_locatable(axes["filtered_error"])
        divider7 = make_axes_locatable(axes["blurred_error"])

    cax2 = divider2.append_axes("right", size="5%", pad=0.05)
    cax3 = divider3.append_axes("right", size="5%", pad=0.05)
    cax4 = divider4.append_axes("right", size="5%", pad=0.05)
    if verbose:
        cax5 = divider5.append_axes("right", size="5%", pad=0.05)
        cax6 = divider6.append_axes("right", size="5%", pad=0.05)
        cax7 = divider7.append_axes("right", size="5%", pad=0.05)

    cbar2 = plt.colorbar(im2, cax=cax2)
    cbar3 = plt.colorbar(im3, cax=cax3)
    cbar4 = plt.colorbar(im4, cax=cax4)
    if verbose:
        cbar5 = plt.colorbar(im5, cax=cax5)
        cbar6 = plt.colorbar(im6, cax=cax6)
        cbar7 = plt.colorbar(im7, cax=cax7)

    cbar2.set_label("Depth [m]", rotation=270, labelpad=15)
    cbar3.set_label("Depth [m]", rotation=270, labelpad=15)
    cbar4.set_label("Depth [m]", rotation=270, labelpad=15)
    if verbose:
        cbar5.set_label("Depth [m]", rotation=270, labelpad=15)
        cbar6.set_label("Abs. Error [m]", rotation=270, labelpad=15)
        cbar7.set_label("Abs. Error [m]", rotation=270, labelpad=15)

    axes["img"].set_title("Image", fontsize=10)
    axes["noisy"].set_title("Noisy Depth", fontsize=10)
    axes["filtered"].set_title(
        f"Bilateral Filter\n(diameter={DIAMETER}, sigma_s={SIGMA_S}, sigma_b={SIGMA_B})",
        fontsize=10,
    )
    axes["blurred"].set_title(
        f"Gaussian Filter\n(diameter={DIAMETER}, sigma_s={SIGMA_S})",
        fontsize=10,
    )
    if verbose:
        axes["clean"].set_title("Clean Depth", fontsize=10)
        axes["filtered_error"].set_title(
            f"Bilateral Filter Error\n(MAE={filtered_error_mae:0.2E})",
            fontsize=10,
        )
        axes["blurred_error"].set_title(
            f"Gaussian Filter Error\n(MAE={blurred_error_mae:0.2E})",
            fontsize=10,
        )

    axes["img"].axis("off")
    axes["noisy"].axis("off")
    axes["filtered"].axis("off")
    axes["blurred"].axis("off")
    if verbose:
        axes["clean"].axis("off")
        axes["filtered_error"].axis("off")
        axes["blurred_error"].axis("off")

    fig.tight_layout()
    fig.savefig(
        utils.get_result_path(f"{savefile}.png"),
        dpi=192,
    )
    plt.show()

    # Output data
    np.savez(
        utils.get_result_path(savefile),
        depth=depth,
        depth_filtered=depth_filtered,
        depth_blurred=depth_blurred,
    )


def pointcloud2(DIAMETER, SIGMA_S, SIGMA_B):
    DOWNSAMPLING = 2

    img = utils.imread(
        utils.get_data_path("blocks-img.png"),
        normalize=True,
        rgb=True,
    )
    K = np.load(utils.get_data_path("blocks-K.npy"))  # type:np.ndarray
    D = np.load(utils.get_result_path("challenge2b.npz"))
    depth = D["depth"]
    depth_filtered = D["depth_filtered"]
    depth_blurred = D["depth_blurred"]

    mask = np.zeros_like(depth, dtype=bool)
    mask[::DOWNSAMPLING, ::DOWNSAMPLING] = 1

    pcd, color = utils.depthmap_to_pointcloud(
        depth, K=K, color=img, mask=mask, depth_along="axis"
    )
    pcd_filtered, color_filtered = utils.depthmap_to_pointcloud(
        depth_filtered, K=K, color=img, mask=mask, depth_along="axis"
    )
    pcd_blurred, color_blurred = utils.depthmap_to_pointcloud(
        depth_blurred, K=K, color=img, mask=mask, depth_along="axis"
    )

    show_pointclouds(
        pointclouds=[pcd, pcd_filtered, pcd_blurred],
        colors=[color, color_filtered, color_blurred],
        titles=[
            "Noisy Pointcloud",
            f"Bilateral Filter\n(diameter={DIAMETER}, sigma_s={SIGMA_S}, sigma_b={SIGMA_B})",
            f"Gaussian Filter\n(diameter={DIAMETER}, sigma_s={SIGMA_S})",
        ],
        saveas="pointcloud2",
        init_view={"elev": -70, "azim": -90, "roll": 0},
        ax_equal=False,
    )

def challenge3a():
    img_list = ["rubic1", "rubic2"]

    # Load a pair of consecutive images
    img1 = utils.imread(utils.get_data_path(f"rubic/{img_list[0]}.png"), normalize=True)
    img2 = utils.imread(utils.get_data_path(f"rubic/{img_list[1]}.png"), normalize=True)

    img1_gray = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
    img2_gray = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)

    # Compute the optical flow
    flow = programming.computeFlow(img1_gray, img2_gray, window_size=21)

    # Draw the optical flow field on the first image of the pair
    needle = utils.draw_flow_arrows(img1, flow, step=16, scale=8, L=4)

    # Save the optical flow field as a gif
    utils.imwrite(utils.get_result_path("rubic.png"), needle)
    utils.imshow(needle)


def challenge3b():
    frames = utils.read_gif(utils.get_data_path("traffic/traffic.gif"))

    needles = []
    for i in range(len(frames) - 1):
        print("Frame %d / %d..." % (i + 1, len(frames) - 1), end="\r")

        img1_gray = cv2.cvtColor(frames[i], cv2.COLOR_BGR2GRAY)
        img2_gray = cv2.cvtColor(frames[i + 1], cv2.COLOR_BGR2GRAY)
        # Compute the optical flow of a pair of consecutive images
        flow = programming.computeFlow(img1_gray, img2_gray, window_size=35)

        # Draw the optical flow field on the first image of the pair
        needle = utils.draw_flow_arrows(frames[i], flow, step=16, scale=16, L=2)
        needles.append(needle)

    # Save the optical flow field as a gif
    utils.save_gif(utils.get_result_path("traffic.gif"), needles, fps=2)
    utils.show_gif(needles, fps=2)


if __name__ == "__main__":
    REGISTRY = {
        "challenge1a": challenge1a,
        "challenge1b": challenge1b,
        "challenge1c": challenge1c,
        "pointcloud1": pointcloud1,
        "challenge2a": lambda: challenge2a(DIAMETER=15, SIGMA_S=5, SIGMA_B=0.1),
        "challenge2b": lambda: challenge2b(DIAMETER=15, SIGMA_S=5, SIGMA_B=0.02),
        "pointcloud2": lambda: pointcloud2(DIAMETER=15, SIGMA_S=5, SIGMA_B=0.02),
        "challenge3a": challenge3a,
        "challenge3b": challenge3b,
    }

    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument(
        "--run_fn",
        type=str,
        nargs="+",
        choices=list(REGISTRY.keys()),
        help=f"The name of the functions that you would like to execute. Allowed values: {', '.join(REGISTRY)}",
        metavar="",
    )
    parser.add_argument(
        "--run_all",
        action="store_true",
        help="Shortcut to run all functions. Equivalent to '--run_fn {list of all functions}'.",
    )
    args = parser.parse_args()
    assert (
        args.run_fn is not None or args.run_all is True
    ), "Script expects arguments! See `python runHW.py -h` for help."

    if args.run_all:
        fns = list(REGISTRY.items())
    else:
        fns = [(fn_name, REGISTRY[fn_name]) for fn_name in args.run_fn]

    runHW(fns)
