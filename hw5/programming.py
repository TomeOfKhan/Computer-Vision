from typing import Tuple

import numpy as np
from scipy import signal

import utils

ransac_n = 500
ransac_eps = 2
window_size = 21

# --------------------------------------------------------------------------
# Challenge 1: Uncalibrated Stereo
# --------------------------------------------------------------------------
def estimate_P(uv: np.ndarray, X_world: np.ndarray) -> np.ndarray:
    """
    Estimate the projection matrix P from the given point correspondences.

    Args:
        uv (np.ndarray): image coordinates in pixels (Nx2)
        X_world (np.ndarray): world coordinates in emters (Nx3)

    Returns:
        np.ndarray: camera projection matrix (3x4)
    """

    assert uv.shape[0] == X_world.shape[0]
    assert uv.shape[1] == 2 and X_world.shape[1] == 3

    if len(uv) < 6:
        raise ValueError("At least six calibration points are required")
    normalized = []
    transforms = []
    for points, dimension in ((uv, 2), (X_world, 3)):
        points = np.asarray(points, dtype=float)
        center = points.mean(axis=0)
        distance = np.linalg.norm(points-center, axis=1).mean()
        if distance <= np.finfo(float).eps:
            raise ValueError("Degenerate calibration points")
        scale = np.sqrt(dimension) / distance
        T = np.eye(dimension+1)
        T[:dimension, :dimension] *= scale
        T[:dimension, -1] = -scale*center
        normalized.append((points-center)*scale)
        transforms.append(T)
    X = np.column_stack((normalized[1], np.ones(len(uv))))
    u, v = normalized[0].T
    A = np.zeros((2*len(uv), 12))
    A[0::2, :4] = X
    A[0::2, 8:] = -u[:, None]*X
    A[1::2, 4:8] = X
    A[1::2, 8:] = -v[:, None]*X
    _, _, Vt = np.linalg.svd(A, full_matrices=False)
    P = np.linalg.inv(transforms[0]) @ Vt[-1].reshape(3, 4) @ transforms[1]
    scale = P[2, 3] if abs(P[2, 3]) > 1e-12 else np.linalg.norm(P)
    return P / scale


def reprojection_error(uv: np.ndarray, X_world: np.ndarray, P: np.ndarray) -> float:
    """
    Compute the root-mean-squared (RMS) reprojection error over all the points.

    Args:
        uv (np.ndarray): image points (Nx2)
        X_world (np.ndarray): world points (Nx3)
        P (np.ndarray): camera projection matrix (3x4)

    Returns:
        float: RMS reprojection error
    """

    X = np.column_stack((np.asarray(X_world, dtype=float), np.ones(len(X_world))))
    projected = X @ np.asarray(P, dtype=float).T
    projected = projected[:, :2] / projected[:, 2, None]
    return float(np.sqrt(np.mean(np.sum((projected-uv)**2, axis=1))))


def estimate_F(uv1: np.ndarray, uv2: np.ndarray) -> np.ndarray:
    """
    Estimate the fundamental matrix mapping the points in uv1 and
    uv2. The fundamental matrix should map points in the first image (uv1) to
    lines in the second image (uv2).

    Since the fundamental matrix has arbitrary scale, it should
    be scaled such that ||f||_2 = 1.

    Args:
        uv1 (np.ndarray): image points in the first image (in pixels, Nx2)
        uv2 (np.ndarray): image points in the second image (in pixels, Nx2)

    Returns:
        np.ndarray: funadmental matrix (3x3)
    """

    assert uv1.shape[0] == uv2.shape[0]
    assert uv1.shape[1] == 2 and uv2.shape[1] == 2

    if len(uv1) < 8:
        raise ValueError("At least eight correspondences are required")
    normalized = []
    transforms = []
    for points in (uv1, uv2):
        points = np.asarray(points, dtype=float)
        center = points.mean(axis=0)
        distance = np.linalg.norm(points-center, axis=1).mean()
        if distance <= np.finfo(float).eps:
            raise ValueError("Degenerate correspondences")
        scale = np.sqrt(2) / distance
        transforms.append(np.array([[scale, 0, -scale*center[0]],
                                    [0, scale, -scale*center[1]], [0, 0, 1]]))
        normalized.append((points-center)*scale)
    x1, y1 = normalized[0].T
    x2, y2 = normalized[1].T
    A = np.column_stack((x2*x1, x2*y1, x2, y2*x1, y2*y1, y2, x1, y1, np.ones(len(x1))))
    if np.linalg.matrix_rank(A) < 8:
        raise ValueError("Degenerate correspondences")
    _, _, Vt = np.linalg.svd(A, full_matrices=(len(A) < 9))
    F = Vt[-1].reshape(3, 3)
    U, values, Vt = np.linalg.svd(F)
    values[-1] = 0
    F = transforms[1].T @ (U @ np.diag(values) @ Vt) @ transforms[0]
    return F / np.linalg.norm(F)


def point_to_epiline(pts1: np.ndarray, F: np.ndarray) -> np.ndarray:
    """
    Compute the epipolar line in the second image corresponding to each point
    in the first image.

    Args:
        pts1 (np.ndarray): points in the first image (Nx2)
        F (np.ndarray): fundamental matrix mapping points in the first image to
            lines in the second image (3x3)

    Returns:
        np.ndarray: lines in the second image (Nx3)
    """

    points = np.column_stack((np.asarray(pts1, dtype=float), np.ones(len(pts1))))
    return points @ np.asarray(F, dtype=float).T


def error_F(uv1: np.ndarray, uv2: np.ndarray, F: np.ndarray) -> np.ndarray:
    """
    Compute the mean distance from epiline to point on the second image.

    Args:
        uv1 (np.ndarray): image points in the first image (in pixels, Nx2)
        uv2 (np.ndarray): image points in the second image (in pixels, Nx2)
        F (np.ndarray): fundamental matrix mapping points in the first image to
            lines in the second image (Nx3)

    Returns:
        np.ndarray: distances from epiline to point in the second image (Nx1).
    """

    lines = point_to_epiline(uv1, F)
    points = np.column_stack((np.asarray(uv2, dtype=float), np.ones(len(uv2))))
    numerator = np.abs(np.sum(lines*points, axis=1))
    denominator = np.linalg.norm(lines[:, :2], axis=1)
    distances = np.full(len(points), np.inf)
    np.divide(numerator, denominator, out=distances, where=denominator>1e-15)
    return distances[:, None]


def estimate_F_RANSAC(
    uv1: np.ndarray, uv2: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Estimate the fundamental matrix for the two camera views using RANSAC.
    Return the estimate of F, the list of inlier indices, and the best error
    computed using error_F().

    Args:
        uv1 (np.ndarray): image points in the first image (in pixels, Nx2)
        uv2 (np.ndarray): image points in the second image (in pixels, Nx2)

    Returns:
        Tuple[np.ndarray, np.ndarray, np.ndarray]: Fundamental matrix, inlier
            indices, and distance error over the inliers.
    """

    if len(uv1) < 8:
        raise ValueError("At least eight correspondences are required")
    rng = np.random.default_rng(0)
    best_indices = np.empty(0, dtype=int)
    best_mean = np.inf
    best_F = None
    for _ in range(ransac_n):
        indices = rng.choice(len(uv1), 8, replace=False)
        try:
            F = estimate_F(uv1[indices], uv2[indices])
        except (ValueError, np.linalg.LinAlgError):
            continue
        distances = error_F(uv1, uv2, F).ravel()
        inliers = np.flatnonzero(distances < ransac_eps)
        mean_error = distances[inliers].mean() if len(inliers) else np.inf
        if len(inliers) > len(best_indices) or (len(inliers)==len(best_indices) and mean_error < best_mean):
            best_indices, best_mean, best_F = inliers, mean_error, F
    if best_F is None or len(best_indices) < 8:
        raise ValueError("RANSAC could not find eight consistent correspondences")
    for _ in range(10):
        F = estimate_F(uv1[best_indices], uv2[best_indices])
        distances = error_F(uv1, uv2, F).ravel()
        inliers = np.flatnonzero(distances < ransac_eps)
        if len(inliers) < 8:
            break
        unchanged = np.array_equal(inliers, best_indices)
        best_F, best_indices = F, inliers
        if unchanged:
            break
    return best_F, best_indices, error_F(uv1, uv2, best_F)


def estimate_E(F: np.ndarray, K: np.ndarray) -> np.ndarray:
    """
    Compute the essential matrix from the fundamental matrix and intrinsics.

    Args:
        F (np.ndarray): fundamental matrix (3x3)
        K (np.ndarray): camera intrinsics (3x3)

    Returns:
        np.ndarray: essential matrix (3x3)
    """

    return np.asarray(K, dtype=float).T @ np.asarray(F, dtype=float) @ np.asarray(K, dtype=float)


def similarity_metric(window_left: np.ndarray, window_right: np.ndarray) -> float:
    """
    Compute the similarity measure between two image windows.

    Args:
        window_left (np.ndarray): left image window
        window_right (np.ndarray): right image window

    Returns:
        float: value of the similarity measure
    """
    assert window_left.shape == window_right.shape

    left = np.asarray(window_left, dtype=float)
    right = np.asarray(window_right, dtype=float)
    denominator = np.sqrt(np.sum(left*left)*np.sum(right*right))
    if denominator <= np.finfo(float).eps:
        return 0.0
    return float(np.sum(left*right) / denominator)


def dense_point_correspondences(
    img_left: np.ndarray,
    img_right: np.ndarray,
    F: np.ndarray,
    w: int,
    img_left_mask: np.ndarray,
) -> np.ndarray:
    """
    Find the coordinates of the point correspondence in img_right's frame for
    every point in img_left's frame.

    Args:
        img_left (np.ndarray): left image (HxW)
        img_right (np.ndarray): right image (HxW)
        F (np.ndarray): fundamental matrix mapping points in img_left to lines
            in img_right
        w (int): window size in pixels (odd number)
        img_left_mask (np.ndarray): boolean mask that is True in the foreground
            and False in the background. Only compute point correspondences in
            the foreground.

    Returns:
        np.ndarray: point correspondences in the right image for every point in
            the left image (HxWx2)
    """

    height, width = img_left.shape[:2]
    assert img_left.shape == img_right.shape

    # Ensure window size is an odd number
    if w % 2 == 0:
        w += 1

    if w <= 0:
        raise ValueError("Window size must be positive")
    half = w // 2
    left = np.pad(np.asarray(img_left, dtype=float), half, mode="edge")
    right = np.pad(np.asarray(img_right, dtype=float), half, mode="edge")
    windows = np.lib.stride_tricks.sliding_window_view(right, (w, w))
    norm_squared = signal.convolve2d(right*right, np.ones((w, w)), mode="valid")
    right_norms = np.sqrt(np.maximum(norm_squared, 0))
    correspondences = np.zeros((height, width, 2), dtype=int)
    for row in range(0, height, 8):
        for column in range(0, width, 8):
            if not img_left_mask[row, column]:
                continue
            line = point_to_epiline(np.array([[column, row]]), F)[0]
            if abs(line[1]) < 1e-10:
                if abs(line[0]) < 1e-15:
                    continue
                yy = np.arange(height)
                xx = np.rint(-(line[1]*yy+line[2])/line[0]).astype(int)
                candidates = np.column_stack((xx, yy))
            else:
                candidates = utils.compute_line_coordinates(line, width)
            valid = ((candidates[:, 0]>=0)&(candidates[:, 0]<width)&
                     (candidates[:, 1]>=0)&(candidates[:, 1]<height))
            candidates = candidates[valid]
            if not len(candidates):
                continue
            template = left[row:row+w, column:column+w]
            template_norm = np.linalg.norm(template)
            if template_norm <= np.finfo(float).eps:
                continue
            xx, yy = candidates.T
            products = np.einsum('ijk,jk->i', windows[yy, xx], template)
            denominator = template_norm*right_norms[yy, xx]
            scores = np.full(len(candidates), -np.inf)
            np.divide(products, denominator, out=scores, where=denominator>1e-15)
            if np.isfinite(scores).any():
                best = candidates[np.argmax(scores)]
                correspondences[row, column] = best[::-1]
    return correspondences


# --------------------------------------------------------------------------
# Challenge 2: Bilateral Filtering
# --------------------------------------------------------------------------
def bilateral_filter(
    img: np.ndarray, diameter: int, sigma_b: float, sigma_s: float
) -> np.ndarray:
    """
    Applies a bilateral filter to a normalized float image.

    The bilateral filter is an edge-preserving smoothing filter. It is primarily used to remove unwanted noise in an
    image while still keeping the image sharp (in contrast to Gaussian smoothing).

    Args:
        img (np.ndarray): The source float image array, shape (HxW).
        diameter (int): Diameter of the kernel used during filtering.
        sigma_b (float): Gaussian filter standard deviation in the brightness space. A larger value of the parameter means that farther
            brightnesses within the pixel neighborhood (see sigma_s) will be mixed together, resulting in larger
            areas of semi-equal brightness.
        sigma_s (float): Gaussian filter standard deviation in the coordinate space. A larger value of the parameter means that
            farther pixels will influence each other as long as their brightnesses are close enough (see sigma_b).

    Returns:
        np.ndarray: The filtered image.
    """

    if diameter <= 0 or sigma_b <= 0 or sigma_s <= 0:
        raise ValueError("Filter diameter and standard deviations must be positive")
    image = np.asarray(img, dtype=float)
    radius = diameter // 2
    padded = np.pad(image, radius, mode="reflect")
    height, width = image.shape
    weighted_sum = np.zeros_like(image)
    weight_sum = np.zeros_like(image)
    for dy in range(-radius, radius+1):
        for dx in range(-radius, radius+1):
            neighbor = padded[radius+dy:radius+dy+height, radius+dx:radius+dx+width]
            spatial = np.exp(-(dx*dx+dy*dy)/(2*sigma_s*sigma_s))
            brightness = np.exp(-((neighbor-image)**2)/(2*sigma_b*sigma_b))
            weight = spatial*brightness
            weighted_sum += weight*neighbor
            weight_sum += weight
    return weighted_sum / weight_sum


# --------------------------------------------------------------------------
# Challenge 3: Optical flow using Lucas-Kanade
# --------------------------------------------------------------------------
def computeFlow(img1: np.ndarray, img2: np.ndarray, window_size: int) -> np.ndarray:
    """
    Use Lucas-Kanade method to compute the optical flow between two images.

    At each pixel, compute the optical flow (u, v) between the two images. u
    is the flow in the x (column) direction, and v is the flow in the y (row)
    direction.

    Args:
        img1 (np.ndarray): the first image (HxW)
        img2 (np.ndarray): the second image (HxW)
        window_size (int): size of the window within which optical flow is constant

    Returns:
        np.ndarray: calculated optical flow (u, v) at each pixel (HxWx2)
    """
    
    if window_size <= 0 or window_size % 2 == 0:
        raise ValueError("Window size must be a positive odd integer")
    first = np.asarray(img1, dtype=float)
    second = np.asarray(img2, dtype=float)
    if max(np.max(first), np.max(second)) > 1:
        first, second = first/255.0, second/255.0
    kernel_x = np.array([[-1, 1], [-1, 1]], dtype=float)/4
    kernel_y = kernel_x.T
    Ix = signal.correlate2d(first+second, kernel_x, mode="same", boundary="symm")
    Iy = signal.correlate2d(first+second, kernel_y, mode="same", boundary="symm")
    It = signal.correlate2d(second-first, np.ones((2, 2))/4, mode="same", boundary="symm")
    sums = []
    for product in (Ix*Ix, Ix*Iy, Iy*Iy, Ix*It, Iy*It):
        horizontal = signal.convolve2d(product, np.ones((1, window_size)), mode="same", boundary="symm")
        sums.append(signal.convolve2d(horizontal, np.ones((window_size, 1)), mode="same", boundary="symm"))
    xx, xy, yy, xt, yt = sums
    determinant = xx*yy-xy*xy
    trace = xx+yy
    min_eigenvalue = (trace-np.sqrt(np.maximum((xx-yy)**2+4*xy*xy, 0)))/2
    valid = (min_eigenvalue > np.maximum(1e-6, 1e-4*trace)) & (determinant > 1e-12)
    flow = np.zeros(first.shape+(2,), dtype=float)
    flow[:, :, 0][valid] = (xy[valid]*yt[valid]-yy[valid]*xt[valid])/determinant[valid]
    flow[:, :, 1][valid] = (xy[valid]*xt[valid]-xx[valid]*yt[valid])/determinant[valid]
    return flow
