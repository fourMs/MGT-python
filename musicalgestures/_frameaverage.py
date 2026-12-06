import numpy as np
import os
import cv2
from musicalgestures._utils import MgImage, MgProgressbar, generate_outfilename, resolve_filename, get_framecount, get_length, ffmpeg_cmd


def mg_pixelarray(self, width=640, target_name=None, overwrite=True):
    """
    Creates a 'Frame-Averaged Pixel Array' of a video by reducing each frame to a single pixel
    and arranging all frames into a single image. This is equivalent to the bash script that
    scales each frame to 1x1 pixel and then tiles them into a grid.
    
    Based on the original bash script concept:
    - Each frame is reduced to a single pixel (average color of the frame)
    - All pixel values are arranged in a grid with specified width
    - Height is calculated automatically based on total frames and width
    
    Args:
        width (int, optional): Width of the output image in pixels (number of frame-pixels per row). 
                              Defaults to 640.
        target_name (str, optional): The name of the output image file. If None, uses input filename 
                                   with '_framearray_<width>' suffix. Defaults to None.
        overwrite (bool, optional): Whether to allow overwriting existing files or to automatically 
                                  increment target filenames to avoid overwriting. Defaults to True.
    
    Returns:
        MgImage: A new MgImage pointing to the output frame-averaged pixel array image file.
    """
    
    target_name = resolve_filename(self.of, f"_pixelarray_{width}.png", target_name, overwrite)
    
    # Get video properties
    frames = get_framecount(self.filename)
    height = int(np.ceil(frames / width))
    video_length = get_length(self.filename)

    # Method 1: Using FFmpeg (similar to the bash script)
    # This directly replicates the bash script functionality
    cmd = [
        'ffmpeg', '-y', '-i', self.filename,
        '-vf', f'scale=1:1,tile={width}x{height}',
        '-frames:v', '1',
        target_name
    ]
    
    ffmpeg_cmd(cmd, video_length, pb_prefix='Creating frame-averaged pixel array:')
    
    # Save result as the frameaverage_image for parent MgVideo
    self.frameaverage_image = MgImage(target_name)

    return self.frameaverage_image


def mg_pixelarray_cv2(self, width=640, target_name=None, overwrite=True):
    """
    Alternative implementation using OpenCV for more control over the process.
    Creates a 'Frame-Averaged Pixel Array' by reading each frame, calculating its average color,
    and arranging these average colors in a grid.
    
    Args:
        width (int, optional): Width of the output image in pixels. Defaults to 640.
        target_name (str, optional): The name of the output image file. Defaults to None.
        overwrite (bool, optional): Whether to allow overwriting existing files. Defaults to True.
    
    Returns:
        MgImage: A new MgImage pointing to the output frame-averaged pixel array image file.
    """
    
    target_name = resolve_filename(self.of, f"_pixelarray_cv2_{width}.png", target_name, overwrite)
    
    # Open video
    cap = cv2.VideoCapture(self.filename)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    # Calculate output dimensions
    height = int(np.ceil(total_frames / width))

    pb = MgProgressbar(total=total_frames, prefix='Creating frame-averaged pixel array (cv2):')

    # Create output array
    if self.color:
        output_array = np.zeros((height, width, 3), dtype=np.uint8)
    else:
        output_array = np.zeros((height, width), dtype=np.uint8)
    
    frame_count = 0
    
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Convert to grayscale if needed
            if not self.color:
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                average_color = np.mean(frame)
            else:
                # Calculate average color for each channel
                average_color = np.mean(frame, axis=(0, 1))
            
            # Calculate position in output grid
            row = frame_count // width
            col = frame_count % width
            
            # Only process if within our output bounds
            if row < height:
                output_array[row, col] = average_color.astype(np.uint8)

            frame_count += 1
            pb.progress(frame_count)
    
    finally:
        cap.release()
    
    # Save the image
    cv2.imwrite(target_name, output_array)

    # Save result as the frameaverage_cv2_image for parent MgVideo
    self.frameaverage_cv2_image = MgImage(target_name)

    return self.frameaverage_cv2_image


def mg_pixelarray_stats(self, width=640, include_stats=True):
    """
    Creates a frame-averaged pixel array and optionally returns statistics about the video.
    This function provides additional information similar to the bash script's output.
    
    Args:
        width (int, optional): Width of the output image in pixels. Defaults to 640.
        include_stats (bool, optional): Whether to return detailed statistics. Defaults to True.
    
    Returns:
        dict: Dictionary containing the generated MgImage and optional statistics.
    """
    
    # Get video properties for statistics (similar to bash script)
    cap = cv2.VideoCapture(self.filename)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    duration_seconds = total_frames / fps if fps > 0 else 0
    cap.release()
    
    # Calculate dimensions
    height = int(np.ceil(total_frames / width))
    
    # Create the frame-averaged pixel array
    result_image = mg_pixelarray(self, width=width)
    
    result = {
        'image': result_image,
        'filename': os.path.abspath(self.filename)
    }
    
    if include_stats:
        # Format duration as HH:MM:SS.ms
        hours = int(duration_seconds // 3600)
        minutes = int((duration_seconds % 3600) // 60)
        seconds = duration_seconds % 60
        duration_str = f"{hours:02d}:{minutes:02d}:{seconds:06.3f}"

        result.update({
            'duration': duration_str,
            'duration_seconds': int(duration_seconds),
            'fps': int(fps + 0.5),
            'total_frames': total_frames,
            'output_width': width,
            'output_height': height,
            'filter_description': f"scale=1:1,tile={width}x{height}"
        })
    
    return result


def average_image(video, start: float | None = None, end: float | None = None, width: int = 640,
                  n_frames: int = 300, hwaccel: str | None = None):
    """The mean of frames sampled evenly over a stretch of a video, as an RGB image.

    Where the body and the room were on average: a still the eye can read the rest of a
    recording against. Frames are sampled evenly between `start` and `end` and decoded by
    FFmpeg (on the GPU with `hwaccel='cuda'`), so memory holds one running sum, not the video.

    Args:
        video: Path to the video.
        start (float, optional): First second. Defaults to the start.
        end (float, optional): Last second. Defaults to the end.
        width (int): Width of the image; the height keeps the aspect ratio. Defaults to 640.
        n_frames (int): Frames to average. Defaults to 300.
        hwaccel (str, optional): `'cuda'` decodes on the GPU. Defaults to None.

    Returns:
        np.ndarray: `(h, w, 3)` uint8, RGB.

    Raises:
        ValueError: when no frame could be read in the stretch.
    """
    import subprocess

    import numpy as np

    from musicalgestures._utils import get_length, get_widthheight

    w0, h0 = get_widthheight(str(video))
    h = int(round(h0 * width / w0 / 2) * 2)
    a = float(start or 0.0)
    b = float(end) if end is not None else float(get_length(str(video)))
    rate = max(n_frames / max(b - a, 1e-6), 1e-3)
    cmd = ["ffmpeg", "-v", "error"] + (["-hwaccel", hwaccel] if hwaccel else []) + \
          ["-ss", f"{a:.3f}", "-i", str(video), "-t", f"{b - a:.3f}", "-vf", f"fps={rate:.6f},scale={width}:{h}",
           "-pix_fmt", "rgb24", "-f", "rawvideo", "-"]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE)
    assert p.stdout is not None
    total, n, size = np.zeros((h, width, 3)), 0, width * h * 3
    try:
        while True:
            buf = p.stdout.read(size)
            if len(buf) < size:
                break
            total += np.frombuffer(buf, np.uint8).reshape(h, width, 3)
            n += 1
    finally:
        p.stdout.close()
        p.wait()
    if n == 0:
        raise ValueError(f"no frame read from {video} between {a} and {b} s")
    return (total / n).round().astype(np.uint8)


def _sample_frames(video, start, end, width, n_frames, hwaccel):
    """Frames sampled evenly over a stretch, as one (n, h, w, 3) uint8 RGB array, and their times."""
    import subprocess

    import numpy as np

    from musicalgestures._utils import get_length, get_widthheight

    w0, h0 = get_widthheight(str(video))
    h = int(round(h0 * width / w0 / 2) * 2)
    a = float(start or 0.0)
    b = float(end) if end is not None else float(get_length(str(video)))
    rate = max(n_frames / max(b - a, 1e-6), 1e-3)
    cmd = ["ffmpeg", "-v", "error"] + (["-hwaccel", hwaccel] if hwaccel else []) + \
          ["-ss", f"{a:.3f}", "-i", str(video), "-t", f"{b - a:.3f}", "-vf", f"fps={rate:.6f},scale={width}:{h}",
           "-pix_fmt", "rgb24", "-f", "rawvideo", "-"]
    out = subprocess.run(cmd, capture_output=True, check=True).stdout
    size = width * h * 3
    n = len(out) // size
    if n == 0:
        raise ValueError(f"no frame read from {video} between {a} and {b} s")
    frames = np.frombuffer(out[:n * size], np.uint8).reshape(n, h, width, 3)
    return frames, a + np.arange(n) / rate


def typical_frame(video, start: float | None = None, end: float | None = None, width: int = 640,
                  n_frames: int = 200, hwaccel: str | None = None, segmenter="auto",
                  mask_threshold: float = 0.5, motion_step: float | None = 0.2, motion_k: float = 6.0,
                  motion_min: float = 12.0):
    """The most typical frame of a stretch, and how much of the picture the body occupied over it.

    One picture that shows the scene, the performer in their usual posture, and their use of
    space. Frames are sampled evenly over the stretch; the typical frame is the MEDOID, the
    sampled frame closest (mean absolute difference) to the per-pixel median of the samples.
    It is a real, sharp frame, where an average image is a blur. The occupancy map is, per
    pixel, the share of sampled frames in which the body covers it: the core (always
    occupied) is the person, the halo is their reach. Draw the two together with
    `draw_typical`.

    The body mask comes from MediaPipe person segmentation (`segmenter='auto'` or
    `'mediapipe'`), which finds a performer who hardly moves. With `segmenter='plate'` it is
    `body_mask` against the median of the samples, which only finds what moves: a performer
    who stays put is part of that median and leaves a halo without a core. The mask covers the
    person, not what they hold, so a trombone's slide is not in it.

    What they hold is the second layer, `motion_occupancy`: per pixel, the share of sampled
    times at which the frame differs from the frame `motion_step` seconds later, outside the
    body mask (dilated by a few pixels so the body's own edge does not count). The threshold is
    relative to each pair's noise, `max(motion_min, motion_k * median difference)`, so a slow
    change of daylight or camera noise does not fill it, and a 3x3 opening drops speckle. For a
    trombonist it is the slide's reach; it also catches anything else that moves, such as a
    second person or a screen.

    Args:
        video: Path to the video.
        start (float, optional): First second. Defaults to the start.
        end (float, optional): Last second. Defaults to the end.
        width (int): Width of the images. Defaults to 640.
        n_frames (int): Frames to sample. Defaults to 200; memory holds all of them
            (200 frames at 640x360 are about 140 MB).
        hwaccel (str, optional): `'cuda'` decodes on the GPU. Defaults to None.
        segmenter: `'auto'` (MediaPipe when installed, else the plate), `'mediapipe'`,
            `'plate'`, `'none'` for no occupancy, or a callable `rgb -> mask` of your own.
            Defaults to `'auto'`.
        mask_threshold (float): Segmentation confidence counted as body. Defaults to 0.5.
        motion_step (float, optional): Seconds between a sampled frame and its neighbour for
            the motion layer. Defaults to 0.2; None leaves the layer out.
        motion_k (float): Threshold in multiples of a pair's median difference. Defaults to 6.
        motion_min (float): Least threshold, 8-bit. Defaults to 12.

    Returns:
        dict: `image` (the medoid frame, RGB uint8), `time` (its time in seconds), `index`,
        `median` (the per-pixel median, RGB uint8), `occupancy` (body, float in [0, 1],
        `(h, w)`, or None), `motion_occupancy` (outside the body, the same shape, or None),
        `times` (the sampled times) and `segmenter` (the one used).

    Raises:
        ValueError: when no frame could be read in the stretch.
    """
    import numpy as np

    frames, times = _sample_frames(video, start, end, width, n_frames, hwaccel)
    med = np.median(frames, axis=0).astype(np.uint8)
    dist = np.abs(frames.astype(np.int16) - med.astype(np.int16)).mean(axis=(1, 2, 3))
    i = int(np.argmin(dist))
    import cv2
    occ, used, masks = None, "none", None
    if segmenter != "none":
        seg = None
        if callable(segmenter):
            seg, used = segmenter, "callable"
        elif segmenter in ("auto", "mediapipe"):
            from musicalgestures._spacetime import _make_segmenter
            seg = _make_segmenter("mediapipe" if segmenter == "mediapipe" else "auto")
            used = "mediapipe" if seg is not None else "plate"
        else:
            used = "plate"
        masks = np.zeros(frames.shape[:3], np.uint8)
        if seg is not None:
            for j, f in enumerate(frames):
                m = seg(np.ascontiguousarray(f))
                if m is not None:
                    masks[j] = np.asarray(m, float) > mask_threshold
        else:
            from musicalgestures._multishot import body_mask
            plate = np.ascontiguousarray(med[..., ::-1])
            for j, f in enumerate(frames):
                masks[j] = body_mask(np.ascontiguousarray(f[..., ::-1]), plate, min_area=0.0005)[0]
        occ = masks.mean(axis=0)
    mocc = None
    if motion_step:
        later, _ = _sample_frames(video, (start or 0.0) + motion_step,
                                  (end + motion_step) if end is not None else None, width, n_frames, hwaccel)
        k = min(len(frames), len(later))
        acc = np.zeros(med.shape[:2])
        grow = np.ones((7, 7), np.uint8)
        for j in range(k):
            d = np.abs(frames[j].astype(np.int16) - later[j].astype(np.int16)).max(axis=2)
            thr = max(motion_min, motion_k * float(np.median(d)))
            m = cv2.morphologyEx((d > thr).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
            if masks is not None:
                m[cv2.dilate(masks[j], grow) > 0] = 0
            acc += m
        mocc = acc / max(k, 1)
    return dict(image=frames[i].copy(), time=float(times[i]), index=i, median=med, occupancy=occ,
                motion_occupancy=mocc, times=times, segmenter=used)


def draw_typical(result: dict, style: str = "contours", levels=(0.05, 0.25, 0.5), hull: bool = True,
                 colour=(255, 214, 10), alpha: float = 0.5, motion_levels=(0.05, 0.2),
                 motion_colour=(0, 200, 255), legend: bool = True):
    """The typical frame with the body's occupancy drawn over it.

    Args:
        result (dict): From `typical_frame`.
        style (str): `'contours'` (default) draws one line per level, thicker for the higher
            levels; `'heat'` lays the occupancy over the frame as a translucent colour map,
            leaving unoccupied pixels untouched.
        levels (tuple): Occupancy shares for the contours. Defaults to 5%, 25% and 50%.
        hull (bool): Also draw the convex hull of everything occupied at the lowest level
            drawn, as a thin white outline. Defaults to True.
        colour (tuple): RGB of the contour lines. Defaults to a warm yellow.
        alpha (float): Strongest opacity of the heat overlay. Defaults to 0.5.
        motion_levels (tuple): Shares for the motion layer's contours (instrument and anything
            else that moved outside the body). Defaults to 5% and 20%.
        motion_colour (tuple): RGB of the motion layer. Defaults to cyan.
        legend (bool): Write a small key naming the two layers in the top-left corner.

    Returns:
        np.ndarray: `(h, w, 3)` uint8, RGB.
    """
    import cv2
    import numpy as np

    img = result["image"].copy()
    occ = result.get("occupancy")
    mocc = result.get("motion_occupancy")
    if occ is None and mocc is None:
        return img

    def contours(o, levs, col):
        for k, lev in enumerate(sorted(levs)):
            cs, _ = cv2.findContours((o >= lev).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(img, cs, -1, tuple(int(c) for c in col), 1 + k, cv2.LINE_AA)

    if style == "heat":
        import matplotlib
        for o, cmap, lev in ((mocc, "winter", motion_levels), (occ, "inferno", levels)):
            if o is None:
                continue
            heat = matplotlib.colormaps[cmap](np.clip(o, 0, 1))[..., :3] * 255
            a = (alpha * np.clip(o / max(min(lev), 1e-6), 0, 1))[..., None] * (o[..., None] > 0)
            img = (img * (1 - a) + heat * a).round().astype(np.uint8)
    else:
        if mocc is not None:
            contours(mocc, motion_levels, motion_colour)
        if occ is not None:
            contours(occ, levels, colour)
    if hull:
        # the outline of everything reached at the lowest level drawn, so one stray frame does not stretch it
        anyocc = sum((o >= min(lv)) for o, lv in ((occ, levels), (mocc, motion_levels)) if o is not None).astype(np.uint8)
        pts = cv2.findNonZero(anyocc)
        if pts is not None:
            cv2.polylines(img, [cv2.convexHull(pts)], True, (255, 255, 255), 1, cv2.LINE_AA)
    if legend:
        rows = [(t, c) for t, c, o in (("body", colour, occ), ("instrument and other motion", motion_colour, mocc))
                if o is not None]
        for k, (t, c) in enumerate(rows):
            y = 14 + 14 * k
            cv2.rectangle(img, (6, y - 9), (16, y), tuple(int(x) for x in c), -1)
            cv2.putText(img, t, (21, y), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(img, t, (21, y), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 255), 1, cv2.LINE_AA)
    return img
    if style == "heat":
        import matplotlib
        cm = matplotlib.colormaps["inferno"]
        heat = (cm(np.clip(occ, 0, 1))[..., :3] * 255)
        a = (alpha * np.clip(occ / max(min(levels), 1e-6), 0, 1))[..., None] * (occ[..., None] > 0)
        img = (img * (1 - a) + heat * a).round().astype(np.uint8)
    else:
        for k, lev in enumerate(sorted(levels)):
            cs, _ = cv2.findContours((occ >= lev).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(img, cs, -1, tuple(int(c) for c in colour), 1 + k, cv2.LINE_AA)
    if hull:
        pts = cv2.findNonZero((occ > 0).astype(np.uint8))
        if pts is not None:
            h_ = cv2.convexHull(pts)
            cv2.polylines(img, [h_], True, (255, 255, 255), 1, cv2.LINE_AA)
    return img
