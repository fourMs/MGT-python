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
