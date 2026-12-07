"""Video frames: decoding of the raw clips, resize / crop, and writing the generated videos."""
import numpy as np


def decode_frames(video_path, indices):
    """Frames [N, H, W, 3] uint8 RGB, read sequentially (seek only for large gaps: H.264 seeks land on keyframes)."""
    import cv2
    cv2.setNumThreads(1)
    wanted = list(dict.fromkeys(int(i) for i in indices))
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"cannot open video: {video_path}")
    frames, pos = [], 0
    try:
        for target in wanted:
            if target - pos > 60:
                cap.set(cv2.CAP_PROP_POS_FRAMES, target)
                pos = target
            while pos <= target:
                ok, frame = cap.read()
                if not ok:
                    raise RuntimeError(f"{video_path}: decode failed at frame {pos}")
                pos += 1
                if pos - 1 == target:
                    frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    finally:
        cap.release()
    return np.stack(frames, axis=0)


def resize_crop(frames, height, width):
    """Short-side resize (INTER_AREA) then centre crop."""
    import cv2
    src_h, src_w = frames.shape[1:3]
    scale = max(height / src_h, width / src_w)
    new_h, new_w = int(round(src_h * scale)), int(round(src_w * scale))
    top, left = (new_h - height) // 2, (new_w - width) // 2
    out = np.empty((frames.shape[0], height, width, 3), dtype=np.uint8)
    for i, frame in enumerate(frames):
        out[i] = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_AREA)[top:top + height, left:left + width]
    return out


def write_video(path, pix, fps=25):
    """pix [2, n, H, W, 3] uint8 -> one video, the two agents' views side by side."""
    import imageio
    imageio.mimwrite(path, list(np.concatenate(list(pix), axis=2)), fps=fps, codec="libx264", quality=7, macro_block_size=8)
