"""Frozen ALOHA assets and extraction of the three observation cameras."""

VENDOR_REV = "18a2accadf4e7a3531e56754102af5a24d2316da"
DATA_REV = "948656f0c73cc817b90781076ab317dc8dbe41ef"
MODEL_REVISIONS = {
    "base": ("Cosmos-Policy-ALOHA-Predict2-2B", "68e3f927e98e464a954cc157fd0b37e65e185b45"),
    "planner": (
        "Cosmos-Policy-ALOHA-Planning-Model-Predict2-2B",
        "160f84b260b9a2f2f8807c8d5c6842fa4ca98c65",
    ),
}


def read_observation(episode, data):
    import cv2
    import h5py
    import numpy as np

    path, task, fraction = episode
    with h5py.File(path, "r") as handle:
        proprio = handle["observations/qpos"]
        assert proprio.shape[1] == 14 and len(proprio) >= 51
        frame = (len(proprio) - 51) * fraction // 100
        qpos = proprio[frame].astype(np.float32)
        length = len(proprio)
    assert np.isfinite(qpos).all()
    cameras = {
        "primary_image": "cam_high",
        "left_wrist_image": "cam_left_wrist",
        "right_wrist_image": "cam_right_wrist",
    }
    observation = {"proprio": qpos}
    for key, camera in cameras.items():
        video = path.with_name(f"{path.stem}_{camera}.mp4")
        cap = cv2.VideoCapture(str(video))
        try:
            assert cap.isOpened() and int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == length, video
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame)
            ok, frame_bgr = cap.read()
            assert ok and frame_bgr.shape == (256, 256, 3), (video, frame)
            observation[key] = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        finally:
            cap.release()
    return {
        "episode": str(path.relative_to(data)),
        "task": task,
        "frame": frame,
        "position": fraction,
        "observation": observation,
        "instruction": task.replace("_", " "),
    }
