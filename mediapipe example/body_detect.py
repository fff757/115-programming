"""使用 Streamlit 與 MediaPipe Tasks 偵測圖片中的人體骨架。

安裝依賴：
    conda run -n iem_python pip install streamlit mediapipe pillow

啟動網頁：
    conda run -n iem_python streamlit run "mediapipe example/body_detect.py"
"""

import urllib.request
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
import streamlit as st
from PIL import Image, ImageOps, UnidentifiedImageError


POSE_CONNECTIONS = (
    (0, 1), (1, 2), (2, 3), (3, 7),
    (0, 4), (4, 5), (5, 6), (6, 8),
    (9, 10),
    (11, 12),
    (11, 13), (13, 15), (15, 17), (15, 19), (15, 21), (17, 19),
    (12, 14), (14, 16), (16, 18), (16, 20), (16, 22), (18, 20),
    (11, 23), (12, 24), (23, 24),
    (23, 25), (24, 26),
    (25, 27), (26, 28),
    (27, 29), (28, 30), (29, 31), (30, 32), (27, 31), (28, 32),
)

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task"
)


def ensure_pose_model() -> Path:
    """取得 Pose Landmarker 模型；首次執行時下載並快取到使用者目錄。"""
    model_dir = Path.home() / ".mediapipe" / "models"
    model_dir.mkdir(parents=True, exist_ok=True)
    model_path = model_dir / "pose_landmarker_lite.task"

    if not model_path.exists():
        download_path = model_path.with_suffix(".download")
        try:
            urllib.request.urlretrieve(MODEL_URL, download_path)
            download_path.replace(model_path)
        except Exception as error:
            download_path.unlink(missing_ok=True)
            raise RuntimeError(
                "無法下載 MediaPipe 人體姿勢模型，請確認網路連線後再試。"
            ) from error

    return model_path


@st.cache_resource(show_spinner="正在載入 MediaPipe 人體姿勢模型…")
def create_pose_landmarker():
    """建立並快取新版 MediaPipe Tasks Pose Landmarker。"""
    options = mp.tasks.vision.PoseLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(
            model_asset_path=str(ensure_pose_model())
        ),
        running_mode=mp.tasks.vision.RunningMode.IMAGE,
        num_poses=1,
        min_pose_detection_confidence=0.5,
        min_pose_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    return mp.tasks.vision.PoseLandmarker.create_from_options(options)


def draw_pose(image_rgb: np.ndarray, poses: list) -> np.ndarray:
    """將每個人體姿勢的 landmark 與骨架連線畫在 RGB 影像上。"""
    output = image_rgb.copy()
    height, width = output.shape[:2]
    line_thickness = max(2, min(width, height) // 300)
    point_radius = max(3, min(width, height) // 180)

    for landmarks in poses:
        points = [
            (
                min(max(round(landmark.x * (width - 1)), 0), width - 1),
                min(max(round(landmark.y * (height - 1)), 0), height - 1),
            )
            for landmark in landmarks
        ]

        for start, end in POSE_CONNECTIONS:
            if start < len(points) and end < len(points):
                cv2.line(
                    output,
                    points[start],
                    points[end],
                    color=(40, 220, 120),
                    thickness=line_thickness,
                    lineType=cv2.LINE_AA,
                )

        for point in points:
            cv2.circle(
                output,
                point,
                radius=point_radius,
                color=(255, 90, 60),
                thickness=-1,
                lineType=cv2.LINE_AA,
            )

    return output


def main() -> None:
    st.set_page_config(page_title="MediaPipe 人體骨架偵測", layout="wide")
    st.title("MediaPipe 人體骨架偵測")
    st.write(
        "按下「載入圖片」並選取圖片。左側顯示原圖，右側顯示新版 "
        "MediaPipe Pose Landmarker 偵測並疊上骨架後的結果。"
    )

    uploaded_file = st.file_uploader(
        "載入圖片",
        type=("jpg", "jpeg", "png", "webp", "bmp"),
        help="選取一張包含人體的圖片。",
    )

    left_column, right_column = st.columns(2)
    with left_column:
        st.subheader("原始圖片")
    with right_column:
        st.subheader("人體骨架偵測結果")

    if uploaded_file is None:
        with left_column:
            st.info("請使用上方「載入圖片」選取圖片。")
        with right_column:
            st.info("選取圖片後，這裡會顯示骨架偵測結果。")
        return

    try:
        image = ImageOps.exif_transpose(Image.open(uploaded_file)).convert("RGB")
    except (UnidentifiedImageError, OSError) as error:
        st.error(f"無法讀取這張圖片：{error}")
        return

    image_rgb = np.asarray(image)

    with left_column:
        st.image(image_rgb, caption="使用者載入的圖片", use_container_width=True)
    with right_column:
        result_placeholder = st.empty()
        result_placeholder.image(
            image_rgb,
            caption="原始圖片（準備偵測）",
            use_container_width=True,
        )

    try:
        with st.spinner("正在偵測人體骨架…"):
            landmarker = create_pose_landmarker()
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=image_rgb)
            result = landmarker.detect(mp_image)
    except Exception as error:
        st.error(f"人體骨架偵測失敗：{error}")
        return

    poses = result.pose_landmarks
    if poses:
        result_rgb = draw_pose(image_rgb, poses)
        st.success(f"偵測到 {len(poses)} 個人體姿勢。")
    else:
        result_rgb = image_rgb
        st.warning("沒有偵測到人體姿勢；右側先顯示原始圖片。")

    result_placeholder.image(
        result_rgb,
        caption="MediaPipe 骨架偵測結果",
        use_container_width=True,
    )


if __name__ == "__main__":
    main()
