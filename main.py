from datetime import datetime
import os
import sqlite3
import time
import numpy as np
import supervision as sv
import cv2
import easyocr
from detector import RTDETRDetector
from geometry_mlx import MLXGeometryEngine


VIDEO_SOURCE = "test.webm"
OUTPUT_DIR = "cars"

HOST_SPEED_KMPH = 40.0
SPEED_LIMIT_KMPH = 80.0

OCR_DISTANCE_THRESHOLD = 15.0
CAPTURE_LINE_METERS = 8.0


SOURCE_POINTS = [[500, 1400], [2060, 1400], [1050, 550], [1510, 550]]


class BestShotBuffer:
    """
    Captures best resolition of the object
    """

    def __init__(self):
        # {track_id: (image_crop, pixel_area)}
        self.buffer = {}

    def update(self, track_id, crop):
        if crop.size == 0:
            return
        area = crop.shape[0] * crop.shape[1]

        # new vehicle or it is closer
        if track_id not in self.buffer or area > self.buffer[track_id][1]:
            self.buffer[track_id] = (crop, area)

    def get_best_shot(self, track_id):
        if track_id in self.buffer:
            return self.buffer[track_id][0]
        return None

    def clear(self, track_id):
        if track_id in self.buffer:
            del self.buffer[track_id]


def main():
    if not os.path.exists(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR)

    detector = RTDETRDetector()
    geometry = MLXGeometryEngine(focal_length=1200)

    tracker = sv.ByteTrack(frame_rate=30)
    buffer = BestShotBuffer()

    print("Loading OCR")
    reader = easyocr.Reader(["en"], gpu=True)

    conn = sqlite3.connect("mobile_trap.db")
    cursor = conn.cursor()

    cursor.execute("""
                        create table if not exists violations (
                            id integer primary key, timestamp text,
                            tracK_id int, abs_speed real, rel_speed real,
                            plate text, dist_m real, img_path text
                        )
                    """)

    conn.commit()

    cap = cv2.VideoCapture(VIDEO_SOURCE)

    track_state = {}
    processed_ids = set()

    print(f"Running SPEED TRAP @ {HOST_SPEED_KMPH} km/h")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # detect and track
        det_result = detector.detect(frame)
        detections = sv.Detections(
            xyxy=det_result["boxes"],
            confidence=det_result["scores"],
            class_id=det_result["class_ids"],
        )

        detections = tracker.update_with_detections(detections)

        # vechile geometry
        distances, laterals = geometry.calculate_depth_and_position(detections.xyxy)

        labels = []

        for i, track_id in enumerate(detections.tracker_id):
            current_dist = distances[i]
            current_time = time.time()

            # take best shot
            if current_dist < 40.0:
                x1, y1, x2, y2 = map(int, detections.xyxy[i])
                crop = frame[max(0, y1) : y2, max(0, x1) : x2]
                buffer.update(track_id, crop)

            # guess speed
            abs_speed_kmph = 0.0

            if track_id in track_state:
                prev_dist, prev_time = track_state[track_id]

                delta_dist = current_dist - prev_dist
                delta_time = current_time - prev_time

                if delta_time > 0:
                    rel_speed_mps = delta_dist / delta_time
                    rel_speed_kmph = rel_speed_mps * 3.6

                    # requires better approach as host vehicle speed is clearly dynamic
                    abs_speed_kmph = HOST_SPEED_KMPH + rel_speed_kmph

                    # rather than speed limit, track car anyway
                    # if abs_speed_kmph > SPEED_LIMIT_KMPH and track_id not in processed_ids:

                    # car is close
                    if current_dist < CAPTURE_LINE_METERS:
                        print(f"processing {track_id} | speed: {abs_speed_kmph:.0f}")

                        # fetch best crop
                        best_crop = buffer.get_best_shot(track_id)

                        if best_crop is not None:
                            # run ocr
                            gray = cv2.cvtColor(best_crop, cv2.COLOR_BGR2GRAY)
                            ocr_res = reader.readtext(gray, detail=0)
                            plate = " ".join(ocr_res).upper() if ocr_res else "UKNW"

                            # log
                            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
                            img_path = f"{OUTPUT_DIR}/car_{track_id}_{ts}.jpg"
                            cv2.imwrite(img_path, best_crop)

                            cursor.execute(
                                "insert into violations values (NULL, ?,?,?,?,?,?,?)",
                                (
                                    ts,
                                    track_id,
                                    round(abs_speed_kmph, 1),
                                    round(rel_speed_kmph, 1),
                                    plate,
                                    round(current_dist, 1),
                                    img_path,
                                ),
                            )

                            conn.commit()
                            print(f"{plate} @ {abs_speed_kmph} km/h")

            track_state[track_id] = (current_dist, current_time)
            labels.append(f"#{track_id} {abs_speed_kmph:.0f}km/h ({current_dist:.1f}m)")

        # visuals
        annotated_frame = sv.BoxAnnotator().annotate(
            frame.copy(), detections=detections
        )
        annotated_frame = sv.LabelAnnotator().annotate(
            annotated_frame, detections=detections, labels=labels
        )

        cv2.imshow("VeloTrax", annotated_frame)
        if cv2.waitKey(1) == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
