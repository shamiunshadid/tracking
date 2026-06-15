# import cv2
# import mediapipe as mp
# from mediapipe import solutions
# from mediapipe.framework.formats import landmark_pb2
# import time

# # Tasks API imports
# BaseOptions = mp.tasks.BaseOptions
# HandLandmarker = mp.tasks.vision.HandLandmarker
# HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
# VisionRunningMode = mp.tasks.vision.RunningMode

# STREAM_URL = "http://192.168.0.107:8080/video"

# # 21 landmark connections — knuckles, fingertips, wrist
# HAND_CONNECTIONS = solutions.hands.HAND_CONNECTIONS


# def draw_landmarks(frame, detection_result):
#     hand_landmarks_list = detection_result.hand_landmarks
#     handedness_list = detection_result.handedness

#     for idx, hand_landmarks in enumerate(hand_landmarks_list):

#         # Get left or right label
#         hand_label = handedness_list[idx][0].display_name

#         # Build a landmark proto — needed for MediaPipe's drawing utility
#         proto = landmark_pb2.NormalizedLandmarkList()
#         proto.landmark.extend([
#             landmark_pb2.NormalizedLandmark(x=lm.x, y=lm.y, z=lm.z)
#             for lm in hand_landmarks
#         ])

#         # Draw the dots and connecting lines
#         solutions.drawing_utils.draw_landmarks(
#             frame,
#             proto,
#             HAND_CONNECTIONS,
#             solutions.drawing_styles.get_default_hand_landmarks_style(),
#             solutions.drawing_styles.get_default_hand_connections_style()
#         )

#         # Get wrist position (landmark 0) to place the label
#         wrist = hand_landmarks[0]
#         h, w, _ = frame.shape
#         wrist_x = int(wrist.x * w)
#         wrist_y = int(wrist.y * h)

#         cv2.putText(frame, hand_label, (wrist_x - 30, wrist_y - 15),
#                     cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)


# # Setup
# options = HandLandmarkerOptions(
#     base_options=BaseOptions(model_asset_path='hand_landmarker.task'),
#     running_mode=VisionRunningMode.VIDEO,
#     num_hands=2,
#     min_hand_detection_confidence=0.5,
#     min_hand_presence_confidence=0.5,
#     min_tracking_confidence=0.5
# )

# cap = cv2.VideoCapture(STREAM_URL)

# if not cap.isOpened():
#     print("Could not connect to stream.")
#     exit()

# print("Connected! Press 'q' to quit.")

# with HandLandmarker.create_from_options(options) as landmarker:
#     while True:
#         ret, frame = cap.read()
#         if not ret:
#             break

#         frame = cv2.resize(frame, (640, 360))

#         rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
#         mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

#         timestamp_ms = int(time.time() * 1000)
#         result = landmarker.detect_for_video(mp_image, timestamp_ms)

#         if result.hand_landmarks:
#             draw_landmarks(frame, result)

#         cv2.imshow("Hand Tracker", frame)

#         if cv2.waitKey(1) & 0xFF == ord('q'):
#             break

# cap.release()
# cv2.destroyAllWindows()




import cv2
import mediapipe as mp
import time

# Tasks API imports
BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

# coming from the phone's IP camera, generally it's same but if different change it accoring to it
STREAM_URL = "http://192.168.0.107:8080/video"

# 21 landmark connections defined manually
# Each tuple is (start_index, end_index)
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),        # Thumb
    (0, 5), (5, 6), (6, 7), (7, 8),        # Index finger
    (0, 9), (9, 10), (10, 11), (11, 12),   # Middle finger
    (0, 13), (13, 14), (14, 15), (15, 16), # Ring finger
    (0, 17), (17, 18), (18, 19), (19, 20), # Pinky
    (5, 9), (9, 13), (13, 17)              # Palm
]


def draw_landmarks(frame, detection_result):
    h, w, _ = frame.shape
    hand_landmarks_list = detection_result.hand_landmarks
    handedness_list = detection_result.handedness

    for idx, hand_landmarks in enumerate(hand_landmarks_list):

        # Convert normalized (0.0-1.0) coordinates to pixel coordinates
        points = []
        for lm in hand_landmarks:
            px = int(lm.x * w)
            py = int(lm.y * h)
            points.append((px, py))

        # Draw connection lines first (so dots appear on top)
        for start, end in HAND_CONNECTIONS:
            cv2.line(frame, points[start], points[end], (0, 200, 255), 2)

        # Draw a dot on each of the 21 landmarks
        for point in points:
            cv2.circle(frame, point, 5, (255, 255, 255), -1)
            cv2.circle(frame, point, 3, (0, 150, 255), -1)

        # Label left or right hand above the wrist (landmark 0)
        hand_label = handedness_list[idx][0].display_name
        wrist = points[0]
        cv2.putText(frame, hand_label, (wrist[0] - 30, wrist[1] - 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)


# Setup
options = HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path='hand_landmarker.task'),
    running_mode=VisionRunningMode.VIDEO,
    num_hands=2,
    min_hand_detection_confidence=0.5,
    min_hand_presence_confidence=0.5,
    min_tracking_confidence=0.5
)

cap = cv2.VideoCapture(STREAM_URL)

if not cap.isOpened():
    print("Could not connect to stream.")
    exit()

print("Connected! Press 'q' to quit.")

with HandLandmarker.create_from_options(options) as landmarker:
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # resize the frame accoring to your need.
        frame = cv2.resize(frame, (640, 360))

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        timestamp_ms = int(time.time() * 1000)
        result = landmarker.detect_for_video(mp_image, timestamp_ms)

        if result.hand_landmarks:
            draw_landmarks(frame, result)

        cv2.imshow("Hand Tracker", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()