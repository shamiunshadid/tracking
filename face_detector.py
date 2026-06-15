# import cv2
# import mediapipe as mp
# # Replace with the IP shown in your IP Webcam app
# stream_url = "http://192.168.0.107:8080/video"

# cap = cv2.VideoCapture(stream_url)

# if not cap.isOpened():
#     print("Could not connect to stream. Check the IP and make sure the app is running.")
#     exit()

# # Setup
# mp_face = mp.solutions.face_detection
# mp_draw = mp.solutions.drawing_utils
# face_detector = mp_face.FaceDetection(min_detection_confidence=0.7)

# print("Connected! Press 'q' to quit.")

# while True:
#     ret, frame = cap.read()

#     if not ret:
#         print("Failed to grab frame.")
#         break

#     # Resize to whatever you want
#     frame = cv2.resize(frame, (640, 360))
    
    
#     # MediaPipe needs RGB, OpenCV gives BGR — so convert
#     rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
#     result = face_detector.process(rgb)

#     # If faces found, draw boxes
#     if result.detections:
#         for face in result.detections:
#             mp_draw.draw_detection(frame, face)
    
#     cv2.imshow("Phone Camera", frame)

#     # Press 'q' to close the window
#     if cv2.waitKey(1) & 0xFF == ord('q'):
#         break

# cap.release()
# cv2.destroyAllWindows()






import cv2
import mediapipe as mp
import time

# New Tasks API imports
BaseOptions = mp.tasks.BaseOptions
FaceDetector = mp.tasks.vision.FaceDetector
FaceDetectorOptions = mp.tasks.vision.FaceDetectorOptions
VisionRunningMode = mp.tasks.vision.RunningMode

# coming from the phone's IP camera, generally it's same but if different change it accoring to it
stream_url = "http://192.168.0.107:8080/video"
cap = cv2.VideoCapture(stream_url)

if not cap.isOpened():
    print("Could not connect to stream.")
    exit()

# Setup detector with VIDEO mode (best for live frames)
options = FaceDetectorOptions(
    base_options=BaseOptions(model_asset_path='face_detector.tflite'),
    running_mode=VisionRunningMode.VIDEO,
    min_detection_confidence=0.5
)

print("Connected! Press 'q' to quit.")

with FaceDetector.create_from_options(options) as detector:
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # resize the frame accoring to your need.
        frame = cv2.resize(frame, (640, 360))

        # Convert to RGB and wrap in MediaPipe Image
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        # Detect — VIDEO mode needs a timestamp in milliseconds
        timestamp_ms = int(time.time() * 1000)
        result = detector.detect_for_video(mp_image, timestamp_ms)

        # Draw boxes for each detected face
        for detection in result.detections:
            bbox = detection.bounding_box
            x, y, w, h = bbox.origin_x, bbox.origin_y, bbox.width, bbox.height
            score = detection.categories[0].score

            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.putText(frame, f"Face {score:.2f}", (x, y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

        cv2.imshow("Face Tracking", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()