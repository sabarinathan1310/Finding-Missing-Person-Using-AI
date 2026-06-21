import cv2
import face_recognition
import numpy as np

FACE_MATCH_TOLERANCE = 0.6

#---------------- CREATE FACE ENCODING ----------------

def encode_face(image_path):

    image = face_recognition.load_image_file(image_path)

    face_locations = face_recognition.face_locations(
        image,
        number_of_times_to_upsample=1,
        model="hog"
    )

    if len(face_locations) != 1:
        return None

    encoding = face_recognition.face_encodings(
        image,
        face_locations
)[0]

    return encoding
#---------------- PROCESS CAMERA FRAME ----------------

def process_frame(frame):
    locations, encodings = _detect_faces(frame, scale=0.5)

    if len(encodings) == 0:
        locations, encodings = _detect_faces(frame, scale=1.0)

    return locations, encodings


def _detect_faces(frame, scale):
    if scale != 1.0:
        image = cv2.resize(frame, (0, 0), fx=scale, fy=scale)
    else:
        image = frame

    rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    face_locations = face_recognition.face_locations(
        rgb_image,
        number_of_times_to_upsample=1,
        model="hog"
    )

    encodings = face_recognition.face_encodings(
        rgb_image,
        face_locations
    )

    if scale != 1.0:
        face_locations = [
            (
                int(top / scale),
                int(right / scale),
                int(bottom / scale),
                int(left / scale)
            )
            for top, right, bottom, left in face_locations
        ]

    return face_locations, encodings
#---------------- MATCH FACE ----------------
def match_face(face_encoding, known_encodings, known_persons):

    if len(known_encodings) == 0:
        return None, None

    face_distances = face_recognition.face_distance(
    known_encodings,
    face_encoding
)

    best_match_index = np.argmin(face_distances)

    if face_distances[best_match_index] < FACE_MATCH_TOLERANCE:

        confidence = 1 - face_distances[best_match_index]

        return known_persons[best_match_index], confidence

    return None, None
#---------------- DRAW DETECTIONS ----------------
def draw_results(frame, locations, names):

    for (top, right, bottom, left), name in zip(locations, names):

        cv2.rectangle(
        frame,
        (left, top),
        (right, bottom),
        (0, 255, 0),
        2
    )

        cv2.putText(
        frame,
        name,
        (left, top - 10),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 0),
        2
    )

    return frame
