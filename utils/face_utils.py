import cv2
import numpy as np

# Landmark Indices for MediaPipe Face Mesh
RIGHT_EYE_INDICES = [33, 160, 158, 133, 153, 144]
LEFT_EYE_INDICES = [362, 385, 387, 263, 373, 380]
INNER_LIP_INDICES = [78, 82, 13, 312, 308, 317, 14, 87]

# 3D Model Points of a generic face for Head Pose Estimation
# Corresponding to landmarks: Nose(4), Chin(152), LeftEyeCorner(33), RightEyeCorner(263), LeftMouthCorner(61), RightMouthCorner(291)
FACE_3D_MODEL_POINTS = np.array([
    (0.0, 0.0, 0.0),             # Nose tip
    (0.0, -330.0, -65.0),        # Chin
    (-225.0, 170.0, -135.0),     # Left eye corner (from driver's perspective, which is image left/right)
    (225.0, 170.0, -135.0),      # Right eye corner
    (-150.0, -150.0, -125.0),    # Left mouth corner
    (150.0, -150.0, -125.0)      # Right mouth corner
], dtype=np.float32)

# Face Mesh indices corresponding to the 3D model points
POSE_LANDMARK_INDICES = [4, 152, 33, 263, 61, 291]


def get_landmark_points(landmarks, indices, image_shape):
    """
    Extracts specific landmark points from the face mesh and scales them to image size.
    """
    h, w = image_shape[:2]
    points = []
    for idx in indices:
        landmark = landmarks[idx]
        x = int(landmark.x * w)
        y = int(landmark.y * h)
        z = landmark.z * w  # Scale Z by width to keep units consistent
        points.append(np.array([x, y, z]))
    return np.array(points)


def crop_region(frame, landmark_points, padding=10):
    """
    Crops a rectangular bounding box region around the given landmark points with padding.
    """
    h, w = frame.shape[:2]
    # Remove Z coordinate if present
    pts_2d = landmark_points[:, :2].astype(int)

    x_coords = pts_2d[:, 0]
    y_coords = pts_2d[:, 1]

    x_min = max(0, np.min(x_coords) - padding)
    y_min = max(0, np.min(y_coords) - padding)
    x_max = min(w, np.max(x_coords) + padding)
    y_max = min(h, np.max(y_coords) + padding)

    if (x_max - x_min) <= 0 or (y_max - y_min) <= 0:
        return None

    crop = frame[y_min:y_max, x_min:x_max]
    return crop


def estimate_head_pose(landmarks, image_shape):
    """
    Estimates the driver's head pose (pitch, yaw, roll) using 2D landmarks and 3D face model.
    """
    h, w = image_shape[:2]

    # Extract 2D points from landmarks
    image_points = []
    for idx in POSE_LANDMARK_INDICES:
        landmark = landmarks[idx]
        # We only need 2D for SolvePnP
        x = landmark.x * w
        y = landmark.y * h
        image_points.append([x, y])

    image_points = np.array(image_points, dtype=np.float32)

    # Camera matrix estimation (assuming no lens distortion)
    focal_length = w
    center = (w / 2, h / 2)
    camera_matrix = np.array([
        [focal_length, 0, center[0]],
        [0, focal_length, center[1]],
        [0, 0, 1]
    ], dtype=np.float32)

    dist_coeffs = np.zeros((4, 1))  # Assuming no lens distortion

    # Solve PnP
    success, rotation_vector, translation_vector = cv2.solvePnP(
        FACE_3D_MODEL_POINTS,
        image_points,
        camera_matrix,
        dist_coeffs,
        flags=cv2.SOLVEPNP_ITERATIVE,
    )

    if not success:
        return 0.0, 0.0, 0.0

    # Get rotation matrix from rotation vector
    rotation_matrix, _ = cv2.Rodrigues(rotation_vector)

    # Combine rotation and translation to form projection matrix
    projection_matrix = np.hstack((rotation_matrix, translation_vector))

    # Decompose projection matrix to get Euler angles
    _, _, _, _, _, _, euler_angles = cv2.decomposeProjectionMatrix(projection_matrix)

    # Extract pitch, yaw, roll in degrees
    # euler_angles is typically a (3, 1) array, so extract scalars safely
    try:
        pitch = float(euler_angles[0])
        yaw = float(euler_angles[1])
        roll = float(euler_angles[2])
    except (ValueError, TypeError):
        # If euler_angles contains arrays, flatten and extract
        euler_flat = euler_angles.flatten() if hasattr(euler_angles, 'flatten') else euler_angles
        pitch = float(euler_flat[0]) if len(euler_flat) > 0 else 0.0
        yaw = float(euler_flat[1]) if len(euler_flat) > 1 else 0.0
        roll = float(euler_flat[2]) if len(euler_flat) > 2 else 0.0

    return pitch, yaw, roll


def project_head_direction(landmarks, frame_shape, face_model_points=FACE_3D_MODEL_POINTS, arrow_length=150.0):
    """Project a forward 3D point using solvePnP and return (nose_xy, projected_xy).

    This is useful for drawing a stable head direction vector.
    """
    h, w = frame_shape[:2]

    # Extract 2D points from landmarks for the corresponding pose indices
    image_points = []
    for idx in POSE_LANDMARK_INDICES:
        landmark = landmarks[idx]
        image_points.append([landmark.x * w, landmark.y * h])

    image_points = np.array(image_points, dtype=np.float32)

    focal_length = w
    center = (w / 2, h / 2)
    camera_matrix = np.array([
        [focal_length, 0, center[0]],
        [0, focal_length, center[1]],
        [0, 0, 1]
    ], dtype=np.float32)

    dist_coeffs = np.zeros((4, 1))

    success, rotation_vector, translation_vector = cv2.solvePnP(
        face_model_points,
        image_points,
        camera_matrix,
        dist_coeffs,
        flags=cv2.SOLVEPNP_ITERATIVE,
    )

    if not success:
        return None

    # Nose tip 2D point
    nose_lm = landmarks[4]
    nose_xy = (int(nose_lm.x * w), int(nose_lm.y * h))

    # Forward point in the camera coordinate system
    forward_point_3d = np.array([[0.0], [0.0], [arrow_length]], dtype=np.float32)

    projected, _ = cv2.projectPoints(
        forward_point_3d,
        rotation_vector,
        translation_vector,
        camera_matrix,
        dist_coeffs,
    )

    proj_xy = (int(projected[0][0][0]), int(projected[0][0][1]))
    return nose_xy, proj_xy

