import numpy as np

def calculate_ear(eye_points):
    """
    Calculates the Eye Aspect Ratio (EAR).
    
    Formula:
    EAR = (||p2 - p6|| + ||p3 - p5||) / (2.0 * ||p1 - p4||)
    
    Parameters:
    eye_points (list or np.ndarray): 6 coordinates representing the eye landmarks.
                                     Format: [p1, p2, p3, p4, p5, p6]
                                     Each point should be a 2D or 3D coordinate (x, y) or (x, y, z).
    
    Returns:
    float: The calculated Eye Aspect Ratio.
    """
    if len(eye_points) < 6:
        return 0.0

    # Convert to numpy array for easier vector operations
    pts = np.array(eye_points)

    # Compute Euclidean distances between vertical eye landmarks
    a = np.linalg.norm(pts[1] - pts[5])
    b = np.linalg.norm(pts[2] - pts[4])

    # Compute Euclidean distance between horizontal eye landmarks
    c = np.linalg.norm(pts[0] - pts[3])

    # Avoid division by zero
    if c == 0:
        return 0.0

    # Calculate EAR
    ear = (a + b) / (2.0 * c)
    return float(ear)
