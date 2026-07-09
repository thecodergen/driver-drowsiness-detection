import numpy as np

def calculate_mar(mouth_points):
    """
    Calculates the Mouth Aspect Ratio (MAR).
    
    Formula:
    MAR = (||p2 - p8|| + ||p3 - p7|| + ||p4 - p6||) / (2.0 * ||p1 - p5||)
    
    Parameters:
    mouth_points (list or np.ndarray): 8 coordinates representing the inner lip landmarks.
                                       Format: [p1, p2, p3, p4, p5, p6, p7, p8]
                                       Where:
                                       - p1, p5 are corners (left, right)
                                       - p2, p3, p4 are top lip points (left-to-right)
                                       - p6, p7, p8 are bottom lip points (right-to-left)
    
    Returns:
    float: The calculated Mouth Aspect Ratio.
    """
    if len(mouth_points) < 8:
        return 0.0

    # Convert to numpy array for easier vector operations
    pts = np.array(mouth_points)

    # Compute Euclidean distances between vertical lip landmarks
    a = np.linalg.norm(pts[1] - pts[7]) # Left vertical
    b = np.linalg.norm(pts[2] - pts[6]) # Center vertical
    c = np.linalg.norm(pts[3] - pts[5]) # Right vertical

    # Compute Euclidean distance between horizontal corner landmarks
    d = np.linalg.norm(pts[0] - pts[4])

    # Avoid division by zero
    if d == 0:
        return 0.0

    # Calculate MAR
    mar = (a + b + c) / (2.0 * d)
    return float(mar)
