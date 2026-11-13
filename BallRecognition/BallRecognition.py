import numpy as np
import cv2 as cv
import json

data = json.load(open("config.json", "r", encoding="utf-8"))
images = [cv.imread("LeftImage.jpg"), cv.imread("RightImage.jpg")]

# Get Projection Matrices P = K [R | t]

sides = ("Left", "Right")
K = [np.array(data["Intrinsics"][s]) for s in sides]
R = [np.array(data["Extrinsics"][s]["R"]) for s in sides]
t = [np.array(data["Extrinsics"][s]["T"]) for s in sides]

Rt = [np.hstack((R[i], t[i].reshape(3,1))) for i in range(2)]
P = [K[i] @ Rt[i] for i in range(2)]

def ExtractBallFeature(image):
    gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY) # Not "COLOR_RGB2GRAY"
    blurred = cv.GaussianBlur(gray, (5, 5), 1.5)
    
    circles = cv.HoughCircles( # Detects sharp changes in intensity to extract circular features, yes?
        blurred, cv.HOUGH_GRADIENT, dp = 1.2, minDist = 100,
        param1 = 100, param2 = 40, minRadius = 10, maxRadius = 400
    )
    if circles is None: return None

    u, v, r = circles[0,0] # first (most vivid) circle at pixel (u, v) with radius r

    # Isolate the detected area by drawing a slightly smaller filled in white circle over a blacked out image
    mask = np.zeros_like(image)
    cv.circle(mask, (int(u), int(v)), int(0.9 * r), 255, -1)

    orb = cv.ORB_create(nfeatures=1000) # Keep the most vivid keypoints (max 1000)
    keypoints, descriptors = orb.detectAndCompute(gray, mask)
    
    return {"circle": (u, v, r), "keypoints": keypoints, "descriptors": descriptors}

def MatchBallFeatures(featL, featR, ratio = 0.8):
    if featL["descriptors"] is None or featR["descriptors"] is None:
        return np.empty((0,2)), np.empty((0,2))

    matcher = cv.BFMatcher(cv.NORM_HAMMING)

    # Ratio Test
    kNrstNbrs = matcher.knnMatch(featL["descriptors"], featR["descriptors"], k=2) # Get K Nearest Neighbors
    candidates = [p[0] for p in kNrstNbrs if len(p) == 2 and p[0].distance < ratio * p[1].distance] # Ratio Test

    ptsL = np.float32([featL["keypoints"][m.queryIdx].pt for m in candidates])
    ptsR = np.float32([featR["keypoints"][m.trainIdx].pt for m in candidates])

    # RANSAC
    if len(candidates) >= 8:
        F, inliers = cv.findFundamentalMat(ptsL, ptsR, cv.FM_RANSAC, 1.0, 0.99)
        if F is not None:
            keep = inliers.ravel() == 1
            ptsL, ptsR = ptsL[keep], ptsR[keep]

    return ptsL, ptsR

def TriangulateBall(ptsL, ptsR, max_err_px = 2.0):
    points = []
    for uL, uR in zip(ptsL, ptsR):

        # Direct Linear Transformation (DLT) Triangulation
        # (Solve AX = 0 by Singular Value Decomposition (SVD))
        A = np.vstack([uL[0] * P[0][2] - P[0][0],
                       uL[1] * P[0][2] - P[0][1],
                       uR[0] * P[1][2] - P[1][0],
                       uR[1] * P[1][2] - P[1][1]])
        X = np.linalg.svd(A)[-1]
        X = X[:3] / X[3] # Homogenous -> Euclidean

        depthL = (R[0] @ X + t[0])[2]
        depthR = (R[1] @ X + t[1])[2]
        if depthL <= 0 or depthR <= 0: continue

        Proj = [P[i] @ np.append(X, 1.0) for i in range(2)]
        Proj = [p[:2] / p[2] for p in Proj]

        err = max(np.linalg.norm(Proj[0] - uL), np.linalg.norm(Proj[1] - uR))
        if err > max_err_px: continue

        points.append(X)
    return points

def GetBallPose(images, min_points = 5):
    if images[0] is None or images[1] is None:
        raise FileNotFoundError("Couldn't read one of the image files")

    featL, featR = ExtractBallFeature(images[0]), ExtractBallFeature(images[1])
    if featL is None or featR is None: return False, None

    ptsL, ptsR = MatchBallFeatures(featL, featR)
    
    surface = TriangulateBall(ptsL, ptsR)
    if len(surface) < min_points: # very few ORB features, such as for a distant ball
        raise Exception("too few features")
        # Probably want to do this instead, should make function
        # center = TriangulatePoint(np.array(featL["circle"][:2]), np.array(featR["circle"][:2]))

    S = np.median(surface, axis = 0)
    center = S + data["Ball_Radius"] * (S / np.linalg.norm(S))
    return center

BallPresent, BallPose = GetBallPose(images)

if BallPresent:
    print("Position of Ball in Robot Frame (Midpoint of Camera) (in m) (x right, y down, z forward): ")
    print(BallPose)
else:
    raise Exception("Ball Not Found")