"""Estimate small camera transforms from static pixels around the crate field."""
import cv2
import numpy as np

from .vision import Grid


class Registration:
    def __init__(self):
        self.prev = self.points = None
        self.grid = None
        self.last = -1e9

    def update(self, frame, grid, t):
        if t - self.last < .065:
            return None
        self.last = t
        h, w = frame.shape[:2]
        scale = min(1., 640/w)
        gray = cv2.cvtColor(cv2.resize(frame, (round(w*scale), round(h*scale)),
                                      interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
        update = None
        if self.prev is not None and self.points is not None and self.grid is grid and len(self.points) >= 16:
            new, ok, _ = cv2.calcOpticalFlowPyrLK(self.prev, gray, self.points, None, winSize=(23,23), maxLevel=2)
            if new is not None and ok is not None:
                good = ok.ravel().astype(bool)
                a, b = self.points[good,0], new[good,0]
                vectors = b-a
                if len(a) >= 16 and np.median(np.linalg.norm(vectors,axis=1)) >= .55:
                    matrix, inliers = cv2.estimateAffinePartial2D(a, b, method=cv2.RANSAC,
                                                                 ransacReprojThreshold=1.5)
                    if matrix is not None and inliers is not None and inliers.mean() >= .75:
                        support = a[inliers.ravel().astype(bool)]
                        if np.ptp(support[:,0]) >= gray.shape[1]*.32 and np.ptp(support[:,1]) >= gray.shape[0]*.15:
                            corners = np.asarray(grid.corners)
                            pts = cv2.transform((corners * scale)[None], matrix)[0]/scale
                            shift = np.linalg.norm(pts-corners,axis=1).max()
                            if (1 <= shift < .06*w and .97 <= np.linalg.norm(matrix[:,0]) <= 1.03
                                    and abs(matrix[1,0]) < .017 and (pts >= 0).all() and (pts < (w,h)).all()):
                                update = Grid(pts, w, h)
        mask = np.zeros_like(gray)
        gh, gw = gray.shape
        mask[round(.095*gh):round(.75*gh), round(.085*gw):round(.915*gw)] = 255
        hull = cv2.convexHull(np.round(grid.slots*scale).astype(np.int32))
        blocked = np.zeros_like(gray)
        cv2.fillConvexPoly(blocked, hull, 255)
        mask[cv2.dilate(blocked, np.ones((33,33),np.uint8)) > 0] = 0
        self.prev = gray
        self.points = cv2.goodFeaturesToTrack(gray, 100, .02, 6, mask=mask)
        self.grid = update or grid
        return update
