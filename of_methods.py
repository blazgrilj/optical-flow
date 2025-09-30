from ex1_utils import *
import cv2
import numpy as np

def lucas_kanade(im1, im2, N):
    im1 = gausssmooth(im1, 1.5)   
    im2 = gausssmooth(im2, 1.5)
    It = im2 - im1
    
    Ix1, Iy1 = gaussderiv(im1, 1)
    Ix2, Iy2 = gaussderiv(im2, 1)

    Ix = (Ix1 + Ix2) / 2
    Iy = (Iy1 + Iy2) / 2

    kernel = np.ones((N, N))
    Ixx = cv2.filter2D(Ix**2, -1, kernel)
    Iyy = cv2.filter2D(Iy**2, -1, kernel)
    Ixy = cv2.filter2D(Ix * Iy, -1, kernel)
    Ixt = cv2.filter2D(Ix * It, -1, kernel)
    Iyt = cv2.filter2D(Iy * It, -1, kernel)

    D = (Ixx * Iyy) - (Ixy ** 2)
    
    U = -(Iyy * Ixt - Ixy * Iyt) / D
    V = -(Ixx * Iyt - Ixy * Ixt) / D
    
    return U, V

def lucas_kanade_with_harris(im1, im2, N):
    im1 = gausssmooth(im1, 1.5)   
    im2 = gausssmooth(im2, 1.5)
    It = im2 - im1
    
    Ix1, Iy1 = gaussderiv(im1, 1)
    Ix2, Iy2 = gaussderiv(im2, 1)

    Ix = (Ix1 + Ix2) / 2
    Iy = (Iy1 + Iy2) / 2

    kernel = np.ones((N, N))
    Ixx = cv2.filter2D(Ix**2, -1, kernel)
    Iyy = cv2.filter2D(Iy**2, -1, kernel)
    Ixy = cv2.filter2D(Ix * Iy, -1, kernel)
    Ixt = cv2.filter2D(Ix * It, -1, kernel)
    Iyt = cv2.filter2D(Iy * It, -1, kernel)

    D = (Ixx * Iyy) - (Ixy ** 2)
    k = 0.04
    threshold = 0.1
    harris_response = D - k * ((Ixx + Iyy) ** 2)

    U = -(Iyy * Ixt - Ixy * Iyt) / D
    V = -(Ixx * Iyt - Ixy * Ixt) / D

    U[harris_response < threshold] = 0
    V[harris_response < threshold] = 0
    
    return U, V

def horn_schunck(im1, im2, n_iters, lmbd):
    U = np.zeros(im1.shape)
    V = np.zeros(im2.shape)
    Ld = np.array([[0, 1/4, 0], [1/4, 0, 1/4], [0, 1/4, 0]])

    im1 = gausssmooth(im1, 1.5)   
    im2 = gausssmooth(im2, 1.5)
    It = im2 - im1
    
    Ix1, Iy1 = gaussderiv(im1, 1)
    Ix2, Iy2 = gaussderiv(im2, 1)

    Ix = (Ix1 + Ix2) / 2
    Iy = (Iy1 + Iy2) / 2

    for i in range(n_iters):
        Ua = cv2.filter2D(U, -1, Ld)
        Va = cv2.filter2D(V, -1, Ld)
        P = Ix * Ua + Iy * Va + It
        D = lmbd + Ix ** 2 + Iy ** 2
        U = Ua - Ix * (P / D)
        V = Va - Iy * (P / D)

    return U, V


def horn_schunck_with_lucas(im1, im2, n_iters, lmbd):
    U, V = lucas_kanade_with_harris(im1, im2, 25)
    Ld = np.array([[0, 1/4, 0], [1/4, 0, 1/4], [0, 1/4, 0]])

    im1 = gausssmooth(im1, 1.5)   
    im2 = gausssmooth(im2, 1.5)
    It = im2 - im1
    
    Ix1, Iy1 = gaussderiv(im1, 1)
    Ix2, Iy2 = gaussderiv(im2, 1)

    Ix = (Ix1 + Ix2) / 2
    Iy = (Iy1 + Iy2) / 2

    for i in range(n_iters):
        Ua = cv2.filter2D(U, -1, Ld)
        Va = cv2.filter2D(V, -1, Ld)
        P = Ix * Ua + Iy * Va + It
        D = lmbd + Ix ** 2 + Iy ** 2
        U = Ua - Ix * (P / D)
        V = Va - Iy * (P / D)

    return U, V