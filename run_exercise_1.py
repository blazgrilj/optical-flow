import numpy as np
import cv2
import matplotlib.pyplot as plt
import time
from ex1_utils import rotate_image, show_flow
from of_methods import lucas_kanade, horn_schunck, lucas_kanade_with_harris, horn_schunck_with_lucas

# Create two random images and rotate the second one by 1 degree 
im1 = np.random.rand(200, 200).astype(np.float32)
im2 = im1.copy()
im2 = rotate_image(im1, -1)

U_lk, V_lk = lucas_kanade(im1, im2, 25)
U_hs, V_hs = horn_schunck(im1, im2, 1000, 0.5)

fig, axes = plt.subplots(3, 2, figsize=(8, 8))

for ax in axes.flatten():
    ax.set_xticks([])
    ax.set_yticks([])

axes[0, 0].imshow(im1)
axes[0, 1].imshow(im2)
show_flow(U_lk, V_lk, axes[1, 0], type='angle')
show_flow(U_lk, V_lk, axes[1, 1], type='field', set_aspect=True)
show_flow(U_hs, V_hs, axes[2, 0], type='angle')
show_flow(U_hs, V_hs, axes[2, 1], type='field', set_aspect=True)
plt.tight_layout()
plt.show()

# Load two images from the collision dataset and compute the optical flow using Lucas-Kanade and Horn-Schunck
im1 = cv2.imread('./collision/00000001.jpg', cv2.IMREAD_GRAYSCALE).astype(np.float32)
im2 = cv2.imread('./collision/00000002.jpg', cv2.IMREAD_GRAYSCALE).astype(np.float32)

U_lk, V_lk = lucas_kanade(im1, im2, 25)
U_hs, V_hs = horn_schunck(im1, im2, 1000, 100)

fig, axes = plt.subplots(3, 2, figsize=(8, 8))

for ax in axes.flatten():
    ax.set_xticks([])
    ax.set_yticks([])

axes[0, 0].imshow(im1)
axes[0, 1].imshow(im2)
show_flow(U_lk, V_lk, axes[1, 0], type='angle')
show_flow(U_lk, V_lk, axes[1, 1], type='field', set_aspect=True)
show_flow(U_hs, V_hs, axes[2, 0], type='angle')
show_flow(U_hs, V_hs, axes[2, 1], type='field', set_aspect=True)
plt.tight_layout()
plt.show()

# Load two images from the custom dataset and compute the optical flow using Lucas-Kanade and Horn-Schunck
im1 = cv2.imread('./other/01.png', cv2.IMREAD_GRAYSCALE).astype(np.float32)
im2 = cv2.imread('./other/02.png', cv2.IMREAD_GRAYSCALE).astype(np.float32)
im1 = cv2.resize(im1, (500, 400))
im2 = cv2.resize(im2, (500, 400))

U_lk, V_lk = lucas_kanade(im1, im2, 25)
#U_lkh, V_lkh = lucas_kanade_with_harris(im1, im2, 25)
U_hs, V_hs = horn_schunck(im1, im2, 1000, 500)

fig, axes = plt.subplots(3, 2, figsize=(8, 8))

for ax in axes.flatten():
    ax.set_xticks([])
    ax.set_yticks([])

axes[0, 0].imshow(im1)
axes[0, 1].imshow(im2)
show_flow(U_lk, V_lk, axes[1, 0], type='angle')
show_flow(U_lk, V_lk, axes[1, 1], type='field', set_aspect=True)
show_flow(U_hs, V_hs, axes[2, 0], type='angle')
show_flow(U_hs, V_hs, axes[2, 1], type='field', set_aspect=True)
plt.tight_layout()
plt.show()

# Load two images from the custom dataset and compute the optical flow using Lucas-Kanade and Horn-Schunck
im1 = cv2.imread('./other/godfather1.png', cv2.IMREAD_GRAYSCALE).astype(np.float32)
im2 = cv2.imread('./other/godfather2.png', cv2.IMREAD_GRAYSCALE).astype(np.float32)
im1 = cv2.resize(im1, (500, 271))
im2 = cv2.resize(im2, (500, 271))

U_lk, V_lk = lucas_kanade(im1, im2, 25)
#U_lkh, V_lkh = lucas_kanade_with_harris(im1, im2, 25)
U_hs, V_hs = horn_schunck(im1, im2, 1000, 100)

fig, axes = plt.subplots(3, 2, figsize=(8, 8))

for ax in axes.flatten():
    ax.set_xticks([])
    ax.set_yticks([])

axes[0, 0].imshow(im1)
axes[0, 1].imshow(im2)
show_flow(U_lk, V_lk, axes[1, 0], type='angle')
show_flow(U_lk, V_lk, axes[1, 1], type='field', set_aspect=True)
show_flow(U_hs, V_hs, axes[2, 0], type='angle')
show_flow(U_hs, V_hs, axes[2, 1], type='field', set_aspect=True)
plt.tight_layout()
plt.show()

# Load two images from the custom dataset and compute the optical flow using Lucas-Kanade without Harris response and with Harris reponse
im1 = cv2.imread('./other/01.png', cv2.IMREAD_GRAYSCALE).astype(np.float32)
im2 = cv2.imread('./other/02.png', cv2.IMREAD_GRAYSCALE).astype(np.float32)
im1 = cv2.resize(im1, (500, 400))
im2 = cv2.resize(im2, (500, 400))

U_lk, V_lk = lucas_kanade(im1, im2, 25)
U_lkh, V_lkh = lucas_kanade_with_harris(im1, im2, 25)

fig, axes = plt.subplots(2, 2, figsize=(8, 8))

for ax in axes.flatten():
    ax.set_xticks([])
    ax.set_yticks([])

show_flow(U_lk, V_lk, axes[0, 0], type='angle')
show_flow(U_lk, V_lk, axes[0, 1], type='field', set_aspect=True)
show_flow(U_lkh, V_lkh, axes[1, 0], type='angle')
show_flow(U_lkh, V_lkh, axes[1, 1], type='field', set_aspect=True)
plt.tight_layout()
plt.show()

# Load two images from the custom dataset and compute the optical flow using Lucas-Kanade with small neighborhood and large neighborhood
im1 = cv2.imread('./other/01.png', cv2.IMREAD_GRAYSCALE).astype(np.float32)
im2 = cv2.imread('./other/02.png', cv2.IMREAD_GRAYSCALE).astype(np.float32)
im1 = cv2.resize(im1, (500, 400))
im2 = cv2.resize(im2, (500, 400))

U_lk, V_lk = lucas_kanade_with_harris(im1, im2, 25)
U_lkh, V_lkh = lucas_kanade_with_harris(im1, im2, 50)


fig, axes = plt.subplots(2, 2, figsize=(8, 4))

for ax in axes.flatten():
    ax.set_xticks([])
    ax.set_yticks([])

show_flow(U_lk, V_lk, axes[0, 0], type='angle')
show_flow(U_lk, V_lk, axes[0, 1], type='field', set_aspect=True)
show_flow(U_lkh, V_lkh, axes[1, 0], type='angle')
show_flow(U_lkh, V_lkh, axes[1, 1], type='field', set_aspect=True)
plt.tight_layout()
plt.show()

# Load two images from the custom dataset and compute the optical flow using Horn-Schunck with small lambda and large lambda
im1 = cv2.imread('./other/godfather1.png', cv2.IMREAD_GRAYSCALE).astype(np.float32)
im2 = cv2.imread('./other/godfather2.png', cv2.IMREAD_GRAYSCALE).astype(np.float32)
im1 = cv2.resize(im1, (500, 271))
im2 = cv2.resize(im2, (500, 271))

U_lk, V_lk = horn_schunck_with_lucas(im1, im2, 1000, 10)
U_lkh, V_lkh = horn_schunck_with_lucas(im1, im2, 1000, 100)

fig, axes = plt.subplots(2, 2, figsize=(8, 4))

for ax in axes.flatten():
    ax.set_xticks([])
    ax.set_yticks([])

show_flow(U_lk, V_lk, axes[0, 0], type='angle')
show_flow(U_lk, V_lk, axes[0, 1], type='field', set_aspect=True)
show_flow(U_lkh, V_lkh, axes[1, 0], type='angle')
show_flow(U_lkh, V_lkh, axes[1, 1], type='field', set_aspect=True)
plt.tight_layout()
plt.show()

# Load two images from the collision dataset and compare the runtime of Horn-Schunck and Horn-Schunck with Lucas-Kanade
im1 = cv2.imread('./collision/00000001.jpg', cv2.IMREAD_GRAYSCALE).astype(np.float32)
im2 = cv2.imread('./collision/00000002.jpg', cv2.IMREAD_GRAYSCALE).astype(np.float32)

start = time.time()
U_hs1, V_hs1 = horn_schunck(im1, im2, 1000, 100)
end = time.time()
print("Horn-Schunck took", end-start, "seconds")
start = time.time()
U_hs2, V_hs2 = horn_schunck_with_lucas(im1, im2, 1000, 100)
end = time.time()
print("Horn-Schunck with Lucas-Kanade took", end-start, "seconds")

fig, axes = plt.subplots(3, 2, figsize=(12, 10))

axes[0, 0].imshow(im1, cmap='gray')
axes[0, 1].imshow(im2, cmap='gray')
show_flow(U_hs1, V_hs1, axes[1, 0], type='angle')
show_flow(U_hs1, V_hs1, axes[1, 1], type='field', set_aspect=True)
show_flow(U_hs2, V_hs2, axes[2, 0], type='angle')
show_flow(U_hs2, V_hs2, axes[2, 1], type='field', set_aspect=True)
plt.tight_layout()
plt.suptitle("Lucas-Kanade vs. Horn-Schunck Optical Flow", fontsize=16, y=1.02)
plt.show()