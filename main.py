import numpy as np
import matplotlib.pyplot as plt

# ============================================================
# Interpolations
# ============================================================

def nearest_neighbor(I, x, y):
    """Interpolation nearest neighbor"""
    x_nn = int(round(x))
    y_nn = int(round(y))
    if 0 <= x_nn < I.shape[1] and 0 <= y_nn < I.shape[0]:
        return I[y_nn, x_nn]
    return 0

def bilinear_interpolation(I, x, y):
    """Interpolation bilinéaire"""
    x0 = int(np.floor(x))
    y0 = int(np.floor(y))
    x1 = x0 + 1
    y1 = y0 + 1

    if x0 < 0 or y0 < 0 or x1 >= I.shape[1] or y1 >= I.shape[0]:
        return 0

    dx = x - x0
    dy = y - y0

    return ((1-dx)*(1-dy)*I[y0, x0] +
            dx*(1-dy)*I[y0, x1] +
            (1-dx)*dy*I[y1, x0] +
            dx*dy*I[y1, x1])

# ============================================================
# Warp inverse générique
# ============================================================

def warp_inverse(I, T_inv, out_shape, method='nn'):
    h, w = out_shape
    I_out = np.zeros((h, w))
    for y in range(h):
        for x in range(w):
            xs, ys = T_inv(x, y)
            if method == 'nn':
                I_out[y, x] = nearest_neighbor(I, xs, ys)
            else:
                I_out[y, x] = bilinear_interpolation(I, xs, ys)
    return I_out

# ============================================================
# Image synthétique
# ============================================================

I = np.array([
    [0,0,1,0,0],
    [0,0,1,0,0],
    [1,1,1,1,1],
    [0,0,1,0,0],
    [0,0,1,0,0]
])

plt.figure()
plt.imshow(I, cmap='gray')
plt.title("Image originale")
plt.colorbar()
plt.show()

# ============================================================
# Exercice 1 – Translation inverse NN
# ============================================================

tx, ty = 3, 2
Tinv_translation = lambda x, y: (x - tx, y - ty)
I_trans = warp_inverse(I, Tinv_translation, (5,5), method='nn')

plt.figure()
plt.imshow(I_trans, cmap='gray')
plt.title("Translation inverse (NN)")
plt.colorbar()
plt.show()

# ============================================================
# Exercice 2 – Zoom isotrope
# ============================================================

scale = 2
Tinv_zoom = lambda x, y: (x/scale, y/scale)
I_zoom_nn = warp_inverse(I, Tinv_zoom, (10,10), method='nn')
I_zoom_bi = warp_inverse(I, Tinv_zoom, (10,10), method='bilinear')

plt.figure(figsize=(10,4))
plt.subplot(1,2,1)
plt.imshow(I_zoom_nn, cmap='gray')
plt.title("Zoom x2 - NN")
plt.colorbar()

plt.subplot(1,2,2)
plt.imshow(I_zoom_bi, cmap='gray')
plt.title("Zoom x2 - Bilinéaire")
plt.colorbar()
plt.show()

# ============================================================
# Exercice 3 – Rotation 45° autour du centre
# ============================================================

theta = np.deg2rad(45)
cx, cy = 2, 2  # centre de l'image
Rinv = np.array([
    [ np.cos(-theta), -np.sin(-theta)],
    [ np.sin(-theta),  np.cos(-theta)]
])

def Tinv_rotation(x, y):
    p = np.array([x - cx, y - cy])
    ps = Rinv @ p
    return ps[0] + cx, ps[1] + cy

I_rot_nn = warp_inverse(I, Tinv_rotation, (5,5), method='nn')
I_rot_bi = warp_inverse(I, Tinv_rotation, (5,5), method='bilinear')

plt.figure(figsize=(10,4))
plt.subplot(1,2,1)
plt.imshow(I_rot_nn, cmap='gray')
plt.title("Rotation 45° - NN")
plt.colorbar()
plt.subplot(1,2,2)
plt.imshow(I_rot_bi, cmap='gray')
plt.title("Rotation 45° - Bilinéaire")
plt.colorbar()
plt.show()

# ============================================================
# Exercice 4 – Transformation affine
# ============================================================

A = np.array([[1, 0.2],[0.1, 1]])
b = np.array([1,0])
A_inv = np.linalg.inv(A)

def Tinv_affine(x, y):
    p = np.array([x, y]) - b
    ps = A_inv @ p
    return ps[0], ps[1]

I_aff = warp_inverse(I, Tinv_affine, (5,5), method='bilinear')

plt.figure()
plt.imshow(I_aff, cmap='gray')
plt.title("Transformation affine (bilinéaire)")
plt.colorbar()
plt.show()

# ============================================================
# Convolution 2D
# ============================================================

def conv2d(I, K):
    kh, kw = K.shape
    pad_h, pad_w = kh//2, kw//2
    Ipad = np.pad(I, ((pad_h,pad_h),(pad_w,pad_w)), 'constant')
    out = np.zeros_like(I, dtype=float)
    for y in range(I.shape[0]):
        for x in range(I.shape[1]):
            out[y,x] = np.sum(Ipad[y:y+kh, x:x+kw] * K)
    return out

# ============================================================
# Partie 2 – Sobel
# ============================================================

Dx = np.array([-1,0,1])
Sy = np.array([[1],[2],[1]])
Sobelx = Sy @ Dx.reshape(1,3)
Sobely = Sobelx.T

# ============================================================
# Partie 3 – Image bruitée
# ============================================================

M = np.array([
    [10,10,100,100,100],
    [10,12,100,102,100],
    [10,10,100,100,100],
    [10,10,100,100,100],
    [10,10,100,100,100]
])

Gx = conv2d(M, Sobelx)
Gy = conv2d(M, Sobely)
magnitude = np.sqrt(Gx**2 + Gy**2)
orientation = np.arctan(Gy/(Gx+1e-8))

plt.figure(figsize=(12,4))
plt.subplot(1,3,1)
plt.imshow(Gx, cmap='gray'); plt.title("Gx"); plt.colorbar()
plt.subplot(1,3,2)
plt.imshow(Gy, cmap='gray'); plt.title("Gy"); plt.colorbar()
plt.subplot(1,3,3)
plt.imshow(magnitude, cmap='gray'); plt.title("Magnitude"); plt.colorbar()
plt.show()

# ============================================================
# Exercice 9 – Robustesse au bruit
# ============================================================

sigma = 5
M_noisy = M + np.random.normal(0, sigma, M.shape)

Gx_simple = conv2d(M_noisy, Dx.reshape(1,3))
Gx_sobel = conv2d(M_noisy, Sobelx)

plt.figure()
plt.imshow(M_noisy, cmap='gray')
plt.title("Image bruitée σ²=25")
plt.colorbar()
plt.show()

print("Variance gradient simple :", np.var(Gx_simple))
print("Variance gradient Sobel :", np.var(Gx_sobel))
