# Trains the infrared estimator: sRGB photo -> log2(NIR / visible luminance) per pixel, from the EPFL RGB-NIR pairs.
# Same target as tools/fit/nirfit.swift (per pair the two exposures are tied on grey pixels) but with spatial context.
import glob, os, sys, numpy as np, tensorflow as tf
from PIL import Image
root = sys.argv[1]; out = sys.argv[2]
W, H = 384, 256
def lin(v): return np.where(v <= 0.04045, v / 12.92, ((v + 0.055) / 1.055) ** 2.4)
X, D, M, held = [], [], [], []
pairs = sorted(glob.glob(root + '/*/*_rgb.tiff'))
for k, f in enumerate(pairs):
    n = f.replace('_rgb.tiff', '_nir.tiff')
    if not os.path.exists(n): continue
    a = Image.open(f).convert('RGB'); b = Image.open(n).convert('L')
    if a.size[1] > a.size[0]: a = a.rotate(90, expand=True); b = b.rotate(90, expand=True)
    a = np.asarray(a.resize((W, H), Image.BILINEAR), np.float32) / 255; b = np.asarray(b.resize((W, H), Image.BILINEAR), np.float32) / 255
    la = lin(a); y = la @ np.array([0.2126, 0.7152, 0.0722], np.float32); nb = lin(b)
    ok = (a.max(-1) < 0.97) & (b < 0.97) & (y > 0.01) & (nb > 0.005)
    d = np.log2(np.maximum(nb, 1e-4) / np.maximum(y, 1e-4))
    sat = (la.max(-1) - la.min(-1)) / np.maximum(la.max(-1), 1e-4)
    neu = ok & (sat < 0.12) & (y > 0.05) & (y < 0.7)
    if neu.sum() < 300: continue
    d = np.clip(d - np.median(d[neu]), -4, 4)
    X.append(a); D.append(d.astype(np.float32)); M.append(ok.astype(np.float32)); held.append(k % 5 == 4)
X = np.stack(X); D = np.stack(D)[..., None]; M = np.stack(M)[..., None]; held = np.array(held)
print('pairs', len(X), 'held out', held.sum(), flush=True)
Xt, Dt, Mt = X[~held], D[~held], M[~held]; Xv, Dv, Mv = X[held], D[held], M[held]

def aug(x, d, m):
    s = tf.concat([x, d, m], -1)
    s = tf.image.random_crop(s, [224, 224, 5]); s = tf.image.random_flip_left_right(s)
    s = tf.image.rot90(s, tf.random.uniform([], 0, 4, tf.int32))
    x, d, m = s[..., :3], s[..., 3:4], s[..., 4:5]
    # exposure / tone / white-balance jitter: the phone's preview is not this camera's JPEG
    g = tf.random.uniform([], 0.75, 1.35); e = tf.random.uniform([], 0.7, 1.4); wb = tf.random.uniform([1, 1, 3], 0.92, 1.08)
    x = tf.clip_by_value(tf.pow(tf.clip_by_value(x * e * wb, 0, 1), g), 0, 1)
    return x, tf.concat([d, m], -1)
ds = tf.data.Dataset.from_tensor_slices((Xt, Dt, Mt)).shuffle(512).repeat().map(aug, num_parallel_calls=8).batch(16).prefetch(4)

L = tf.keras.layers
def block(x, c):
    x = L.SeparableConv2D(c, 3, padding='same', use_bias=False)(x); x = L.BatchNormalization()(x); x = L.ReLU(6.)(x)
    x = L.SeparableConv2D(c, 3, padding='same', use_bias=False)(x); x = L.BatchNormalization()(x); return L.ReLU(6.)(x)
inp = L.Input((None, None, 3))
x0 = L.Conv2D(16, 3, padding='same', use_bias=False)(inp); x0 = L.BatchNormalization()(x0); x0 = L.ReLU(6.)(x0)
e1 = block(x0, 16); e2 = block(L.MaxPool2D()(e1), 32); e3 = block(L.MaxPool2D()(e2), 64); e4 = block(L.MaxPool2D()(e3), 96)
b = block(L.MaxPool2D()(e4), 128)
u = block(L.Concatenate()([L.UpSampling2D(interpolation='bilinear')(b), e4]), 96)
u = block(L.Concatenate()([L.UpSampling2D(interpolation='bilinear')(u), e3]), 64)
u = block(L.Concatenate()([L.UpSampling2D(interpolation='bilinear')(u), e2]), 32)
u = block(L.Concatenate()([L.UpSampling2D(interpolation='bilinear')(u), e1]), 16)
outp = L.Conv2D(1, 1)(u)   # stops / 4
model = tf.keras.Model(inp, outp)
def loss(t, p):
    d, m = t[..., :1], t[..., 1:2]
    return tf.reduce_sum(m * tf.keras.losses.huber(d / 4, p, delta=0.25)[..., None]) / (tf.reduce_sum(m) + 1)
def rms(x, d, m):
    p = model.predict(x, batch_size=8, verbose=0) * 4
    return float(np.sqrt((m * (p - d) ** 2).sum() / m.sum()))
steps = 120; epochs = int(os.environ.get('EPOCHS', '60'))
sched = tf.keras.optimizers.schedules.CosineDecay(2e-3, steps * epochs)
model.compile(tf.keras.optimizers.Adam(sched), loss)
print('params', model.count_params(), flush=True)
for ep in range(epochs):
    hst = model.fit(ds, steps_per_epoch=steps, epochs=1, verbose=0)
    if ep % 2 == 1 or ep == epochs - 1: print(f"epoch {ep+1} loss {hst.history['loss'][0]:.4f} held-out rms {rms(Xv, Dv, Mv):.3f} stops (NIR=luminance {float(np.sqrt((Mv*Dv**2).sum()/Mv.sum())):.3f})", flush=True)
model.save(out + '/nir.keras')
np.savez_compressed(out + '/calib.npz', x=Xt[::4])
