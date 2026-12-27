# keras -> fully-integer TFLite (384x288, uint8 in/out) for the TPU; then checks it against the float model and
# writes stops maps for test images: export.py nn_dir out.tflite [img ...]
import sys, numpy as np, tensorflow as tf
from PIL import Image
d, out = sys.argv[1], sys.argv[2]
W, H = 384, 288
m = tf.keras.models.load_model(d + '/nir.keras', compile=False)
fixed = lambda x: m(x, training=False)
fn = tf.function(fixed, input_signature=[tf.TensorSpec((1, H, W, 3), tf.float32)]).get_concrete_function()
cal = np.load(d + '/calib.npz')['x']
def rep():
    for x in cal:
        yield [tf.image.resize(x[None], (H, W)).numpy().astype(np.float32)]
c = tf.lite.TFLiteConverter.from_concrete_functions([fn], m)
c.optimizations = [tf.lite.Optimize.DEFAULT]; c.representative_dataset = rep
c.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
c.inference_input_type = tf.uint8; c.inference_output_type = tf.uint8
open(out, 'wb').write(c.convert())
it = tf.lite.Interpreter(out); it.allocate_tensors()
i, o = it.get_input_details()[0], it.get_output_details()[0]
def run(x):  # x: H,W,3 float 0..1 -> stops
    q = np.clip(np.round(x / i['quantization'][0]) + i['quantization'][1], 0, 255).astype(np.uint8)
    it.set_tensor(i['index'], q[None]); it.invoke()
    return (it.get_tensor(o['index'])[0, ..., 0].astype(np.float32) - o['quantization'][1]) * o['quantization'][0] * 4
err = []
for x in cal[:40]:
    xr = tf.image.resize(x[None], (H, W)).numpy()[0]
    err.append(np.sqrt(np.mean((run(xr) - fixed(xr[None]).numpy()[0, ..., 0] * 4) ** 2)))
import os
print(f"tflite {os.path.getsize(out)/1024:.0f} KB, in {i['dtype'].__name__} scale {i['quantization']}, out scale {o['quantization']}; int8 vs float rms {np.mean(err):.3f} stops")
print('ops:', sorted({op['op_name'] for op in it._get_ops_details()}))
for f in sys.argv[3:]:
    a = np.asarray(Image.open(f).convert('RGB').resize((W, H), Image.BILINEAR), np.float32) / 255
    run(a).astype(np.float32).tofile(f + '.nir.f32')
