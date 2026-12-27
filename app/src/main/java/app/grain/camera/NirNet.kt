package app.grain.camera

import android.content.Context
import android.util.Log
import org.tensorflow.lite.DataType
import org.tensorflow.lite.Interpreter
import org.tensorflow.lite.gpu.GpuDelegate
import org.tensorflow.lite.nnapi.NnApiDelegate
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.channels.FileChannel

/**
 * Infrared estimator for the HIE stock: small sRGB image -> log2(NIR / visible luminance) per pixel.
 * A fully integer network so the Tensor's TPU can run it (through NNAPI); falls back to the GPU, then the CPU.
 * [backend] says which one actually runs, for the status line.
 */
class NirNet(ctx: Context) : AutoCloseable {
    val w: Int
    val h: Int
    var backend = "CPU"
        private set
    private var closer: AutoCloseable? = null
    private val tfl: Interpreter
    private val inScale: Float
    private val inZero: Int
    private val outScale: Float
    private val outZero: Int
    private val inType: DataType

    init {
        val model = ctx.assets.openFd(MODEL).use { fd ->
            java.io.FileInputStream(fd.fileDescriptor).channel.use { it.map(FileChannel.MapMode.READ_ONLY, fd.startOffset, fd.declaredLength) }
        }
        fun tryMake(name: String, opts: () -> Pair<Interpreter.Options, AutoCloseable?>): Interpreter? = runCatching {
            val (o, d) = opts()
            val t = Interpreter(model, o)
            // one run proves the delegate really took the graph (some only fail at invoke)
            val i0 = t.getInputTensor(0)
            t.run(ByteBuffer.allocateDirect(i0.numBytes()).order(ByteOrder.nativeOrder()),
                ByteBuffer.allocateDirect(t.getOutputTensor(0).numBytes()).order(ByteOrder.nativeOrder()))
            backend = name; closer = d
            t
        }.onFailure { Log.w("Grain", "NirNet: $name unavailable: ${it.message}") }.getOrNull()

        tfl = tryMake("NNAPI") { // the label is the API, not proof of the chip: the emulator answers NNAPI on its CPU too
            // NNAPI without CPU fallback: on Pixel the vendor driver is the Tensor's TPU / DSP path
            val d = NnApiDelegate(NnApiDelegate.Options().setUseNnapiCpu(false).setAllowFp16(true))
            Interpreter.Options().addDelegate(d) to d
        } ?: tryMake("GPU") {
            val d = GpuDelegate()
            Interpreter.Options().addDelegate(d) to d
        } ?: Interpreter(model, Interpreter.Options().setNumThreads(4))
        val i = tfl.getInputTensor(0); val o = tfl.getOutputTensor(0)
        h = i.shape()[1]; w = i.shape()[2]
        inType = i.dataType()
        inScale = i.quantizationParams().scale; inZero = i.quantizationParams().zeroPoint
        outScale = o.quantizationParams().scale; outZero = o.quantizationParams().zeroPoint
        Log.i("Grain", "NirNet ${w}x$h on $backend, in $inType")
    }

    /** [rgb]: w*h*3 sRGB bytes. Returns w*h stops (log2 NIR / luminance) and the time in ms. */
    fun run(rgb: ByteBuffer): Pair<FloatArray, Long> {
        val inp = ByteBuffer.allocateDirect(w * h * 3).order(ByteOrder.nativeOrder())
        rgb.rewind()
        // model input is x in [0,1] quantised as x / inScale + inZero
        for (k in 0 until w * h * 3) {
            val q = Math.round((rgb.get().toInt() and 0xff) / 255f / inScale) + inZero
            inp.put(if (inType == DataType.UINT8) q.coerceIn(0, 255).toByte() else q.coerceIn(-128, 127).toByte())
        }
        inp.rewind()
        val out = ByteBuffer.allocateDirect(w * h).order(ByteOrder.nativeOrder())
        val t0 = System.nanoTime()
        tfl.run(inp, out)
        val ms = (System.nanoTime() - t0) / 1_000_000
        out.rewind()
        val unsigned = tfl.getOutputTensor(0).dataType() == DataType.UINT8
        return FloatArray(w * h) { val b = out.get().toInt(); ((if (unsigned) b and 0xff else b) - outZero) * outScale * 4f } to ms
    }

    override fun close() { tfl.close(); closer?.close() }

    companion object { const val MODEL = "nir.tflite" }
}
