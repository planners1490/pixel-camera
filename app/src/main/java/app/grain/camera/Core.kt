package app.grain.camera

import java.nio.ByteBuffer

object Core {
    @JvmStatic external fun filmPreview(dst: ByteBuffer, stock: Int)
    @JvmStatic external fun filmColor(tungsten: Boolean, first: Int, second: Int,
        matrices: FloatArray, wb: FloatArray, ccm: FloatArray): Boolean
    init { System.loadLibrary("grain") }

    /** zoom = 1 or 2 (2: multi-frame super-resolution of the centre crop). Merge the RAW burst, write the merged Bayer to [outRaw] (for DNG) and the developed RGBA8 (Display P3) to [outRgba].
     *  [shorts]: short exposures of the same scene, [shortRatios] = base/short exposure (ascending), for highlight recovery. */
    @JvmStatic external fun process(
        frames: Array<ByteBuffer>, strides: IntArray, w: Int, h: Int, cfa: Int,
        black: FloatArray, white: Float, noise: FloatArray, wb: FloatArray, ccm: FloatArray,
        shading: FloatArray?, shW: Int, shH: Int, look: FloatArray, rotation: Int, seed: Int, zoom: Int,
        outRgba: ByteBuffer, outRaw: ByteBuffer?,
        shorts: Array<ByteBuffer>, shortStrides: IntArray, shortRatios: FloatArray,
        nirMap: FloatArray?, nirW: Int, nirH: Int,
    )

    /** One raw frame as a small sRGB image ([ow]x[oh]x3 bytes into [out]): the input of [NirNet]. Returns the linear exposure multiplier. */
    @JvmStatic external fun preview(
        frame: ByteBuffer, stride: Int, w: Int, h: Int, cfa: Int, black: FloatArray, white: Float,
        wb: FloatArray, ccm: FloatArray, ow: Int, oh: Int, out: ByteBuffer,
        zoom: Int, shading: FloatArray?, shW: Int, shH: Int,
    ): Float
}
