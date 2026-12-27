package app.grain.camera

import java.io.OutputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.channels.Channels
import kotlin.math.roundToInt

/**
 * Uncompressed one-strip TIFF/EP Bayer mosaic for devices that cannot
 * supply the metadata DngCreator needs. Carries no invented colour profile.
 * Each sample is the same unrotated merged uint16 passed to DngCreator.
 */
internal object CfaTiff {
    private const val BYTE = 1
    private const val ASCII = 2
    private const val SHORT = 3
    private const val LONG = 4
    private const val RATIONAL = 5
    private data class Entry(val tag: Int, val type: Int, val count: Int, val bytes: ByteArray)
    private fun le(size: Int) = ByteBuffer.allocate(size).order(ByteOrder.LITTLE_ENDIAN)

    fun write(stream: OutputStream, pixels: ByteBuffer, w: Int, h: Int, orientation: Int,
              cfa: Int, black: FloatArray, white: Float, description: String) {
        val size = Math.multiplyExact(Math.multiplyExact(w, h), 2)
        require(w > 0 && h > 0 && size == pixels.capacity() && orientation in 1..8)
        require(ByteOrder.nativeOrder() == ByteOrder.LITTLE_ENDIAN)
        require(cfa in 0..3 && black.size == 4 && black.all { it.isFinite() && it in 0f..65535f })
        require(white.isFinite() && white in 1f..65535f)
        require(description.all { it.code in 1..127 })
        val tags = mutableListOf<Entry>()
        fun short(tag: Int, v: Int) { tags.add(Entry(tag, SHORT, 1, le(2).putShort(v.toShort()).array())) }
        fun long(tag: Int, v: Int) { tags.add(Entry(tag, LONG, 1, le(4).putInt(v).array())) }
        fun ascii(tag: Int, v: String) {
            val a = (v + '\u0000').toByteArray(Charsets.US_ASCII)
            tags.add(Entry(tag, ASCII, a.size, a))
        }
        val pattern = arrayOf(byteArrayOf(0,1,1,2), byteArrayOf(1,0,2,1),
            byteArrayOf(1,2,0,1), byteArrayOf(2,1,1,0))[cfa]
        val repeat = le(4).putShort(2).putShort(2).array()
        long(254, 0)
        long(256, w)
        long(257, h)
        short(258, 16)
        short(259, 1)
        short(262, 32803) // CFA, never render as grayscale or RGB
        ascii(270, description)
        long(273, 0)
        short(274, orientation)
        short(277, 1)
        long(278, h)
        long(279, size)
        short(284, 1)
        ascii(305, "Grain")
        short(339, 1)
        tags.add(Entry(33421, SHORT, 2, repeat))
        tags.add(Entry(33422, BYTE, 4, pattern))
        tags.add(Entry(50713, SHORT, 2, repeat))
        val levels = le(32)
        for (v in black) levels.putInt((v * 32768f).roundToInt()).putInt(32768)
        tags.add(Entry(50714, RATIONAL, 4, levels.array()))
        long(50717, white.roundToInt())
        val extras = 8 + 2 + tags.size * 12 + 4
        fun even(n: Int) = n + n % 2
        val offset = extras + tags.sumOf { if (it.bytes.size > 4) even(it.bytes.size) else 0 }
        val header = le(offset)
        header.putShort(0x4949).putShort(42).putInt(8).putShort(tags.size.toShort())
        var next = extras
        for (e in tags) {
            header.putShort(e.tag.toShort()).putShort(e.type.toShort()).putInt(e.count)
            when {
                e.tag == 273 -> header.putInt(offset)
                e.bytes.size <= 4 -> header.put(e.bytes.copyOf(4))
                else -> {
                    header.putInt(next)
                    e.bytes.copyInto(header.array(), next)
                    next += even(e.bytes.size)
                }
            }
        }
        header.putInt(0)
        check(header.position() == extras && next == offset)
        stream.write(header.array())
        val payload = pixels.duplicate()
        payload.clear()
        val channel = Channels.newChannel(stream)
        while (payload.hasRemaining()) check(channel.write(payload) > 0)
    }
}
