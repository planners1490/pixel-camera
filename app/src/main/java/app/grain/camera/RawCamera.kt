package app.grain.camera

import android.annotation.SuppressLint
import android.content.ContentValues
import android.content.Context
import android.graphics.Bitmap
import android.graphics.ColorSpace
import android.graphics.ImageFormat
import android.graphics.Rect
import android.graphics.SurfaceTexture
import android.hardware.camera2.*
import android.hardware.camera2.params.MeteringRectangle
import android.hardware.camera2.params.OutputConfiguration
import android.hardware.camera2.params.SessionConfiguration
import android.media.ExifInterface
import android.media.ImageReader
import android.net.Uri
import android.os.Handler
import android.os.HandlerThread
import android.provider.MediaStore
import android.util.Log
import android.util.Size
import android.view.Surface
import java.io.OutputStream
import org.json.JSONObject
import org.json.JSONArray
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.concurrent.ConcurrentHashMap
import java.util.concurrent.Executor
import java.util.concurrent.Executors
import kotlin.math.abs
import kotlin.math.log2
import kotlin.math.max

private const val TAG = "Grain"
private const val BURST = 8        // base frames, plus short highlight brackets
private const val BURST_DARK = 12  // low light: more frames, SNR is everything
private val SHORT_RATIOS = longArrayOf(16, 256) // highlight brackets: true brightness of light sources

/** Camera2 back camera: live preview + RAW burst -> native merge/film develop -> JPEG (P3) + merged DNG. */
class RawCamera(
    private val ctx: Context,
    private val onStatus: (String?) -> Unit,
    private val onNotice: (String) -> Unit,
    private val onSaved: (Uri, Bitmap) -> Unit,
) {
    private val mgr = ctx.getSystemService(CameraManager::class.java)
    private val thread = HandlerThread("cam").apply { start() }
    private val handler = Handler(thread.looper)
    private val handlerExec = Executor { handler.post(it) }
    private val worker = Executors.newSingleThreadExecutor()

    val id: String? = mgr.cameraIdList.firstOrNull {
        val c = mgr.getCameraCharacteristics(it)
        c[CameraCharacteristics.LENS_FACING] == CameraCharacteristics.LENS_FACING_BACK &&
            c[CameraCharacteristics.REQUEST_AVAILABLE_CAPABILITIES]!!
                .contains(CameraCharacteristics.REQUEST_AVAILABLE_CAPABILITIES_RAW)
    }
    private val chars = id?.let { mgr.getCameraCharacteristics(it) }
    private val manualSensor = chars?.get(CameraCharacteristics.REQUEST_AVAILABLE_CAPABILITIES)
        ?.contains(CameraCharacteristics.REQUEST_AVAILABLE_CAPABILITIES_MANUAL_SENSOR) == true
    private val map = chars?.get(CameraCharacteristics.SCALER_STREAM_CONFIGURATION_MAP)
    val rawSize: Size = map?.getOutputSizes(ImageFormat.RAW_SENSOR)?.maxBy { it.width * it.height } ?: Size(4, 3)
    private val previewSize: Size = map?.getOutputSizes(SurfaceTexture::class.java)
        ?.filter { abs(it.width.toFloat() / it.height - rawSize.width.toFloat() / rawSize.height) < 0.02f && it.width <= 1920 }
        ?.maxByOrNull { it.width * it.height } ?: Size(1440, 1080)
    val sensorOrientation = chars?.get(CameraCharacteristics.SENSOR_ORIENTATION) ?: 90

    private var device: CameraDevice? = null
    private var session: CameraCaptureSession? = null
    private var reader: ImageReader? = null
    private var preview: Surface? = null
    @Volatile private var last: CaptureResult? = null
    private var nirNet: NirNet? = null
    @Volatile var busy = false
        private set
    /** EV at ISO 100 of the running preview's auto exposure (99 until the first frame). */
    val previewEv100: Float get() {
        val l = last ?: return 99f
        val t = l[CaptureResult.SENSOR_EXPOSURE_TIME] ?: return 99f
        val iso = l[CaptureResult.SENSOR_SENSITIVITY] ?: return 99f
        val n = l[CaptureResult.LENS_APERTURE] ?: 1.8f
        return (log2(n * n / (t * 1e-9)) - log2(iso / 100.0)).toFloat()
    }

    /** 1 or 2. 2x = super-resolved centre crop of the main sensor (no telephoto on Pixel 10a). */
    var zoom = 1
        set(v) { field = v; handler.post { repeatPreview(null) } }
    /** Request fixed daylight or incandescent balance when available. Actual CCT varies by camera. */
    var stock = 0
        set(v) { field = v; handler.post { repeatPreview(null) } }
    private fun CaptureRequest.Builder.applyStock() {
        val modes = chars?.get(CameraCharacteristics.CONTROL_AWB_AVAILABLE_MODES) ?: intArrayOf()
        val tungsten = stock == 1 && CaptureRequest.CONTROL_AWB_MODE_INCANDESCENT in modes
        // Preserve illuminant colour on daylight-balanced stocks.
        val daylight = stock != 1 && CaptureRequest.CONTROL_AWB_MODE_DAYLIGHT in modes
        set(CaptureRequest.CONTROL_AWB_MODE, when {
            tungsten -> CaptureRequest.CONTROL_AWB_MODE_INCANDESCENT
            daylight -> CaptureRequest.CONTROL_AWB_MODE_DAYLIGHT
            else -> CaptureRequest.CONTROL_AWB_MODE_AUTO
        })
    }

    private val previewCb = object : CameraCaptureSession.CaptureCallback() {
        override fun onCaptureCompleted(s: CameraCaptureSession, r: CaptureRequest, res: TotalCaptureResult) { last = res }
    }

    private var target: SurfaceTexture? = null
    private var gen = 0 // bumps on every open/close so a late onOpened for a stale surface closes itself

    @SuppressLint("MissingPermission")
    fun open(st: SurfaceTexture) = handler.post {
        val id = id ?: return@post onStatus("RAW를 지원하는 후면 카메라가 없어요")
        if (st === target) return@post
        closeNow()
        target = st
        val my = ++gen
        Log.i(TAG, "open camera $id raw=$rawSize preview=$previewSize sensor=$sensorOrientation manual=$manualSensor")
        st.setDefaultBufferSize(previewSize.width, previewSize.height)
        val surface = Surface(st).also { preview = it }
        val r = ImageReader.newInstance(rawSize.width, rawSize.height, ImageFormat.RAW_SENSOR, BURST_DARK + SHORT_RATIOS.size + 2).also { reader = it }
        mgr.openCamera(id, object : CameraDevice.StateCallback() {
            override fun onOpened(d: CameraDevice) {
                if (my != gen) return d.close()
                device = d
                d.createCaptureSession(SessionConfiguration(SessionConfiguration.SESSION_REGULAR,
                    listOf(OutputConfiguration(surface), OutputConfiguration(r.surface)), handlerExec,
                    object : CameraCaptureSession.StateCallback() {
                        override fun onConfigured(s: CameraCaptureSession) { session = s; repeatPreview(null) }
                        override fun onConfigureFailed(s: CameraCaptureSession) { onStatus("카메라 세션 구성 실패") }
                    }))
            }
            override fun onDisconnected(d: CameraDevice) { if (d === device) closeNow() else d.close() }
            override fun onError(d: CameraDevice, error: Int) {
                if (d !== device) return d.close()
                closeNow(); target = null; onStatus("카메라 오류 ($error)")
            }
        }, handler)
    }

    fun close() = handler.post { gen++; target = null; closeNow() }

    private fun closeNow() {
        session?.close(); session = null
        device?.close(); device = null
        reader?.close(); reader = null
        preview?.release(); preview = null
    }

    private fun repeatPreview(region: MeteringRectangle?) {
        val s = session ?: return
        val b = s.device.createCaptureRequest(CameraDevice.TEMPLATE_PREVIEW).apply {
            addTarget(preview!!)
            set(CaptureRequest.CONTROL_ZOOM_RATIO, zoom.toFloat()) // 3A regions follow the zoomed view
            applyStock()
            if (region == null) set(CaptureRequest.CONTROL_AF_MODE, CaptureRequest.CONTROL_AF_MODE_CONTINUOUS_PICTURE)
            else {
                set(CaptureRequest.CONTROL_AF_MODE, CaptureRequest.CONTROL_AF_MODE_AUTO)
                set(CaptureRequest.CONTROL_AF_REGIONS, arrayOf(region))
                set(CaptureRequest.CONTROL_AE_REGIONS, arrayOf(region))
            }
        }
        s.setRepeatingRequest(b.build(), previewCb, handler)
        if (region != null) {
            b.set(CaptureRequest.CONTROL_AF_TRIGGER, CaptureRequest.CONTROL_AF_TRIGGER_START)
            s.capture(b.build(), previewCb, handler)
        }
    }

    /** Tap-to-focus; u,v are 0..1 across the portrait viewfinder. */
    fun focus(u: Float, v: Float) = handler.post {
        val a = chars?.get(CameraCharacteristics.SENSOR_INFO_ACTIVE_ARRAY_SIZE) ?: return@post
        val (sx, sy) = when (sensorOrientation) {
            90 -> v to 1 - u
            270 -> 1 - v to u
            180 -> 1 - u to 1 - v
            else -> u to v
        }
        val half = (a.width() * 0.05f).toInt()
        val cx = (sx * a.width()).toInt(); val cy = (sy * a.height()).toInt()
        val rect = Rect(max(cx - half, 0), max(cy - half, 0), minOf(cx + half, a.width() - 1), minOf(cy + half, a.height() - 1))
        repeatPreview(MeteringRectangle(rect, MeteringRectangle.METERING_WEIGHT_MAX - 1))
    }

    /** look = ev, warmth, tint, grain, halation, stock; deviceDeg from OrientationEventListener (0/90/180/270). */
    private val availableProfiles by lazy {
        val c = chars
        val pattern = c?.get(CameraCharacteristics.SENSOR_INFO_COLOR_FILTER_ARRANGEMENT)
        BooleanArray(2) { i ->
            c != null && pattern != null && pattern in 0..3 &&
                filmColor(c, i == 1, FloatArray(4) { 1f }, FloatArray(9))
        }
    }

    fun supportsSensorProfile(stock: Int) = availableProfiles[if (stock == 1) 1 else 0]

    fun shoot(deviceDeg: Int, look: FloatArray, useSensor: Boolean) = handler.post {
        val s = session ?: return@post
        val r = reader ?: return@post
        val l = last ?: return@post
        if (busy) return@post
        busy = true
        onStatus("촬영 중 — 움직이지 마세요")
        val c = chars!!
        val t0 = l[CaptureResult.SENSOR_EXPOSURE_TIME]?.takeIf { it > 0L } ?: 10_000_000L
        val timeRange = c[CameraCharacteristics.SENSOR_INFO_EXPOSURE_TIME_RANGE]
        val minT = timeRange?.lower?.coerceAtLeast(1L) ?: 1L
        val previewIso = l[CaptureResult.SENSOR_SENSITIVITY]?.takeIf { it > 0 } ?: 100
        val iso = c[CameraCharacteristics.SENSOR_INFO_SENSITIVITY_RANGE]?.clamp(previewIso) ?: previewIso
        // The short brackets hold the highlights, so the base frames expose for the shadows: 1 stop over the
        // preview AE (which protects bright lights) but no slower than 1/15 s handheld.
        val dark = iso >= 400
        val aeLock = c[CameraCharacteristics.CONTROL_AE_LOCK_AVAILABLE] == true
        val burst = when {
            !manualSensor && !aeLock -> 1
            dark -> BURST_DARK
            else -> BURST
        }
        val requested = if (manualSensor) minOf(t0 * 2, max(t0, 66_666_667L)) else t0
        val exposure = timeRange?.clamp(requested) ?: requested
        // EV100 of the capture; the native side subtracts its metering gain to judge how dark the scene is
        val n = l[CaptureResult.LENS_APERTURE] ?: 1.8f
        val ev100 = log2(n * n / (exposure * 1e-9)) - log2(iso / 100.0)
        val lookAt = look.copyOf(13).also {
            it[6] = ev100.toFloat()
            it[7] = 1f
            it[12] = if (useSensor) 1f else 0f
        }
        val focusDist = l[CaptureResult.LENS_FOCUS_DISTANCE]
        val shortExp = if (manualSensor) SHORT_RATIOS.map { max(exposure / it, minT) }
            .filter { exposure.toDouble() / it >= 4 }.distinct() else emptyList()
        // base frame first (the alignment reference), the brackets right after it (least hand motion), then the rest
        val exposures = listOf(exposure) + shortExp + List(burst - 1) { exposure }
        val total = exposures.size
        val reqs = exposures.map { exp ->
            s.device.createCaptureRequest(CameraDevice.TEMPLATE_STILL_CAPTURE).apply {
                addTarget(r.surface)
                if (manualSensor) {
                    set(CaptureRequest.CONTROL_AE_MODE, CaptureRequest.CONTROL_AE_MODE_OFF)
                    set(CaptureRequest.SENSOR_EXPOSURE_TIME, exp)
                    set(CaptureRequest.SENSOR_SENSITIVITY, iso)
                } else if (aeLock) {
                    set(CaptureRequest.CONTROL_AE_LOCK, true)
                }
                if (manualSensor && focusDist != null) {
                    set(CaptureRequest.CONTROL_AF_MODE, CaptureRequest.CONTROL_AF_MODE_OFF)
                    set(CaptureRequest.LENS_FOCUS_DISTANCE, focusDist)
                }
                if (c[CameraCharacteristics.STATISTICS_INFO_AVAILABLE_LENS_SHADING_MAP_MODES]
                        ?.contains(CaptureRequest.STATISTICS_LENS_SHADING_MAP_MODE_ON) == true) {
                    set(CaptureRequest.STATISTICS_LENS_SHADING_MAP_MODE, CaptureRequest.STATISTICS_LENS_SHADING_MAP_MODE_ON)
                }
                applyStock()
            }.build()
        }
        val frames = ConcurrentHashMap<Long, Pair<ByteBuffer, Int>>()
        val results = ConcurrentHashMap<Long, TotalCaptureResult>()
        val zoomAtShot = zoom
        val rotation = when (c[CameraCharacteristics.LENS_FACING]) {
            CameraCharacteristics.LENS_FACING_FRONT -> (sensorOrientation - deviceDeg + 360) % 360
            else -> (sensorOrientation + deviceDeg) % 360
        }
        var finished = false
        fun maybeDone() {
            if (finished || frames.size < total || results.size < total) return
            finished = true
            r.setOnImageAvailableListener(null, null)
            repeatPreview(null)
            onStatus("현상 중…")
            worker.execute {
                try { develop(frames, results, rotation, lookAt, zoomAtShot) } catch (e: Throwable) {
                    Log.e(TAG, "develop failed", e)
                    onNotice("현상 중 오류가 발생했습니다. 저장 공간을 확인해 주세요.")
                } finally {
                    busy = false
                    onStatus(null)
                }
            }
        }
        r.setOnImageAvailableListener({ rd ->
            val img = rd.acquireNextImage() ?: return@setOnImageAvailableListener
            val p = img.planes[0]
            val copy = ByteBuffer.allocateDirect(p.buffer.remaining()).order(ByteOrder.nativeOrder()).put(p.buffer)
            frames[img.timestamp] = copy to p.rowStride / 2
            img.close()
            maybeDone()
        }, handler)
        s.stopRepeating()
        s.captureBurst(reqs, object : CameraCaptureSession.CaptureCallback() {
            override fun onCaptureCompleted(s: CameraCaptureSession, q: CaptureRequest, res: TotalCaptureResult) {
                results[res[CaptureResult.SENSOR_TIMESTAMP]!!] = res
                maybeDone()
            }
            override fun onCaptureFailed(s: CameraCaptureSession, q: CaptureRequest, f: CaptureFailure) {
                if (finished) return
                finished = true
                r.setOnImageAvailableListener(null, null)
                busy = false
                onStatus(null)
                onNotice("촬영에 실패했습니다. 다시 시도해 주세요. (${f.reason})")
                repeatPreview(null)
            }
        }, handler)
    }

    private fun filmColor(c: CameraCharacteristics, tungsten: Boolean, wb: FloatArray, ccm: FloatArray): Boolean {
        val first = c[CameraCharacteristics.SENSOR_REFERENCE_ILLUMINANT1] ?: return false
        val second = c[CameraCharacteristics.SENSOR_REFERENCE_ILLUMINANT2]?.toInt() ?: return false
        val matrices = arrayOf(
            c[CameraCharacteristics.SENSOR_COLOR_TRANSFORM1] ?: return false,
            c[CameraCharacteristics.SENSOR_CALIBRATION_TRANSFORM1],
            c[CameraCharacteristics.SENSOR_COLOR_TRANSFORM2] ?: return false,
            c[CameraCharacteristics.SENSOR_CALIBRATION_TRANSFORM2]
        )
        if ((matrices[1] == null) != (matrices[3] == null)) return false
        val m = FloatArray(36) { i ->
            val j = i % 9
            matrices[i / 9]?.getElement(j % 3, j / 3)?.toFloat() ?: (if (j % 4 == 0) 1f else 0f)
        }
        if (!m.all { it.isFinite() }) return false
        return Core.filmColor(tungsten, first.toInt(), second, m, wb, ccm)
    }

    private fun develop(frames: Map<Long, Pair<ByteBuffer, Int>>, results: Map<Long, TotalCaptureResult>, rotation: Int, look: FloatArray, zoom: Int) {
        val c = chars!!
        val all = frames.keys.sorted()
        val ref = results[all[0]]!!
        // A HAL may quantize an exposure, adjust ISO or vary the aperture.
        // Use the measured shutter / ISO / f-number for the light prior and
        // the HDR bracket ratio. Missing metadata never implies a 1 ns frame.
        val refAperture = ref[CaptureResult.LENS_APERTURE]?.takeIf { it.isFinite() && it > 0f }
            ?: c[CameraCharacteristics.LENS_INFO_AVAILABLE_APERTURES]?.firstOrNull { it.isFinite() && it > 0f }
        fun expOf(k: Long): Double? {
            val r = results[k] ?: return null
            val t = r[CaptureResult.SENSOR_EXPOSURE_TIME]?.takeIf { it > 0L } ?: return null
            val iso = r[CaptureResult.SENSOR_SENSITIVITY]?.takeIf { it > 0 } ?: return null
            val f = r[CaptureResult.LENS_APERTURE]?.takeIf { it.isFinite() && it > 0f } ?: refAperture ?: 1f
            return t * 1e-9 * (iso / 100.0) / (f * f)
        }
        val reference = expOf(all.first())
        if (reference != null && refAperture != null) look[6] = (-log2(reference)).toFloat()
        val ratios = if (reference == null) emptyMap() else all.mapNotNull { k ->
            expOf(k)?.let { k to reference / it }
        }.toMap()
        // Never combine a short bracket with the base burst as if they were
        // identically exposed. The reference itself is always available.
        val keys = all.filter { it == all.first() || (ratios[it] ?: 0.0) in 0.9..1.1 }
        val shortKeys = all.filter { (ratios[it] ?: 0.0) > 2.0 }.sortedBy { ratios.getValue(it) }
        val shortRatios = shortKeys.map { ratios.getValue(it).toFloat() }.toFloatArray()
        val w = rawSize.width; val h = rawSize.height
        val black = ref[CaptureResult.SENSOR_DYNAMIC_BLACK_LEVEL] ?: c[CameraCharacteristics.SENSOR_BLACK_LEVEL_PATTERN]!!.let { p ->
            floatArrayOf(p.getOffsetForIndex(0, 0).toFloat(), p.getOffsetForIndex(1, 0).toFloat(),
                p.getOffsetForIndex(0, 1).toFloat(), p.getOffsetForIndex(1, 1).toFloat())
        }
        val white = (ref[CaptureResult.SENSOR_DYNAMIC_WHITE_LEVEL] ?: c[CameraCharacteristics.SENSOR_INFO_WHITE_LEVEL]!!).toFloat()
        val noise = FloatArray(8)
        ref[CaptureResult.SENSOR_NOISE_PROFILE]?.forEachIndexed { i, p ->
            if (i < 4) { noise[i] = p.first.toFloat(); noise[4 + i] = p.second.toFloat() }
        }
        val g = ref[CaptureResult.COLOR_CORRECTION_GAINS]
        val wb = if (g != null) floatArrayOf(g.red, g.greenEven, g.greenOdd, g.blue) else floatArrayOf(1f, 1f, 1f, 1f)
        val t = ref[CaptureResult.COLOR_CORRECTION_TRANSFORM]
        val ccm = FloatArray(9) { if (t != null) t.getElement(it % 3, it / 3).toFloat() else if (it % 4 == 0) 1f else 0f }
        val cfa = c[CameraCharacteristics.SENSOR_INFO_COLOR_FILTER_ARRANGEMENT] ?: 0
        val calibrated = filmColor(c, look[5].toInt() == 1, wb, ccm)
        if (!calibrated || cfa !in 0..3) look[12] = 0f
        val neutral = ref[CaptureResult.SENSOR_NEUTRAL_COLOR_POINT]
        if (calibrated && neutral != null && neutral.size == 3 &&
            neutral.all { it.toFloat().isFinite() && it.toFloat() > 0f }) {
            for (i in 0..2) look[8 + i] = neutral[i].toFloat()
        }
        look[11] = when (ref[CaptureResult.STATISTICS_SCENE_FLICKER]) {
            CaptureResult.STATISTICS_SCENE_FLICKER_50HZ,
            CaptureResult.STATISTICS_SCENE_FLICKER_60HZ -> 1f
            else -> 0f
        }
        val lsm = ref[CaptureResult.STATISTICS_LENS_SHADING_CORRECTION_MAP]
        val shading = lsm?.let { FloatArray(it.gainFactorCount).also { a -> it.copyGainFactors(a, 0) } }
        Log.i(TAG, "develop stock=${look[5].toInt()} ${keys.size}x +shorts ${shortRatios.toList()} ${w}x$h cfa=$cfa black=${black.toList()} white=$white wb=${wb.toList()} rot=$rotation zoom=$zoom ev100=${look[6]} filmColor=$calibrated sensorProfile=${look[12] > 0f} neutral=${look[8] > 0f} flicker=${look[11]} shading=${lsm?.columnCount}x${lsm?.rowCount}")

        // debug: `adb shell touch <app external files>/dump` makes every shot save its raw burst for tools/replay
        val dumpFlag = ctx.getExternalFilesDir(null)?.let { java.io.File(it, "dump") }
        if (dumpFlag?.exists() == true) runCatching {
            val dir = java.io.File(dumpFlag.parentFile, "burst_${keys[0]}").apply { mkdirs() }
            keys.forEachIndexed { i, k ->
                val (buf, stride) = frames[k]!!
                java.io.FileOutputStream(java.io.File(dir, "f$i.raw16")).channel.use { ch ->
                    for (y in 0 until h) ch.write(buf.duplicate().position(y * stride * 2).limit(y * stride * 2 + w * 2) as ByteBuffer)
                }
            }
            shortKeys.forEachIndexed { i, k ->
                val (buf, stride) = frames[k]!!
                java.io.FileOutputStream(java.io.File(dir, "s$i.raw16")).channel.use { ch ->
                    for (y in 0 until h) ch.write(buf.duplicate().position(y * stride * 2).limit(y * stride * 2 + w * 2) as ByteBuffer)
                }
            }
            java.io.File(dir, "info.txt").writeText(buildString {
                appendLine("shorts ${shortRatios.size} ${shortRatios.joinToString(" ")}")
                appendLine("w $w"); appendLine("h $h"); appendLine("n ${keys.size}"); appendLine("cfa $cfa"); appendLine("white $white")
                appendLine("black ${black.joinToString(" ")}"); appendLine("noise ${noise.joinToString(" ")}")
                appendLine("wb ${wb.joinToString(" ")}"); appendLine("ccm ${ccm.joinToString(" ")}")
                if (lsm != null) appendLine("shading ${lsm.columnCount} ${lsm.rowCount} ${shading!!.joinToString(" ")}")
            })
            Log.i(TAG, "dumped burst to $dir")
        }.onFailure { Log.e(TAG, "dump failed", it) }

        // infrared stock: the neural estimate of the infrared image, from a small view of the first frame
        var nirMap: FloatArray? = null; var nirW = 0; var nirH = 0
        if (look.size > 5 && look[5].toInt() == 2) runCatching {
            val net = nirNet ?: NirNet(ctx).also { nirNet = it }
            val small = ByteBuffer.allocateDirect(net.w * net.h * 3)
            look[7] = Core.preview(frames[keys[0]]!!.first, frames[keys[0]]!!.second, w, h, cfa, black, white, wb, ccm, net.w, net.h, small,
                zoom, shading, lsm?.columnCount ?: 0, lsm?.rowCount ?: 0)
            val (map, ms) = net.run(small)
            nirMap = map; nirW = net.w; nirH = net.h
            Log.i(TAG, "infrared net on ${net.backend}: $ms ms")
            onStatus("현상 중… (적외선 추정: ${net.backend} ${ms}ms)")
        }.onFailure { Log.e(TAG, "infrared net failed, colour table only", it) }

        val outRgba = ByteBuffer.allocateDirect(w * h * 4)
        val outRaw = ByteBuffer.allocateDirect(w * h * 2).order(ByteOrder.nativeOrder())
        val t0 = System.nanoTime()
        Core.process(keys.map { frames[it]!!.first }.toTypedArray(), keys.map { frames[it]!!.second }.toIntArray(),
            w, h, cfa, black, white, noise, wb, ccm, shading, lsm?.columnCount ?: 0, lsm?.rowCount ?: 0,
            look, rotation, keys[0].toInt(), zoom, outRgba, outRaw,
            shortKeys.map { frames[it]!!.first }.toTypedArray(), shortKeys.map { frames[it]!!.second }.toIntArray(), shortRatios,
            nirMap, nirW, nirH)
        Log.i(TAG, "native process ${(System.nanoTime() - t0) / 1_000_000} ms")

        val ow = if (rotation % 180 != 0) h else w
        val oh = if (rotation % 180 != 0) w else h
        val bmp = Bitmap.createBitmap(ow, oh, Bitmap.Config.ARGB_8888, false, ColorSpace.get(ColorSpace.Named.DISPLAY_P3))
        bmp.copyPixelsFromBuffer(outRgba.rewind())
        val name = "GRAIN_${System.currentTimeMillis()}"
        val orientation = when (rotation) {
            90 -> ExifInterface.ORIENTATION_ROTATE_90
            180 -> ExifInterface.ORIENTATION_ROTATE_180
            270 -> ExifInterface.ORIENTATION_ROTATE_270
            else -> ExifInterface.ORIENTATION_NORMAL
        }
        // Save the two products independently. A missing DNG tag must not
        // discard a completed JPEG, disable the shutter, or lose the mosaic.
        val jpeg = try {
            save("$name.jpg", "image/jpeg") { check(bmp.compress(Bitmap.CompressFormat.JPEG, 97, it)) }
        } catch (e: Exception) {
            Log.e(TAG, "JPEG not saved", e)
            null
        }
        try {
            if (jpeg != null) onSaved(jpeg, Bitmap.createScaledBitmap(bmp, 240, 240 * oh / ow, true))
        } catch (e: Exception) {
            Log.w(TAG, "Could not display last capture", e)
        } finally {
            bmp.recycle()
        }
        val rawFormat = try {
            save("$name.dng", "image/x-adobe-dng") {
                DngCreator(c, ref).use { d ->
                    d.setOrientation(orientation)
                    d.writeByteBuffer(it, Size(w, h), outRaw.duplicate().apply { clear() }, 0)
                }
            }
            "DNG"
        } catch (failure: Exception) {
            Log.w(TAG, "DNG unavailable, preserving CFA pixels as TIFF", failure)
            try {
                val info = JSONObject()
                    .put("schema", "Grain.CFA.1").put("baseFrames", keys.size)
                    .put("stage", "merged before highlight recovery")
                    .put("orientation", orientation).put("camera2Cfa", cfa)
                    .put("exposureNs", ref[CaptureResult.SENSOR_EXPOSURE_TIME])
                    .put("iso", ref[CaptureResult.SENSOR_SENSITIVITY])
                    .put("aperture", refAperture)
                    .put("whiteLevel", white).put("blackLevels", JSONArray(black))
                neutral?.map { it.toFloat() }?.takeIf { it.all(Float::isFinite) }
                    ?.let { info.put("neutral", JSONArray(it)) }
                if (g != null) {
                    val gains = floatArrayOf(g.red, g.greenEven, g.greenOdd, g.blue)
                    if (gains.all(Float::isFinite)) info.put("asShotGains", JSONArray(gains))
                }
                if (shading != null && shading.all(Float::isFinite)) {
                    info.put("shadingWidth", lsm.columnCount).put("shadingHeight", lsm.rowCount)
                        .put("shadingChannelOrder", "R Geven Godd B")
                        .put("shading", JSONArray(shading))
                }
                fun matrix(key: String, m: android.hardware.camera2.params.ColorSpaceTransform?) {
                    if (m == null) return
                    val elements = FloatArray(9) { i -> m.getElement(i % 3, i / 3).toFloat() }
                    if (elements.all(Float::isFinite)) info.put(key, JSONArray(elements))
                }
                matrix("colorMatrix1", c[CameraCharacteristics.SENSOR_COLOR_TRANSFORM1])
                matrix("colorMatrix2", c[CameraCharacteristics.SENSOR_COLOR_TRANSFORM2])
                matrix("cameraCalibration1", c[CameraCharacteristics.SENSOR_CALIBRATION_TRANSFORM1])
                matrix("cameraCalibration2", c[CameraCharacteristics.SENSOR_CALIBRATION_TRANSFORM2])
                matrix("asShotTransform", t)
                info.put("illuminant1", c[CameraCharacteristics.SENSOR_REFERENCE_ILLUMINANT1])
                info.put("illuminant2", c[CameraCharacteristics.SENSOR_REFERENCE_ILLUMINANT2]?.toInt())
                save("$name.tif", "image/tiff", archive = true) {
                    CfaTiff.write(it, outRaw, w, h, orientation, cfa, black, white, info.toString())
                }
                "TIFF"
            } catch (e: Exception) {
                Log.e(TAG, "CFA archive not saved", e)
                null
            }
        }
        Log.i(TAG, "stored JPEG=${jpeg != null} raw=$rawFormat")
        when {
            jpeg == null && rawFormat == null -> onNotice("사진을 저장할 수 없습니다. 저장 공간을 확인해 주세요.")
            jpeg == null && rawFormat == "TIFF" -> onNotice("다운로드의 Grain 폴더에 RAW TIFF만 저장했습니다.")
            jpeg == null -> onNotice("DNG만 저장했습니다. JPEG를 저장하지 못했습니다.")
            rawFormat == null -> onNotice("JPEG만 저장했습니다. RAW를 저장하지 못했습니다.")
            rawFormat == "TIFF" -> onNotice("JPEG 저장 완료. DNG 대신 다운로드의 Grain 폴더에 RAW TIFF를 저장했습니다.")
        }
    }

    private fun save(name: String, mime: String, archive: Boolean = false, write: (OutputStream) -> Unit): Uri {
        val cr = ctx.contentResolver
        val v = ContentValues().apply {
            put(MediaStore.MediaColumns.DISPLAY_NAME, name)
            put(MediaStore.MediaColumns.MIME_TYPE, mime)
            put(MediaStore.MediaColumns.RELATIVE_PATH, if (archive) "Download/Grain" else "Pictures/Grain")
            put(MediaStore.MediaColumns.IS_PENDING, 1)
        }
        val collection = if (archive) MediaStore.Downloads.EXTERNAL_CONTENT_URI else MediaStore.Images.Media.EXTERNAL_CONTENT_URI
        val uri = cr.insert(collection, v) ?: error("저장 실패")
        try {
            cr.openOutputStream(uri)!!.use(write)
            check(cr.update(uri, ContentValues().apply { put(MediaStore.MediaColumns.IS_PENDING, 0) }, null, null) == 1)
        } catch (e: Throwable) {
            cr.delete(uri, null, null) // don't leave a pending half-written file behind
            throw e
        }
        return uri
    }
}
