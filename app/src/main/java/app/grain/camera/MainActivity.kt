package app.grain.camera

import androidx.activity.compose.BackHandler
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.horizontalScroll
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.semantics.Role
import kotlinx.coroutines.delay
import android.Manifest
import android.widget.Toast
import android.content.Intent
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.graphics.SurfaceTexture
import android.net.Uri
import android.opengl.GLSurfaceView
import android.os.Bundle
import android.view.OrientationEventListener
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.gestures.detectTapGestures
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.compose.ui.viewinterop.AndroidView

class MainActivity : ComponentActivity() {
    private lateinit var glView: GLSurfaceView
    private lateinit var renderer: FilmRenderer
    private lateinit var cam: RawCamera
    private var texture: SurfaceTexture? = null
    private var deviceDeg = 0
    private var resumed = false

    private var status by mutableStateOf<String?>(null)
    private var thumb by mutableStateOf<Bitmap?>(null)
    private var lastUri: Uri? = null
    private var granted by mutableStateOf(false)
    private var crash by mutableStateOf<String?>(null)

    private val askCamera = registerForActivityResult(ActivityResultContracts.RequestPermission()) {
        granted = it
        openIfReady()
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        CrashReport.install(this)
        crash = CrashReport.previous(this)
        cam = RawCamera(this, { s -> runOnUiThread { status = s } }, { message ->
            runOnUiThread { Toast.makeText(applicationContext, message, Toast.LENGTH_LONG).show() }
        }) { uri, bmp ->
            runOnUiThread { lastUri = uri; thumb = bmp }
        }
        glView = GLSurfaceView(this).apply {
            setEGLContextClientVersion(2)
            preserveEGLContextOnPause = true
        }
        renderer = FilmRenderer(glView) { st -> runOnUiThread { texture = st; openIfReady() } }
        renderer.sceneEv = { cam.previewEv100 }
        glView.setRenderer(renderer)
        glView.renderMode = GLSurfaceView.RENDERMODE_WHEN_DIRTY
        object : OrientationEventListener(this) {
            override fun onOrientationChanged(o: Int) {
                if (o != ORIENTATION_UNKNOWN) deviceDeg = ((o + 45) / 90 * 90) % 360
            }
        }.enable()

        granted = checkSelfPermission(Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED
        if (!granted) askCamera.launch(Manifest.permission.CAMERA)
        setContent { Screen() }
    }

    override fun onResume() {
        super.onResume()
        resumed = true
        glView.onResume()
        openIfReady()
    }

    override fun onPause() {
        resumed = false
        cam.close()
        glView.onPause()
        super.onPause()
    }

    private fun openIfReady() {
        val st = texture ?: return
        if (granted && resumed) cam.open(st)
    }

    @Composable
    private fun Screen() {
        crash?.let { report ->
            AlertDialog(
                onDismissRequest = { crash = null },
                title = { Text("지난 실행이 비정상 종료됐어요") },
                text = {
                    Text(report, fontSize = 11.sp, modifier = Modifier.heightIn(max = 420.dp)
                        .verticalScroll(rememberScrollState()))
                },
                confirmButton = {
                    TextButton({
                        startActivity(Intent.createChooser(Intent(Intent.ACTION_SEND).setType("text/plain")
                            .putExtra(Intent.EXTRA_SUBJECT, "Pixel Camera 오류 보고").putExtra(Intent.EXTRA_TEXT, report), "오류 보고 보내기"))
                    }) { Text("공유") }
                },
                dismissButton = { TextButton({ crash = null }) { Text("닫기") } },
            )
        }
        var ev by remember { mutableFloatStateOf(0f) }
        var warmth by remember { mutableFloatStateOf(0f) }
        var tint by remember { mutableFloatStateOf(0f) }
        var grain by remember { mutableFloatStateOf(1f) }
        var halation by remember { mutableFloatStateOf(1f) }
        var stock by remember { mutableIntStateOf(cam.stock) }
        val settings = remember { getSharedPreferences("develop", MODE_PRIVATE) }
        var automatic by remember { mutableStateOf(settings.getBoolean("autoSensor", true)) }
        var showProfile by remember { mutableStateOf(false) }
        val capable = granted && cam.supportsSensorProfile(stock)
        val useSensor = automatic && capable
        if (showProfile) {
            val choose: (Boolean) -> Unit = { value ->
                automatic = value
                settings.edit().putBoolean("autoSensor", value).apply()
                showProfile = false
            }
            AlertDialog(
                onDismissRequest = { showProfile = false },
                containerColor = Color(0xFF21211F),
                titleContentColor = Color.White,
                textContentColor = Color(0xFFE5E1DA),
                title = { Text("필름 현상 방식") },
                text = {
                    Column(Modifier.verticalScroll(rememberScrollState())) {
                        Text("자동은 스마트폰 센서의 분광 감도 자료를 바탕으로 필름에 닿는 빛을 추정합니다. 표준은 기존 2.4 방식으로 현상합니다.")
                        Spacer(Modifier.height(12.dp))
                        Text(
                            if (capable) "이 기기의 현재 필름은 센서 보정을 지원합니다."
                            else "현재 카메라의 보정 정보를 확인할 수 없어 자동에서도 표준으로 현상합니다.",
                            color = Color(0xFFFFC46B),
                        )
                        Spacer(Modifier.height(12.dp))
                        Text("저장할 JPEG에 적용됩니다. 미리보기와 RAW는 바뀌지 않습니다. DNG 저장이 안 되면 다운로드의 Grain 폴더에 16비트 RAW TIFF를 저장합니다.")
                    }
                },
                confirmButton = {
                    TextButton(onClick = { choose(true) }) {
                        Text(if (automatic) "자동 ✓" else "자동", color = Color(0xFFFFC46B))
                    }
                },
                dismissButton = {
                    TextButton(onClick = { choose(false) }) {
                        Text(if (automatic) "표준" else "표준 ✓", color = Color.White)
                    }
                },
            )
        }
        LaunchedEffect(ev, warmth, tint, stock) {
            renderer.ev = ev; renderer.warmth = warmth; renderer.tint = tint; renderer.stock = stock
            glView.requestRender()
        }
        val w = cam.rawSize.width.toFloat(); val h = cam.rawSize.height.toFloat()
        val aspect = if (cam.sensorOrientation % 180 != 0) h / w else w / h

        val films = listOf("GRAIN 200", "TUNGSTEN 800", "HIE IR", "KODACHROME")
        val busy = status != null
        var zoom by remember { mutableIntStateOf(cam.zoom) }
        var panel by remember { mutableStateOf<Panel?>(null) }
        var control by remember(stock) { mutableIntStateOf(0) }
        var focus by remember { mutableStateOf<Offset?>(null) }
        val light = Color(0xFFF7F5EE)
        val amber = Color(0xFFFFBE65)
        BackHandler(panel != null) { panel = null }
        LaunchedEffect(focus) { delay(950); focus = null }

        Column(Modifier.fillMaxSize().background(Color(0xFF090909)).safeDrawingPadding()) {
            Row(Modifier.fillMaxWidth().height(56.dp).padding(start = 24.dp, end = 12.dp),
                verticalAlignment = Alignment.CenterVertically) {
                Spacer(Modifier.weight(1f))
                if (busy) {
                    Text(status.orEmpty(), color = amber, fontSize = 13.sp, modifier = Modifier.padding(end = 12.dp))
                } else {
                    val mode = if (useSensor) "센서" else "표준"
                    Row(Modifier.height(48.dp).clickable(role = Role.Button,
                        onClickLabel = "필름 현상 방식") { panel = null; showProfile = true }
                        .padding(horizontal = 12.dp), verticalAlignment = Alignment.CenterVertically) {
                        Text(mode, color = light, fontSize = 14.sp)
                        Chevron(false, light)
                    }
                }
            }
            Box(Modifier.weight(1f).fillMaxWidth(), contentAlignment = Alignment.Center) {
                Box(Modifier.aspectRatio(aspect)) {
                    if (granted) {
                        AndroidView({ glView }, Modifier.fillMaxSize().pointerInput(Unit) {
                            detectTapGestures { p ->
                                if (panel != null) panel = null
                                else if (status == null) {
                                    focus = p
                                    cam.focus(p.x / size.width, p.y / size.height)
                                }
                            }
                        })
                        focus?.let { point ->
                            Canvas(Modifier.fillMaxSize()) {
                                drawCircle(amber, 28.dp.toPx(), point, style = Stroke(1.5.dp.toPx()))
                            }
                        }
                        if (panel == null) {
                            Box(Modifier.align(Alignment.BottomCenter).padding(bottom = 10.dp)
                                .size(48.dp).clip(CircleShape)
                                .semantics { contentDescription = "줌 ${zoom}배, 눌러서 전환" }
                                .clickable(enabled = !busy, role = Role.Button) {
                                    zoom = 3 - zoom
                                    cam.zoom = zoom
                                }, contentAlignment = Alignment.Center) {
                                Box(Modifier.size(38.dp).background(Color(0xAA101010), CircleShape),
                                    contentAlignment = Alignment.Center) {
                                    Text("${zoom}×", color = if (zoom == 2) amber else light,
                                        fontWeight = FontWeight.Medium, fontSize = 14.sp)
                                }
                            }
                        }
                    } else {
                        Button({ askCamera.launch(Manifest.permission.CAMERA) }, Modifier.align(Alignment.Center),
                            colors = ButtonDefaults.buttonColors(containerColor = light, contentColor = Color.Black)) {
                            Text("카메라 권한 허용")
                        }
                    }
                }
                if (panel != null) {
                    Column(Modifier.align(Alignment.BottomCenter).fillMaxWidth()
                        .background(Color(0xF5111111)).verticalScroll(rememberScrollState())
                        .padding(vertical = 8.dp)) {
                        if (panel == Panel.Film) {
                            films.forEachIndexed { i, name ->
                                val active = i == stock
                                Row(Modifier.fillMaxWidth().heightIn(min = 50.dp)
                                    .semantics { contentDescription = "필름 $name" + if (active) ", 선택됨" else "" }
                                    .clickable(role = Role.Button) {
                                        stock = i; cam.stock = i; panel = null
                                    }.padding(horizontal = 26.dp), verticalAlignment = Alignment.CenterVertically) {
                                    Text(name, color = if (active) amber else light, fontSize = 14.sp,
                                        letterSpacing = 1.4.sp, fontWeight = FontWeight.Medium)
                                }
                            }
                        } else {
                            val labels = listOf("노출", "색온도", "틴트", "입자", "할레이션")
                            val visible = when (stock) {
                                2 -> listOf(0, 3, 4)
                                3 -> listOf(0, 1, 2, 3)
                                else -> listOf(0, 1, 2, 4)
                            }
                            val value = listOf(ev, warmth, tint, grain, halation)[control]
                            val set: (Float) -> Unit = { v ->
                                when (control) {
                                    0 -> ev = v
                                    1 -> warmth = v
                                    2 -> tint = v
                                    3 -> grain = v
                                    else -> halation = v
                                }
                            }
                            Row(Modifier.fillMaxWidth().horizontalScroll(rememberScrollState())
                                .padding(horizontal = 10.dp), horizontalArrangement = Arrangement.SpaceEvenly) {
                                visible.forEach { i ->
                                    Box(Modifier.heightIn(min = 48.dp).widthIn(min = 60.dp)
                                        .clickable(role = Role.Tab) { control = i }
                                        .padding(horizontal = 12.dp), contentAlignment = Alignment.Center) {
                                        Text(labels[i], fontSize = 14.sp, color = if (control == i) amber else light)
                                    }
                                }
                            }
                            Row(Modifier.padding(horizontal = 16.dp), verticalAlignment = Alignment.CenterVertically) {
                                val format = when (control) { 0 -> "%+.1f EV"; 1,2 -> "%+.2f"; else -> "×%.2f" }
                                Text(format.format(value), color = light, fontSize = 13.sp, modifier = Modifier.widthIn(min = 62.dp))
                                Slider(value, set, Modifier.weight(1f).semantics { contentDescription = labels[control] },
                                    valueRange = when (control) { 0 -> -2f..2f; 1,2 -> -1f..1f; else -> 0f..2f },
                                    colors = SliderDefaults.colors(thumbColor = amber, activeTrackColor = light, inactiveTrackColor = Color.DarkGray))
                                TextButton({ set(if (control >= 3) 1f else 0f) }) {
                                    Text("초기화", color = light, fontSize = 13.sp)
                                }
                            }
                        }
                    }
                }
            }
            Row(Modifier.align(Alignment.CenterHorizontally).height(54.dp)
                .clickable(enabled = !busy, role = Role.Button, onClickLabel = "필름 선택") {
                    panel = if (panel == Panel.Film) null else Panel.Film
                }.padding(horizontal = 18.dp), verticalAlignment = Alignment.CenterVertically) {
                Text(films[stock], fontSize = 14.sp, letterSpacing = 1.5.sp,
                    color = light, fontWeight = FontWeight.Medium)
                Chevron(panel != Panel.Film, light)
            }
            Row(Modifier.fillMaxWidth().padding(start = 29.dp, end = 29.dp, bottom = 22.dp),
                horizontalArrangement = Arrangement.SpaceBetween, verticalAlignment = Alignment.CenterVertically) {
                Box(Modifier.size(52.dp).clip(RoundedCornerShape(12.dp))
                    .background(Color(0xFF1C1C1C))
                    .semantics { contentDescription = "마지막 사진 열기" }
                    .clickable(enabled = lastUri != null, role = Role.Button) {
                        runCatching {
                            startActivity(Intent(Intent.ACTION_VIEW).setDataAndType(lastUri, "image/jpeg")
                                .addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION))
                        }
                    }, contentAlignment = Alignment.Center) {
                    val picture = thumb
                    if (picture != null) Image(picture.asImageBitmap(), null, Modifier.fillMaxSize(), contentScale = ContentScale.Crop)
                    else Canvas(Modifier.size(22.dp)) {
                        val stroke = 1.5.dp.toPx()
                        drawRoundRect(light, cornerRadius = androidx.compose.ui.geometry.CornerRadius(4.dp.toPx()), style = Stroke(stroke))
                        drawCircle(light, 2.dp.toPx(), Offset(size.width*.68f, size.height*.32f))
                        drawLine(light, Offset(0f,size.height*.76f), Offset(size.width*.37f,size.height*.42f), stroke)
                        drawLine(light, Offset(size.width*.37f,size.height*.42f), Offset(size.width*.94f,size.height*.94f), stroke)
                    }
                }
                Box(Modifier.size(80.dp).border(2.dp, light, CircleShape).clip(CircleShape)
                    .semantics { contentDescription = "촬영" }
                    .clickable(enabled = !busy && granted, role = Role.Button) {
                        panel = null
                        cam.shoot(deviceDeg, floatArrayOf(ev, warmth, tint, if (stock >= 2) grain else 1f, halation, stock.toFloat()), useSensor)
                    }, contentAlignment = Alignment.Center) {
                    if (busy) CircularProgressIndicator(Modifier.size(60.dp), color = amber, strokeWidth = 2.dp)
                    else Box(Modifier.size(68.dp).background(light, CircleShape))
                }
                val editing = panel == Panel.Adjust
                Box(Modifier.size(52.dp).clip(CircleShape)
                    .semantics { contentDescription = if (editing) "조절 닫기" else "사진 조절" }
                    .clickable(enabled = !busy, role = Role.Button) {
                        panel = if (editing) null else Panel.Adjust
                    }, contentAlignment = Alignment.Center) {
                    Canvas(Modifier.size(25.dp)) {
                        val color = if (editing) amber else light
                        val stroke = 1.7.dp.toPx()
                        listOf(.34f,.71f,.34f).forEachIndexed { i,x ->
                            val y = size.height * (.15f + i*.35f)
                            val r = 2.7.dp.toPx()
                            val cx = size.width*x
                            drawLine(color, Offset(0f,y), Offset(cx-r,y), stroke, StrokeCap.Round)
                            drawLine(color, Offset(cx+r,y), Offset(size.width,y), stroke, StrokeCap.Round)
                            drawCircle(color,r,Offset(cx,y),style=Stroke(stroke))
                        }
                    }
                }
            }
        }
    }

    private enum class Panel { Film, Adjust }

    @Composable
    private fun Chevron(up: Boolean, color: Color) {
        Canvas(Modifier.padding(start = 9.dp).size(10.dp)) {
            val y = size.height * if (up) .7f else .3f
            val mid = Offset(size.width / 2, size.height - y)
            drawLine(color, Offset(0f,y), mid, 1.5.dp.toPx(), StrokeCap.Round)
            drawLine(color, mid, Offset(size.width,y), 1.5.dp.toPx(), StrokeCap.Round)
        }
    }
}
