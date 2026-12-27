package app.grain.camera

import android.graphics.SurfaceTexture
import android.opengl.GLES11Ext
import android.opengl.GLES20.*
import android.opengl.GLSurfaceView
import java.nio.ByteBuffer
import java.nio.ByteOrder
import javax.microedition.khronos.egl.EGLConfig
import javax.microedition.khronos.opengles.GL10

/** Draws the camera preview through the viewfinder film shader. */
class FilmRenderer(private val view: GLSurfaceView, private val onTexture: (SurfaceTexture) -> Unit) : GLSurfaceView.Renderer {
    @Volatile var ev = 0f
    @Volatile var warmth = 0f
    @Volatile var tint = 0f
    @Volatile var stock = 0
    /** EV at ISO 100 of the preview exposure: how dark the scene is (night key, artificial-light cast). */
    @Volatile var sceneEv: () -> Float = { 99f }

    private var st: SurfaceTexture? = null
    private var tex = 0
    private var prog = 0
    private val cubes = IntArray(4)
    private var vw = 1
    private var vh = 1
    private val m = FloatArray(16)
    private val quad = ByteBuffer.allocateDirect(32).order(ByteOrder.nativeOrder()).asFloatBuffer()
        .put(floatArrayOf(-1f, -1f, 1f, -1f, -1f, 1f, 1f, 1f)).also { it.position(0) }

    override fun onSurfaceCreated(gl: GL10?, config: EGLConfig?) {
        st?.release()
        val t = IntArray(1)
        glGenTextures(1, t, 0)
        tex = t[0]
        glBindTexture(GLES11Ext.GL_TEXTURE_EXTERNAL_OES, tex)
        glTexParameteri(GLES11Ext.GL_TEXTURE_EXTERNAL_OES, GL_TEXTURE_MIN_FILTER, GL_LINEAR)
        glTexParameteri(GLES11Ext.GL_TEXTURE_EXTERNAL_OES, GL_TEXTURE_MAG_FILTER, GL_LINEAR)
        glTexParameteri(GLES11Ext.GL_TEXTURE_EXTERNAL_OES, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE)
        glTexParameteri(GLES11Ext.GL_TEXTURE_EXTERNAL_OES, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE)
        cubes.fill(0)
        prog = program()
        val s = SurfaceTexture(tex)
        s.setOnFrameAvailableListener { view.requestRender() }
        st = s
        onTexture(s)
    }

    override fun onSurfaceChanged(gl: GL10?, width: Int, height: Int) {
        vw = width; vh = height
    }

    override fun onDrawFrame(gl: GL10?) {
        val s = st ?: return
        s.updateTexImage()
        s.getTransformMatrix(m)
        glViewport(0, 0, vw, vh)
        glUseProgram(prog)
        glActiveTexture(GL_TEXTURE0)
        glBindTexture(GLES11Ext.GL_TEXTURE_EXTERNAL_OES, tex)
        glUniform1i(glGetUniformLocation(prog, "uTex0"), 0)
        glUniformMatrix4fv(glGetUniformLocation(prog, "uTexM"), 1, false, m, 0)
        val index = stock.coerceIn(0,3)
        if (cubes[index] == 0) {
            glActiveTexture(GL_TEXTURE1)
            glGenTextures(1,cubes,index)
            glBindTexture(GL_TEXTURE_2D,cubes[index])
            val cube = ByteBuffer.allocateDirect(33*33*33*4)
            Core.filmPreview(cube,index)
            glTexImage2D(GL_TEXTURE_2D,0,GL_RGBA,1089,33,0,GL_RGBA,GL_UNSIGNED_BYTE,cube)
            glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_MIN_FILTER,GL_LINEAR)
            glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_MAG_FILTER,GL_LINEAR)
            glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_WRAP_S,GL_CLAMP_TO_EDGE)
            glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_WRAP_T,GL_CLAMP_TO_EDGE)
            glActiveTexture(GL_TEXTURE0)
        } else {
            glActiveTexture(GL_TEXTURE1)
            glBindTexture(GL_TEXTURE_2D,cubes[index])
            glActiveTexture(GL_TEXTURE0)
        }
        glUniform1i(glGetUniformLocation(prog,"uCube"),1)
        val sev=sceneEv()
        val night=when(index){
            3 -> 0f
            1 -> ((7f-sev)*.35f).coerceIn(0f,1.3f)
            else -> ((5f-sev)*.2f).coerceIn(0f,.7f)
        }
        glUniform1f(glGetUniformLocation(prog,"uEv"),ev-night)
        glUniform1f(glGetUniformLocation(prog,"uWarm"),if(index==2) 0f else warmth)
        glUniform1f(glGetUniformLocation(prog,"uTint"),if(index==2) 0f else tint)
        val a = glGetAttribLocation(prog, "aPos")
        glEnableVertexAttribArray(a)
        glVertexAttribPointer(a, 2, GL_FLOAT, false, 0, quad)
        glDrawArrays(GL_TRIANGLE_STRIP, 0, 4)
    }

    private fun program(): Int {
        fun shader(type: Int, src: String) = glCreateShader(type).also {
            glShaderSource(it, src)
            glCompileShader(it)
            val ok = IntArray(1)
            glGetShaderiv(it, GL_COMPILE_STATUS, ok, 0)
            check(ok[0] != 0) { glGetShaderInfoLog(it) }
        }
        return glCreateProgram().also {
            glAttachShader(it, shader(GL_VERTEX_SHADER, VERT))
            glAttachShader(it, shader(GL_FRAGMENT_SHADER, FRAG))
            glLinkProgram(it)
        }
    }
}
