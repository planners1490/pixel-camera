package app.grain.camera

// Viewfinder uses the native non-spatial model on an ISP image. The final
// RAW meter, per-frame NIR inference and spatial processes run at capture.
const val VERT = """
attribute vec2 aPos;
uniform mat4 uTexM;
varying vec2 vUv;
void main() {
    vUv = (uTexM * vec4(aPos * 0.5 + 0.5, 0.0, 1.0)).xy;
    gl_Position = vec4(aPos, 0.0, 1.0);
}
"""

// matrices are written row by row and applied as `v * M` (GLSL is column-major)
const val FRAG = """#extension GL_OES_EGL_image_external : require
precision highp float;
uniform samplerExternalOES uTex0;
varying vec2 vUv;
uniform float uEv, uWarm, uTint;
uniform highp sampler2D uCube;
vec3 film(vec3 e) {
    vec3 xyz = clamp((log2(max(e / 0.18, vec3(0.00390625))) + 8.0) / 0.375, 0.0, 32.0);
    float z = min(floor(xyz.z), 31.0);
    vec2 uv = (vec2(xyz.x + 33.0*z, xyz.y) + 0.5) / vec2(1089.0,33.0);
    return mix(texture2D(uCube,uv).rgb,texture2D(uCube,uv+vec2(1.0/33.0,0.0)).rgb,xyz.z-z);
}

const mat3 TO2020 = mat3(0.6274, 0.3293, 0.0433, 0.0691, 0.9195, 0.0114, 0.0164, 0.0880, 0.8956);

void main() {
    vec3 s=texture2D(uTex0,vUv).rgb;
    vec3 lin=mix(s/12.92,pow((s+0.055)/1.055,vec3(2.4)),step(vec3(0.04045),s));
    vec3 e=(lin*TO2020)*exp2(vec3(uEv)+0.08*vec3(uWarm,-uTint,-uWarm));
    gl_FragColor=vec4(film(e),1.0);
}
"""
