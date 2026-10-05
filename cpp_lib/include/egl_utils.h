#pragma once
#include <EGL/egl.h>      // EGLDisplay, EGLContext, EGLSurface
#include <EGL/eglext.h>   // EGL extention declarations
#include <GLES3/gl3.h>    // GLES 3 headers / structures
#include <GLES2/gl2ext.h> // imports GLES extention tags (GL_TEXTURE_EXTERNAL_OES)
#include <android/native_window.h>
#include <android/hardware_buffer.h>
#include <unordered_map>
#include <vector>

// function pointer variables declared in eglext.h and glext.h. Look at what comes after 'get', that is the purpose of these function pointers.
extern PFNEGLGETNATIVECLIENTBUFFERANDROIDPROC fn_eglGetNativeClientBufferANDROID; // the ANativeWindow object
extern PFNEGLCREATEIMAGEKHRPROC fn_eglCreateImageKHR;                             // creates EGLImage
extern PFNEGLDESTROYIMAGEKHRPROC fn_eglDestroyImageKHR;                           // destroy EGLImage when no longer needed / resaurce dealocated
extern PFNGLEGLIMAGETARGETTEXTURE2DOESPROC fn_glEGLImageTargetTexture2DOES;       // the binding of EGLImage to the target -> GL_TEXTURE_EXTERNAL_OES

class EGLManager
{
public:
    EGLManager();
    ~EGLManager();

    bool InitializeEGL(ANativeWindow *window);
    void ReleaseEGL();
    GLuint InitGLExternalTexture();
    EGLImageKHR BindHardwareBuffer(AHardwareBuffer *buffer, GLuint textureId);
    void SwapBuffers();

    bool InitShaders();
    void DrawTexture(GLuint textureId);
    void DrawLandmarks(const std::vector<float> &projectedCoordinates);
    void UploadDeltaTexture(const uint8_t* rgbBytes256);
    void DrawStrokeEffect(
        const std::vector<float> &meshVertexData,
        GLuint textureId,
        bool hasDelta,
        float deltaStrength = 1.0f,
        float smoothingStrength = 0.0f,
        float blurDirX = 0.0f,
        float blurDirY = 0.0f,
        float texelWidth = 0.0f,
        float texelHeight = 0.0f);

private:
    EGLDisplay display_;
    EGLConfig config_;
    EGLContext context_;
    EGLSurface surface_;
    ANativeWindow *nativeWindow_;
    bool extensionsLoaded_;

    bool loadExtentions();

    GLuint programId_ = 0;
    GLuint vao_ = 0;
    GLuint vbo_ = 0;
    GLint textureUniformLocation_ = -1;
    GLuint pointProgramId_ = 0;
    GLuint landmarkVao_ = 0;
    GLuint landmarkVbo_ = 0;

    GLuint strokeProgramId_ = 0;
    GLuint strokeVao_ = 0;
    GLuint strokeVbo_ = 0;
    GLuint strokeEbo_ = 0;
    GLint strokeTextureUniformLocation_ = 0;
    GLsizei numTriangleIndices_ = 0;

    GLuint deltaTextureId_ = 0;
    GLint strokeDeltaTextureLoc_ = -1;
    GLint strokeHasDeltaLoc_ = -1;
    GLint strokeDeltaStrengthLoc_ = -1;
    GLint strokeSmoothingStrengthLoc_ = -1;
    GLint strokeBlurDirectionLoc_ = -1;
    GLint strokeTexelSizeLoc_ = -1;

    std::unordered_map<AHardwareBuffer *, EGLImageKHR> eglImageCache_;
};

struct Shaders
{
    static constexpr const char *VERTEX_SOURCE = R"glsl(
        #version 300 es
        layout(location = 0) in vec4 position;
        layout(location = 1) in vec2 texCoords;
        out vec2 v_texCoords;
        void main() {
            gl_Position = position;
            v_texCoords = texCoords;
        }
    )glsl";

    static constexpr const char *FRAGMENT_SOURCE = R"glsl(
        #version 300 es
        #extension GL_OES_EGL_image_external_essl3 : require
        precision mediump float;
        in vec2 v_texCoords;
        out vec4 outColor;
        uniform samplerExternalOES u_texture;
        void main() {
            outColor = texture(u_texture, v_texCoords);
        }
    )glsl";

    static constexpr const char *POINT_VERTEX_SOURCE = R"glsl(
        #version 300 es
        layout(location = 0) in vec2 a_position;
        void main() {
            gl_Position = vec4(a_position, 0.0, 1.0);
            gl_PointSize = 8.0;
        }
    )glsl";

    static constexpr const char *POINT_FRAGMENT_SOURCE = R"glsl(
        #version 300 es
        precision highp float;
        out vec4 outColor;
        void main() {
            vec2 circCoord = 2.0 * gl_PointCoord - 1.0;
            if (dot(circCoord, circCoord) > 1.0) {
                discard;
            }
            outColor = vec4(0.0, 1.0, 0.0, 1.0); // Green
        }
    )glsl";
    static constexpr const char *STROKE_VERTEX_SOURCE = R"glsl(
        #version 300 es
        layout(location = 0) in vec2 a_displacedPosition;
        layout(location = 1) in vec2 a_originalTexCoords;
        layout(location = 2) in vec2 a_deltaCoords;
        layout(location = 3) in float a_edgeWeight;
        layout(location = 4) in float a_smileLineWeight;

        out highp vec2 v_texCoords;
        out highp vec2 v_deltaCoords;
        out highp float v_edgeWeight;
        out highp float v_smileLineWeight;

        void main() {
            gl_Position = vec4(a_displacedPosition, 0.0, 1.0);
            v_texCoords = a_originalTexCoords;
            v_deltaCoords = a_deltaCoords;
            v_edgeWeight = a_edgeWeight;
            v_smileLineWeight = a_smileLineWeight;
        }
    )glsl";
    static constexpr const char *STROKE_FRAGMENT_SOURCE = R"glsl(
        #version 300 es
        #extension GL_OES_EGL_image_external_essl3 : require
        precision highp float;

        in highp vec2 v_texCoords;
        in highp vec2 v_deltaCoords;
        in highp float v_edgeWeight;
        in highp float v_smileLineWeight;
        out vec4 outColor;

        uniform samplerExternalOES u_texture;
        uniform sampler2D u_deltaTexture;
        uniform bool u_hasDelta;
        uniform float u_deltaStrength;
        uniform float u_smoothingStrength;
        uniform vec2 u_blurDirection;
        uniform vec2 u_texelSize;

        vec3 softenCreaseShadow(vec3 centerColor, vec2 uv, float weight) {
            if (weight < 0.01 || u_smoothingStrength < 0.01) {
                return centerColor;
            }

            const int RADIUS_X = 3;
            const int RADIUS_Y = 1;
            const float spatialSigmaX = 1.6;
            const float spatialSigmaY = 1.2;
            const float colorSigma = 0.15;

            vec3 accumColor = centerColor;
            float accumWeight = 1.0;

            vec2 stepX = u_blurDirection * u_texelSize * 2.6;
            vec2 stepY = vec2(-u_blurDirection.y, u_blurDirection.x) * u_texelSize * 2.0;

            for (int i = -RADIUS_X; i <= RADIUS_X; ++i) {
                if (i == 0) continue;
                vec2 sampleUV = uv + float(i) * stepX;
                vec3 sampleColor = texture(u_texture, sampleUV).rgb;

                float spatialWeight = exp(-float(i * i) / (2.0 * spatialSigmaX * spatialSigmaX));
                float colorDiff = length(sampleColor - centerColor);
                float colorWeight = exp(-(colorDiff * colorDiff) / (2.0 * colorSigma * colorSigma));

                float luminanceDiff = dot(sampleColor - centerColor, vec3(0.299, 0.587, 0.114));
                float shadowInfillBias = (luminanceDiff > 0.0) ? 1.7 : 1.0;

                float sampleWeight = spatialWeight * colorWeight * shadowInfillBias;
                accumColor += sampleColor * sampleWeight;
                accumWeight += sampleWeight;
            }

            for (int j = -RADIUS_Y; j <= RADIUS_Y; ++j) {
                if (j == 0) continue;
                vec2 sampleUV = uv + float(j) * stepY;
                vec3 sampleColor = texture(u_texture, sampleUV).rgb;

                float spatialWeight = exp(-float(j * j) / (2.0 * spatialSigmaY * spatialSigmaY));
                float colorDiff = length(sampleColor - centerColor);
                float colorWeight = exp(-(colorDiff * colorDiff) / (2.0 * colorSigma * colorSigma));

                float luminanceDiff = dot(sampleColor - centerColor, vec3(0.299, 0.587, 0.114));
                float shadowInfillBias = (luminanceDiff > 0.0) ? 1.7 : 1.0;

                float sampleWeight = spatialWeight * colorWeight * shadowInfillBias;
                accumColor += sampleColor * sampleWeight;
                accumWeight += sampleWeight;
            }

            vec3 smoothedColor = accumColor / accumWeight;
            float blendAmount = clamp(weight * u_smoothingStrength * 0.85, 0.0, 0.85);
            return mix(centerColor, smoothedColor, blendAmount);
        }

        void main() {
            vec3 cameraPixel = texture(u_texture, v_texCoords).rgb;
            cameraPixel = softenCreaseShadow(cameraPixel, v_texCoords, v_smileLineWeight);
            if (!u_hasDelta) {
                outColor = vec4(cameraPixel, 1.0);
                return;
            }
            vec3 delta = (texture(u_deltaTexture, v_deltaCoords).rgb * 255.0 - 128.0) / 127.0;
            vec2 edge = min(v_deltaCoords, 1.0 - v_deltaCoords);
            float feather = smoothstep(0.0, 0.05, min(edge.x, edge.y)) * v_edgeWeight;
            outColor = vec4(clamp(cameraPixel + delta * feather * u_deltaStrength, 0.0, 1.0), 1.0);
        }
    )glsl";
};
