/*
 * NV2A render back end on Direct3D 11 (kernel/nv2a_backend.h).
 *
 * RECOMP_GPU=1 hands the executor's clears and draws to the host GPU instead
 * of the software rasteriser; RECOMP_GPU=ab keeps the software rasteriser
 * drawing into guest memory as well and compares the two pictures of every
 * frame ("[AB]" lines; RECOMP_AB_DUMP=<prefix> also writes the GPU frame and a
 * difference image every RECOMP_AB_EVERY flips, default 60). Software is the
 * reference: this file is built up phase by phase (F:\BruteForce\
 * gpu_backend_plan.md) and each phase is judged by those diffs.
 *
 * Phase 1: the device, colour and depth surfaces keyed by guest address,
 * clears (clear rect, channel mask, depth and stencil), blend, depth,
 * colour-mask and stencil state, and the frame written back into guest
 * memory at the flip (present_sync), where the window and the frame dumps
 * read it. Phase 2: every vertex output (four texture coordinate sets, both
 * colours, fog) with perspective, polygon offset as depth bias, alpha test.
 * Phase 3: the four stages' textures -- DXT straight up as BC1-3, everything
 * else through the executor's own decoder (palettes, cube faces) -- cached by
 * content hash, a render target read as a texture bound directly, and
 * samplers as the software rasteriser samples (level 0; bilinear when the
 * filter asks). Until the combiners (phase 4) the pixel is stage 0 times the
 * diffuse colour. Render-to-texture formats, depth as a texture and
 * occlusion queries come later.
 *
 * Everything runs on the executor's thread, one call at a time, so there is
 * no locking; the device is created on the first call.
 */
#if defined(_WIN32)
#define COBJMACROS
#include <windows.h>
#include <d3d11.h>
#include <d3dcompiler.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stddef.h>
#include "kernel/nv2a_backend.h"

extern ptrdiff_t xbox_GetMemoryOffset(void);

static uint8_t *guest(uint32_t va)
{
    return (uint8_t *)(intptr_t)xbox_GetMemoryOffset() + va;
}

static ID3D11Device        *s_dev;
static ID3D11DeviceContext *s_ctx;
static ID3D11VertexShader  *s_vs, *s_vs_clear, *s_vs_full;
static ID3D11PixelShader   *s_ps, *s_ps_clear, *s_ps_full, *s_ps_zconv;
static ID3D11InputLayout   *s_layout, *s_layout_full;
static ID3D11Buffer        *s_cb, *s_vb, *s_cb_rc;
static ID3D11RasterizerState *s_rs;
static int s_failed, s_ab;
static unsigned s_flips;

#define VB_BYTES (32u << 20)
static uint32_t s_vb_pos;

/* ---- shaders ------------------------------------------------------------ */

typedef struct {
    float surf[2];        /* surface size in pixels */
    float depth_inv;      /* 1 / the depth format's full scale */
    float clear_z;        /* clear: depth in [0, 1] */
    float clear_col[4];   /* clear: RGBA */
    float st0_size[2];    /* stage 0 texture size, for texel coordinates */
    float st0_mode;       /* stage 0 SHADER_STAGE_PROGRAM mode */
    float st0_norm;       /* 1: coordinates normalised, 0: texels */
    float alpha_ref;      /* 0..255 */
    float alpha_func;     /* GL compare - 0x200 */
    float alpha_on;
    float pad0;
} Constants;

typedef struct {
    uint32_t cw[8][4];        /* colour ICW, alpha ICW, colour OCW, alpha OCW */
    float    c0[8][4], c1[8][4];
    uint32_t misc[4];         /* control, final0, final1, stage program */
    float    fc0[4], fc1[4];
    float    fogc[4];
    float    st_info[4][4];   /* width, height, normalised, has a texture */
    uint32_t flags[4];        /* use combiners, fixed textured, clip plane mode, cube mask */
    uint32_t shadow[4];       /* mask of depth-texture stages */
    float    zscale[4];
} RcConstants;

static const char k_hlsl[] =
    "cbuffer C : register(b0) { float2 surf; float depth_inv; float clear_z; float4 clear_col;\n"
    "  float2 st0_size; float st0_mode; float st0_norm; float alpha_ref; float alpha_func; float alpha_on; float pad0; };\n"
    "struct VI { float4 p : POSITION; float4 c : COLOR; float2 uv : TEXCOORD0; };\n"
    "struct VO { float4 p : SV_Position; float4 c : COLOR; float2 uv : TEXCOORD0; };\n"
    /* Surface pixels and 1/w in; clip space out, so the GPU interpolates
     * with perspective exactly as it would have from the program's oPos. */
    "VO vs_main(VI i) {\n"
    "  VO o; float w = 1.0 / i.p.w;\n"
    "  float x = i.p.x / surf.x * 2.0 - 1.0, y = 1.0 - i.p.y / surf.y * 2.0;\n"
    "  o.p = float4(x * w, y * w, i.p.z * depth_inv * w, w);\n"
    "  o.c = i.c; o.uv = i.uv; return o; }\n"
    "float4 ps_main(VO i) : SV_Target { return i.c; }\n"
    /* A full-surface triangle at the clear depth; the scissor is the rect. */
    "VO vs_clear(uint id : SV_VertexID) {\n"
    "  VO o; float2 t = float2((id << 1) & 2, id & 2);\n"
    "  o.p = float4(t * float2(2, -2) + float2(-1, 1), clear_z, 1);\n"
    "  o.c = clear_col; o.uv = float2(0, 0); return o; }\n"
    "float4 ps_clear(VO i) : SV_Target { return i.c; }\n"
    /* Depth and stencil as the bytes of the guest's Z24S8 dword (z << 8 | s),
     * read as LIN_R8G8B8A8 (clear_z < 0.5: A = s, RGB = z high to low) or
     * LIN_A8R8G8B8 (A = z high, R, G = z, B = s): the texel the software
     * decoder makes of the same bytes. */
    "Texture2D<float> zdepth : register(t0); Texture2D<uint2> zsten : register(t1);\n"
    "float4 ps_zconv(float4 p : SV_Position) : SV_Target {\n"
    "  int3 xy = int3((int2)p.xy, 0); uint s = zsten.Load(xy).y;\n"
    "  uint z = (uint)round(saturate(zdepth.Load(xy)) * 16777215.0);\n"
    "  if (clear_col.x > 0.5) s = 255;\n"
    "  if (clear_z < 0.5) return float4((z >> 16) & 255, (z >> 8) & 255, z & 255, s) / 255.0;\n"
    "  return float4((z >> 8) & 255, z & 255, s, (z >> 16) & 255) / 255.0; }\n"
    "/* Phase 2-4: every output of the vertex program, then the register\n"
    " * combiners, ported from the software evaluator (kernel/nv2a_combiner.c,\n"
    " * rc_stage_fetch in nv2a_pb_exec.c) so the two agree. Colours and the fog\n"
    " * factor are interpolated linearly in screen space, as the software\n"
    " * rasteriser does; texture coordinates with perspective. */\n"
    "cbuffer RC : register(b1) {\n"
    "  uint4 rc_cw[8];     /* x colour ICW, y alpha ICW, z colour OCW, w alpha OCW */\n"
    "  float4 rc_c0[8];    /* C0 per stage, COMBINERCOUNT already resolved */\n"
    "  float4 rc_c1[8];\n"
    "  uint4 rc_misc;      /* x control, y final0, z final1, w stage program */\n"
    "  float4 rc_fc0;\n"
    "  float4 rc_fc1;\n"
    "  float4 rc_fogc;     /* fog colour, rgb */\n"
    "  float4 st_info[4];  /* x width, y height, z normalised, w has a texture */\n"
    "  uint4 rc_flags;     /* x use combiners, y fixed path textured, z clip plane mode, w cube mask */\n"
    "  uint4 rc_shadow;    /* x mask of stages reading a depth texture (compare in the sampler) */\n"
    "  float4 rc_zscale;   /* per stage: 1 / the depth format's full scale */\n"
    "};\n"
    "Texture2D tex0 : register(t0); Texture2D tex1 : register(t1);\n"
    "Texture2D tex2 : register(t2); Texture2D tex3 : register(t3);\n"
    "TextureCube cube0 : register(t4); TextureCube cube1 : register(t5);\n"
    "TextureCube cube2 : register(t6); TextureCube cube3 : register(t7);\n"
    "SamplerState smp0 : register(s0); SamplerState smp1 : register(s1);\n"
    "SamplerState smp2 : register(s2); SamplerState smp3 : register(s3);\n"
    "SamplerComparisonState cmp0 : register(s4); SamplerComparisonState cmp1 : register(s5);\n"
    "SamplerComparisonState cmp2 : register(s6); SamplerComparisonState cmp3 : register(s7);\n"
    /* A depth texture: the stored depth compared with r/q, filtered (PCF). */
    "float shadow2d(int st, float2 uv, float ref) {\n"
    "  if (st == 0) return tex0.SampleCmpLevelZero(cmp0, uv, ref);\n"
    "  if (st == 1) return tex1.SampleCmpLevelZero(cmp1, uv, ref);\n"
    "  if (st == 2) return tex2.SampleCmpLevelZero(cmp2, uv, ref);\n"
    "  return tex3.SampleCmpLevelZero(cmp3, uv, ref); }\n"
    "\n"
    "struct VF { float4 p : POSITION; float4 d0 : COLOR0; float4 d1 : COLOR1; float4 fog : FOG;\n"
    "  float4 t0 : TEXCOORD0; float4 t1 : TEXCOORD1; float4 t2 : TEXCOORD2; float4 t3 : TEXCOORD3; };\n"
    "struct PF { float4 p : SV_Position;\n"
    "  noperspective float4 d0 : COLOR0; noperspective float4 d1 : COLOR1; noperspective float fogf : FOG;\n"
    "  float4 t0 : TEXCOORD0; float4 t1 : TEXCOORD1; float4 t2 : TEXCOORD2; float4 t3 : TEXCOORD3; };\n"
    "\n"
    "PF vs_full(VF i) {\n"
    "  PF o; float w = i.p.w;\n"
    "  float x = i.p.x / surf.x * 2.0 - 1.0, y = 1.0 - i.p.y / surf.y * 2.0;\n"
    "  o.p = float4(x * w, y * w, i.p.z * depth_inv * w, w);\n"
    "  o.d0 = i.d0; o.d1 = i.d1; o.fogf = i.fog.w;\n"
    "  o.t0 = i.t0; o.t1 = i.t1; o.t2 = i.t2; o.t3 = i.t3;\n"
    "  return o;\n"
    "}\n"
    "\n"
    "/* The alpha test on the 8-bit alpha, as the software rasteriser does. */\n"
    "bool alpha_pass(float a) {\n"
    "  float v = floor(a * 255.0 + 0.5), r = alpha_ref; int f = (int)alpha_func;\n"
    "  if (f == 0) return false; if (f == 1) return v < r; if (f == 2) return v == r;\n"
    "  if (f == 3) return v <= r; if (f == 4) return v > r; if (f == 5) return v != r;\n"
    "  if (f == 6) return v >= r; return true;\n"
    "}\n"
    "\n"
    "float4 sample2d(int st, float2 uv) {\n"
    "  if (st == 0) return tex0.Sample(smp0, uv);\n"
    "  if (st == 1) return tex1.Sample(smp1, uv);\n"
    "  if (st == 2) return tex2.Sample(smp2, uv);\n"
    "  return tex3.Sample(smp3, uv);\n"
    "}\n"
    "float4 sample_cube(int st, float3 d) {\n"
    "  if (st == 0) return cube0.Sample(smp0, d);\n"
    "  if (st == 1) return cube1.Sample(smp1, d);\n"
    "  if (st == 2) return cube2.Sample(smp2, d);\n"
    "  return cube3.Sample(smp3, d);\n"
    "}\n"
    "/* A stage's texel at normalised or texel coordinates (st_info.z). A stage\n"
    " * with no usable texture reads white, as in software. */\n"
    "float4 texel(int st, float2 uv) {\n"
    "  if (st_info[st].w < 0.5) return float4(1, 1, 1, 1);\n"
    "  if (st_info[st].z < 0.5) uv /= st_info[st].xy;\n"
    "  return sample2d(st, uv);\n"
    "}\n"
    "\n"
    "/* What texture stage st contributes, by its SHADER_STAGE_PROGRAM mode. */\n"
    "float4 stage_fetch(int st, float4 c) {\n"
    "  uint mode = (rc_misc.w >> (st * 5)) & 31;\n"
    "  if (mode == 0) return float4(0, 0, 0, 1);\n"
    "  if (mode == 1 || mode == 2) {\n"
    "    float q = c.w != 0.0 ? c.w : 1.0;\n"
    "    if ((rc_shadow.x >> st) & 1) {\n"
    "      if (st_info[st].w < 0.5) return float4(1, 1, 1, 1);\n"
    "      float2 uv = c.xy / q; if (st_info[st].z < 0.5) uv /= st_info[st].xy;\n"
    "      return shadow2d(st, uv, c.z / q * rc_zscale[st]).xxxx;\n"
    "    }\n"
    "    return texel(st, c.xy / q);\n"
    "  }\n"
    "  if (mode == 3) {\n"
    "    if ((rc_flags.w >> st) & 1) {\n"
    "      if (st_info[st].w < 0.5) return float4(1, 1, 1, 1);\n"
    "      return sample_cube(st, c.xyz);\n"
    "    }\n"
    "    return texel(st, c.xy);\n"
    "  }\n"
    "  if (mode == 4) return saturate(c);\n"
    "  if (mode == 5) {\n"
    "    [unroll] for (int j = 0; j < 4; j++) {\n"
    "      uint ge = (rc_flags.z >> (st * 4 + j)) & 1;\n"
    "      if (ge ? c[j] >= 0.0 : c[j] < 0.0) discard;\n"
    "    }\n"
    "    return float4(0, 0, 0, 0);\n"
    "  }\n"
    "  return float4(0, 0, 0, 0);       /* bump and dot-product modes: as software */\n"
    "}\n"
    "\n"
    "float map_in(float x, uint b) {\n"
    "  float p = max(x, 0.0); uint m = (b >> 5) & 7;\n"
    "  if (m == 0) return p;\n"
    "  if (m == 1) return 1.0 - saturate(x);\n"
    "  if (m == 2) return 2.0 * p - 1.0;\n"
    "  if (m == 3) return -2.0 * p + 1.0;\n"
    "  if (m == 4) return p - 0.5;\n"
    "  if (m == 5) return -p + 0.5;\n"
    "  if (m == 6) return x;\n"
    "  return -x;\n"
    "}\n"
    "float3 map_out(float3 x, uint m) {\n"
    "  if (m == 0x08) return x - 0.5;\n"
    "  if (m == 0x10) return x * 2.0;\n"
    "  if (m == 0x18) return (x - 0.5) * 2.0;\n"
    "  if (m == 0x20) return x * 4.0;\n"
    "  if (m == 0x30) return x * 0.5;\n"
    "  return x;\n"
    "}\n"
    "float3 rd_rgb(float4 R[16], uint b) {\n"
    "  float4 r = R[b & 15];\n"
    "  float3 v = (b & 0x10) ? r.aaa : r.rgb;\n"
    "  return float3(map_in(v.x, b), map_in(v.y, b), map_in(v.z, b));\n"
    "}\n"
    "float rd_a(float4 R[16], uint b) {\n"
    "  float4 r = R[b & 15];\n"
    "  return map_in((b & 0x10) ? r.a : r.b, b);\n"
    "}\n"
    "\n"
    "float4 ps_full(PF i) : SV_Target {\n"
    "  float4 o;\n"
    "  if (rc_flags.x == 0) {\n"
    "    /* No combiner program: stage 0 (coordinates as given, no q) times the\n"
    "     * diffuse colour, clamped first as the software path packs it. */\n"
    "    o = saturate(i.d0);\n"
    "    if (rc_flags.y != 0 && st_info[0].w > 0.5) {\n"
    "      float2 uv = i.t0.xy;\n"
    "      if (st_info[0].z < 0.5) uv /= st_info[0].xy;\n"
    "      o *= sample2d(0, uv);\n"
    "    }\n"
    "  } else {\n"
    "    float4 t[4];\n"
    "    t[0] = stage_fetch(0, i.t0); t[1] = stage_fetch(1, i.t1);\n"
    "    t[2] = stage_fetch(2, i.t2); t[3] = stage_fetch(3, i.t3);\n"
    "    float4 R[16];\n"
    "    [unroll] for (int k = 0; k < 16; k++) R[k] = float4(0, 0, 0, 0);\n"
    "    R[3] = float4(rc_fogc.rgb, i.fogf);\n"
    "    R[4] = i.d0; R[5] = i.d1;\n"
    "    R[8] = t[0]; R[9] = t[1]; R[10] = t[2]; R[11] = t[3];\n"
    "    R[12].a = (rc_misc.w & 31) ? t[0].a : 1.0;\n"
    "    uint n = min(rc_misc.x & 0xFF, 8), flags = rc_misc.x >> 8;\n"
    "    [loop] for (uint s = 0; s < n; s++) {\n"
    "      uint icw = rc_cw[s].x, aicw = rc_cw[s].y, ocw = rc_cw[s].z, aocw = rc_cw[s].w;\n"
    "      uint fl = ocw >> 12, afl = aocw >> 12;\n"
    "      R[1] = rc_c0[s]; R[2] = rc_c1[s];\n"
    "      bool mux = (flags & 1) ? (R[12].a >= 0.5) : ((((int)(R[12].a * 255.0)) & 1) != 0);\n"
    "      float3 A = rd_rgb(R, icw >> 24), B = rd_rgb(R, (icw >> 16) & 0xFF);\n"
    "      float3 C = rd_rgb(R, (icw >> 8) & 0xFF), D = rd_rgb(R, icw & 0xFF);\n"
    "      float aA = rd_a(R, aicw >> 24), aB = rd_a(R, (aicw >> 16) & 0xFF);\n"
    "      float aC = rd_a(R, (aicw >> 8) & 0xFF), aD = rd_a(R, aicw & 0xFF);\n"
    "      float dab = dot(A, B), dcd = dot(C, D);\n"
    "      float3 pab = (fl & 2) ? dab.xxx : A * B;\n"
    "      float3 pcd = (fl & 1) ? dcd.xxx : C * D;\n"
    "      float3 sm = (fl & 4) ? (mux ? pcd : pab) : pab + pcd;\n"
    "      float3 ab = clamp(map_out(pab, fl & 0x38), -1.0, 1.0);\n"
    "      float3 cd = clamp(map_out(pcd, fl & 0x38), -1.0, 1.0);\n"
    "      float3 ms = clamp(map_out(sm, fl & 0x38), -1.0, 1.0);\n"
    "      float apab = aA * aB, apcd = aC * aD;\n"
    "      float amx = (afl & 4) ? (mux ? apcd : apab) : apab + apcd;\n"
    "      float aab = clamp(map_out(apab.xxx, afl & 0x38).x, -1.0, 1.0);\n"
    "      float acd = clamp(map_out(apcd.xxx, afl & 0x38).x, -1.0, 1.0);\n"
    "      float ams = clamp(map_out(amx.xxx, afl & 0x38).x, -1.0, 1.0);\n"
    "      uint d;\n"
    "      d = (ocw >> 4) & 15; if (d) { R[d].rgb = ab; if (fl & 0x80) R[d].a = ab.b; }\n"
    "      d = ocw & 15;        if (d) { R[d].rgb = cd; if (fl & 0x40) R[d].a = cd.b; }\n"
    "      d = (ocw >> 8) & 15; if (d) R[d].rgb = ms;\n"
    "      d = (aocw >> 4) & 15; if (d) R[d].a = aab;\n"
    "      d = aocw & 15;        if (d) R[d].a = acd;\n"
    "      d = (aocw >> 8) & 15; if (d) R[d].a = ams;\n"
    "      R[0] = float4(0, 0, 0, 0);\n"
    "    }\n"
    "    uint f0 = rc_misc.y, f1 = rc_misc.z;\n"
    "    if (f0 != 0 || f1 != 0) {\n"
    "      uint ff = f1 & 0xFF;\n"
    "      R[1] = rc_fc0; R[2] = rc_fc1;\n"
    "      float3 a = (ff & 0x40) ? 1.0 - R[5].rgb : R[5].rgb;\n"
    "      float3 b = (ff & 0x20) ? 1.0 - R[12].rgb : R[12].rgb;\n"
    "      R[14] = float4((ff & 0x80) ? saturate(a + b) : a + b, 0.0);\n"
    "      float3 E = rd_rgb(R, f1 >> 24), F = rd_rgb(R, (f1 >> 16) & 0xFF);\n"
    "      R[15] = float4(E * F, 0.0);\n"
    "      float3 A = rd_rgb(R, f0 >> 24), B = rd_rgb(R, (f0 >> 16) & 0xFF);\n"
    "      float3 C = rd_rgb(R, (f0 >> 8) & 0xFF), D = rd_rgb(R, f0 & 0xFF);\n"
    "      o.rgb = D + C * (1.0 - A) + B * A;\n"
    "      o.a = rd_a(R, (f1 >> 8) & 0xFF);\n"
    "    } else {\n"
    "      o = R[12];\n"
    "    }\n"
    "    o = saturate(o);\n"
    "  }\n"
    "  if (alpha_on > 0.5 && !alpha_pass(o.a)) discard;\n"
    "  return o;\n"
    "}\n";

static ID3DBlob *compile(const char *entry, const char *target)
{
    ID3DBlob *code = NULL, *err = NULL;
    HRESULT hr = D3DCompile(k_hlsl, sizeof k_hlsl - 1, "nv2a_d3d11", NULL, NULL,
                            entry, target, D3DCOMPILE_OPTIMIZATION_LEVEL3, 0,
                            &code, &err);
    if (FAILED(hr)) {
        fprintf(stderr, "[GPU] shader %s failed: %s\n", entry,
                err ? (const char *)ID3D10Blob_GetBufferPointer(err) : "?");
        if (err) ID3D10Blob_Release(err);
        return NULL;
    }
    if (err) ID3D10Blob_Release(err);
    return code;
}

static int device_init(void)
{
    static const D3D_FEATURE_LEVEL levels[] = { D3D_FEATURE_LEVEL_11_0 };
    D3D11_INPUT_ELEMENT_DESC il[] = {
        { "POSITION", 0, DXGI_FORMAT_R32G32B32A32_FLOAT, 0, 0,
          D3D11_INPUT_PER_VERTEX_DATA, 0 },
        { "COLOR", 0, DXGI_FORMAT_B8G8R8A8_UNORM, 0, 16,
          D3D11_INPUT_PER_VERTEX_DATA, 0 },
        { "TEXCOORD", 0, DXGI_FORMAT_R32G32_FLOAT, 0, 20,
          D3D11_INPUT_PER_VERTEX_DATA, 0 },
    };
    D3D11_BUFFER_DESC bd;
    D3D11_RASTERIZER_DESC rd;
    D3D11_INPUT_ELEMENT_DESC ilf[] = {
        { "POSITION", 0, DXGI_FORMAT_R32G32B32A32_FLOAT, 0, 0, D3D11_INPUT_PER_VERTEX_DATA, 0 },
        { "COLOR", 0, DXGI_FORMAT_R32G32B32A32_FLOAT, 0, 16, D3D11_INPUT_PER_VERTEX_DATA, 0 },
        { "COLOR", 1, DXGI_FORMAT_R32G32B32A32_FLOAT, 0, 32, D3D11_INPUT_PER_VERTEX_DATA, 0 },
        { "FOG", 0, DXGI_FORMAT_R32G32B32A32_FLOAT, 0, 48, D3D11_INPUT_PER_VERTEX_DATA, 0 },
        { "TEXCOORD", 0, DXGI_FORMAT_R32G32B32A32_FLOAT, 0, 64, D3D11_INPUT_PER_VERTEX_DATA, 0 },
        { "TEXCOORD", 1, DXGI_FORMAT_R32G32B32A32_FLOAT, 0, 80, D3D11_INPUT_PER_VERTEX_DATA, 0 },
        { "TEXCOORD", 2, DXGI_FORMAT_R32G32B32A32_FLOAT, 0, 96, D3D11_INPUT_PER_VERTEX_DATA, 0 },
        { "TEXCOORD", 3, DXGI_FORMAT_R32G32B32A32_FLOAT, 0, 112, D3D11_INPUT_PER_VERTEX_DATA, 0 },
    };
    ID3DBlob *vs, *vsc, *ps, *psc, *vsf, *psf;
    HRESULT hr;

    if (s_dev || s_failed)
        return s_dev != NULL;
    hr = D3D11CreateDevice(NULL, D3D_DRIVER_TYPE_HARDWARE, NULL,
                           D3D11_CREATE_DEVICE_BGRA_SUPPORT, levels, 1,
                           D3D11_SDK_VERSION, &s_dev, NULL, &s_ctx);
    if (FAILED(hr)) {
        fprintf(stderr, "[GPU] D3D11CreateDevice failed (0x%08lX)\n", (unsigned long)hr);
        s_failed = 1;
        return 0;
    }
    vs = compile("vs_main", "vs_5_0");
    vsc = compile("vs_clear", "vs_5_0");
    ps = compile("ps_main", "ps_5_0");
    psc = compile("ps_clear", "ps_5_0");
    {
        ID3DBlob *pz = compile("ps_zconv", "ps_5_0");
        if (pz) {
            ID3D11Device_CreatePixelShader(s_dev, ID3D10Blob_GetBufferPointer(pz),
                                           ID3D10Blob_GetBufferSize(pz), NULL, &s_ps_zconv);
            ID3D10Blob_Release(pz);
        }
    }
    vsf = compile("vs_full", "vs_5_0");
    psf = compile("ps_full", "ps_5_0");
    if (!vs || !vsc || !ps || !psc || !vsf || !psf) {
        s_failed = 1;
        return 0;
    }
    ID3D11Device_CreateVertexShader(s_dev, ID3D10Blob_GetBufferPointer(vs),
                                    ID3D10Blob_GetBufferSize(vs), NULL, &s_vs);
    ID3D11Device_CreateVertexShader(s_dev, ID3D10Blob_GetBufferPointer(vsc),
                                    ID3D10Blob_GetBufferSize(vsc), NULL, &s_vs_clear);
    ID3D11Device_CreatePixelShader(s_dev, ID3D10Blob_GetBufferPointer(ps),
                                   ID3D10Blob_GetBufferSize(ps), NULL, &s_ps);
    ID3D11Device_CreatePixelShader(s_dev, ID3D10Blob_GetBufferPointer(psc),
                                   ID3D10Blob_GetBufferSize(psc), NULL, &s_ps_clear);
    ID3D11Device_CreateInputLayout(s_dev, il, 3, ID3D10Blob_GetBufferPointer(vs),
                                   ID3D10Blob_GetBufferSize(vs), &s_layout);
    ID3D11Device_CreateVertexShader(s_dev, ID3D10Blob_GetBufferPointer(vsf),
                                    ID3D10Blob_GetBufferSize(vsf), NULL, &s_vs_full);
    ID3D11Device_CreatePixelShader(s_dev, ID3D10Blob_GetBufferPointer(psf),
                                   ID3D10Blob_GetBufferSize(psf), NULL, &s_ps_full);
    ID3D11Device_CreateInputLayout(s_dev, ilf, 8, ID3D10Blob_GetBufferPointer(vsf),
                                   ID3D10Blob_GetBufferSize(vsf), &s_layout_full);
    ID3D10Blob_Release(vsf); ID3D10Blob_Release(psf);
    ID3D10Blob_Release(vs); ID3D10Blob_Release(vsc);
    ID3D10Blob_Release(ps); ID3D10Blob_Release(psc);

    memset(&bd, 0, sizeof bd);
    bd.ByteWidth = sizeof(Constants);
    bd.Usage = D3D11_USAGE_DEFAULT;
    bd.BindFlags = D3D11_BIND_CONSTANT_BUFFER;
    ID3D11Device_CreateBuffer(s_dev, &bd, NULL, &s_cb);
    bd.ByteWidth = sizeof(RcConstants);
    ID3D11Device_CreateBuffer(s_dev, &bd, NULL, &s_cb_rc);
    bd.ByteWidth = VB_BYTES;
    bd.Usage = D3D11_USAGE_DYNAMIC;
    bd.BindFlags = D3D11_BIND_VERTEX_BUFFER;
    bd.CPUAccessFlags = D3D11_CPU_ACCESS_WRITE;
    ID3D11Device_CreateBuffer(s_dev, &bd, NULL, &s_vb);

    /* The software rasteriser draws both faces and clips at the near plane
     * itself; so does this, until culling is compared on its own. */
    memset(&rd, 0, sizeof rd);
    rd.FillMode = D3D11_FILL_SOLID;
    rd.CullMode = D3D11_CULL_NONE;
    rd.DepthClipEnable = FALSE;
    rd.ScissorEnable = TRUE;
    ID3D11Device_CreateRasterizerState(s_dev, &rd, &s_rs);
    fprintf(stderr, "[GPU] D3D11 back end ready%s\n", s_ab ? " (A/B against software)" : "");
    return s_vs && s_ps && s_layout && s_cb && s_vb && s_rs
        && s_vs_full && s_ps_full && s_layout_full && s_cb_rc;
}

/* ---- surfaces ----------------------------------------------------------- */

typedef struct {
    uint32_t va, pitch, w, h, bpp;
    ID3D11Texture2D *tex;
    ID3D11RenderTargetView *rtv;
    ID3D11ShaderResourceView *srv;      /* the target read as a texture */
    unsigned used;
    /* Guest memory as of the last time the two were in step (created from
     * it, or the frame written back into it), and the flip it was last
     * checked in. A different hash later means the CPU wrote the surface:
     * Bink movies are blitted straight into the back buffer after a clear. */
    uint64_t mem_hash;
    unsigned checked_flip;
    /* A copy of guest memory as of that same moment, so a CPU write can be
     * narrowed to the pixels it changed (and merged in order with the GPU's
     * draws), plus a sparse hash of it for cheap checks between draws. */
    uint8_t *snap;
    uint64_t probe;
    unsigned cpu_flip;                  /* last flip a CPU write was seen; 0 none */
} ColorSurf;

typedef struct {
    uint32_t va, w, h;
    ID3D11Texture2D *tex;
    ID3D11DepthStencilView *dsv;
    unsigned used;
    /* For sampling it as a texture (phase 5): the guest surface's pitch and
     * depth format, and whether the GPU has written it since it was last
     * copied back into guest memory or converted. */
    uint32_t pitch;
    int z16, dirty;
    ID3D11ShaderResourceView *zsrv, *ssrv;   /* depth, stencil */
    ID3D11Texture2D *conv;                   /* Z24S8 read as RGBA8 */
    ID3D11RenderTargetView *conv_rtv;
    ID3D11ShaderResourceView *conv_srv;
    uint32_t conv_fmt;                       /* what conv holds; 0 none */
} DepthSurf;

#define MAX_SURF 16
static ColorSurf s_color[MAX_SURF];
static DepthSurf s_depth[MAX_SURF];
static unsigned s_use;

static uint64_t mem_hash(uint32_t va, uint32_t bytes)
{
    const uint64_t *p = (const uint64_t *)guest(va);
    uint64_t h = 1469598103934665603ull;
    uint32_t i, n = bytes / 8;
    for (i = 0; i < n; i++)
        h = (h ^ p[i]) * 1099511628211ull;
    return h;
}

/* One qword every 64 bytes: a movie frame changes far more than that, and a
 * write it misses is still caught by the full hash at the next flip. */
static uint64_t buf_probe(const void *buf, uint32_t bytes)
{
    const uint64_t *p = (const uint64_t *)buf;
    uint64_t h = 1469598103934665603ull;
    uint32_t i, n = bytes / 8;
    for (i = 0; i < n; i += 8)
        h = (h ^ p[i]) * 1099511628211ull;
    return h;
}

static uint64_t buf_hash(const void *buf, uint32_t bytes)
{
    const uint64_t *p = (const uint64_t *)buf;
    uint64_t h = 1469598103934665603ull;
    uint32_t i, n = bytes / 8;
    for (i = 0; i < n; i++)
        h = (h ^ p[i]) * 1099511628211ull;
    return h;
}

/* The hashes of what guest memory held when the two were last in step: taken
 * from the copy, never re-read from guest memory, since the CPU may be
 * writing it right now (Bink blits the next frame while we write this one
 * back) and a write that landed after the copy must still look new. */
static void color_hashes(ColorSurf *c)
{
    uint32_t bytes = c->pitch * c->h;
    const void *src = c->snap ? (const void *)c->snap : (const void *)guest(c->va);
    c->mem_hash = buf_hash(src, bytes);
    c->probe = buf_probe(src, bytes);
}

static int cpuwrite_off(void)
{
    static int off = -1;
    if (off < 0)
        off = getenv("RECOMP_GPU_NO_CPUWRITE") != NULL;   /* diagnostic */
    return off;
}

/* The CPU has written the surface since we last synced: take the pixels it
 * changed, and only those. Uploading the whole surface would also put back
 * the guest's stale copy of everything the GPU drew since -- the main menu's
 * UI, drawn over a Bink frame the CPU blitted into the back buffer, vanished
 * in every frame a new movie frame arrived. Returns 1 if it merged anything. */
static int color_merge_cpu_writes(ColorSurf *c, const char *when)
{
    static int log = -1;
    uint32_t y, x, y0 = c->h, y1 = 0, x0 = c->pitch / 4, x1 = 0;
    const uint8_t *g = (const uint8_t *)guest(c->va);
    D3D11_BOX box;

    if (log < 0)
        log = getenv("RECOMP_GPU_CPUWRITE_LOG") != NULL;
    if (!c->snap) {                       /* no copy: the old whole-surface upload */
        ID3D11DeviceContext_UpdateSubresource(s_ctx, (ID3D11Resource *)c->tex, 0, NULL,
                                              g, c->pitch, 0);
        color_hashes(c);
        c->cpu_flip = s_flips ? s_flips : 1;
        return 1;
    }
    for (y = 0; y < c->h; y++) {
        const uint32_t *a = (const uint32_t *)(g + (size_t)y * c->pitch);
        const uint32_t *b = (const uint32_t *)(c->snap + (size_t)y * c->pitch);
        uint32_t n = c->pitch / 4;
        if (!memcmp(a, b, c->pitch))
            continue;
        if (y < y0) y0 = y;
        y1 = y + 1;
        for (x = 0; x < n && a[x] == b[x]; x++)
            ;
        if (x < x0) x0 = x;
        for (x = n; x > 0 && a[x - 1] == b[x - 1]; x--)
            ;
        if (x > x1) x1 = x;
    }
    if (y1 <= y0)                         /* same pixels after all */
        return 0;
    if (x1 > c->w) x1 = c->w;
    /* Into the copy first, then upload the copy: what the texture gets and
     * what we believe guest memory holds are then the same bytes, even if
     * the CPU writes again meanwhile (that write then shows up next time). */
    memcpy(c->snap + (size_t)y0 * c->pitch, g + (size_t)y0 * c->pitch,
           (size_t)(y1 - y0) * c->pitch);
    if (x0 < x1) {
        box.left = x0; box.right = x1; box.top = y0; box.bottom = y1;
        box.front = 0; box.back = 1;
        ID3D11DeviceContext_UpdateSubresource(s_ctx, (ID3D11Resource *)c->tex, 0, &box,
                                              c->snap + (size_t)y0 * c->pitch + x0 * 4,
                                              c->pitch, 0);
    }
    color_hashes(c);
    c->cpu_flip = s_flips ? s_flips : 1;
    if (log)
        fprintf(stderr, "[CPUW] flip %u surface %08X: CPU wrote %u,%u-%u,%u (%s)\n",
                s_flips, c->va, x0, y0, x1, y1, when);
    return 1;
}

/* Once a frame (and at the flip): has the CPU written it since we synced? */
static void color_refresh_from_guest(ColorSurf *c, const char *when)
{
    if (cpuwrite_off())
        return;
    if (buf_hash(guest(c->va), c->pitch * c->h) == c->mem_hash)
        return;
    color_merge_cpu_writes(c, when);
}

/* Before each clear or draw into a surface the CPU has been writing lately
 * (a movie playing behind the menu): a cheap check that the CPU has not
 * written it since the last one, so its pixels land under the draws that
 * follow and over the ones before, as on the console. */
static void color_check_between_draws(ColorSurf *c)
{
    if (cpuwrite_off() || !c->cpu_flip || s_flips - c->cpu_flip > 120)
        return;
    if (buf_probe(guest(c->va), c->pitch * c->h) == c->probe)
        return;
    color_merge_cpu_writes(c, "between draws");
}

static void color_release(ColorSurf *c)
{
    free(c->snap);
    if (c->srv) ID3D11ShaderResourceView_Release(c->srv);
    if (c->rtv) ID3D11RenderTargetView_Release(c->rtv);
    if (c->tex) ID3D11Texture2D_Release(c->tex);
    memset(c, 0, sizeof *c);
}

/* The colour target for a surface, created from guest memory the first time
 * so whatever the title (or a movie) left there is kept. */
static ColorSurf *color_surface(const Nv2aSurface *s)
{
    uint32_t w, h, i, victim = 0;
    D3D11_TEXTURE2D_DESC td;
    D3D11_SUBRESOURCE_DATA init;
    ColorSurf *c;

    if (s->bytes_per_pixel != 4 || !s->pitch || !s->color_va)
        return NULL;                      /* ponytail: 16-bit targets later */
    w = s->pitch / 4;
    h = s->height;
    for (i = 0; i < MAX_SURF; i++) {
        c = &s_color[i];
        if (c->tex && c->va == s->color_va && c->pitch == s->pitch && c->h >= h) {
            c->used = ++s_use;
            if (!s_ab && c->checked_flip != s_flips) {   /* once a frame */
                c->checked_flip = s_flips;
                color_refresh_from_guest(c, "frame start");
            } else if (!s_ab) {
                color_check_between_draws(c);
            }
            return c;
        }
    }
    for (i = 0; i < MAX_SURF; i++) {      /* same address, now taller: replace */
        if (s_color[i].tex && s_color[i].va == s->color_va) {
            if (s_color[i].h > h)
                h = s_color[i].h;
            color_release(&s_color[i]);
        }
    }
    for (i = 0; i < MAX_SURF; i++) {
        if (!s_color[i].tex) { victim = i; break; }
        if (s_color[i].used < s_color[victim].used)
            victim = i;
    }
    c = &s_color[victim];
    color_release(c);
    memset(&td, 0, sizeof td);
    td.Width = w;
    td.Height = h;
    td.MipLevels = 1;
    td.ArraySize = 1;
    td.Format = DXGI_FORMAT_B8G8R8A8_UNORM;
    td.SampleDesc.Count = 1;
    td.Usage = D3D11_USAGE_DEFAULT;
    td.BindFlags = D3D11_BIND_RENDER_TARGET | D3D11_BIND_SHADER_RESOURCE;
    c->snap = (uint8_t *)malloc((size_t)s->pitch * h);
    if (c->snap)
        memcpy(c->snap, guest(s->color_va), (size_t)s->pitch * h);
    init.pSysMem = c->snap ? (const void *)c->snap : (const void *)guest(s->color_va);
    init.SysMemPitch = s->pitch;
    init.SysMemSlicePitch = 0;
    if (FAILED(ID3D11Device_CreateTexture2D(s_dev, &td, &init, &c->tex))
        || FAILED(ID3D11Device_CreateRenderTargetView(s_dev, (ID3D11Resource *)c->tex,
                                                      NULL, &c->rtv))
        || FAILED(ID3D11Device_CreateShaderResourceView(s_dev, (ID3D11Resource *)c->tex,
                                                        NULL, &c->srv))) {
        color_release(c);
        return NULL;
    }
    c->va = s->color_va;
    c->pitch = s->pitch;
    c->w = w;
    c->h = h;
    c->bpp = 4;
    c->used = ++s_use;
    color_hashes(c);
    c->checked_flip = s_flips;
    return c;
}

/* Depth/stencil for a zeta surface at the colour target's size (D3D11 binds
 * the two together only when their sizes agree). Starts cleared to far. */
static DepthSurf *depth_surface(uint32_t va, uint32_t w, uint32_t h)
{
    uint32_t i, victim = 0;
    D3D11_TEXTURE2D_DESC td;
    DepthSurf *d;

    if (!va)
        return NULL;
    /* One per guest address: a smaller target drawn with the same zeta (Brute
     * Force renders an 80x60 pass against its main depth buffer) must test
     * against the same depth and stencil, and a second, smaller copy made
     * the glow pass read a stale stencil -- the haze. Too small for this
     * target: replaced by a larger one (content lost; it only grows). */
    for (i = 0; i < MAX_SURF; i++) {
        d = &s_depth[i];
        if (d->tex && d->va == va) {
            if (d->w >= w && d->h >= h) {
                d->used = ++s_use;
                return d;
            }
            if (d->w > w) w = d->w;
            if (d->h > h) h = d->h;
            victim = i;
            goto replace;
        }
    }
    for (i = 0; i < MAX_SURF; i++) {
        if (!s_depth[i].tex) { victim = i; break; }
        if (s_depth[i].used < s_depth[victim].used)
            victim = i;
    }
replace:
    d = &s_depth[victim];
    if (d->conv_srv) ID3D11ShaderResourceView_Release(d->conv_srv);
    if (d->conv_rtv) ID3D11RenderTargetView_Release(d->conv_rtv);
    if (d->conv) ID3D11Texture2D_Release(d->conv);
    if (d->zsrv) ID3D11ShaderResourceView_Release(d->zsrv);
    if (d->ssrv) ID3D11ShaderResourceView_Release(d->ssrv);
    if (d->dsv) ID3D11DepthStencilView_Release(d->dsv);
    if (d->tex) ID3D11Texture2D_Release(d->tex);
    memset(d, 0, sizeof *d);
    memset(&td, 0, sizeof td);
    td.Width = w;
    td.Height = h;
    td.MipLevels = 1;
    td.ArraySize = 1;
    td.Format = DXGI_FORMAT_R24G8_TYPELESS;       /* also read as depth, stencil */
    td.SampleDesc.Count = 1;
    td.Usage = D3D11_USAGE_DEFAULT;
    td.BindFlags = D3D11_BIND_DEPTH_STENCIL | D3D11_BIND_SHADER_RESOURCE;
    {
        D3D11_DEPTH_STENCIL_VIEW_DESC dv;
        D3D11_SHADER_RESOURCE_VIEW_DESC sv;
        memset(&dv, 0, sizeof dv);
        dv.Format = DXGI_FORMAT_D24_UNORM_S8_UINT;
        dv.ViewDimension = D3D11_DSV_DIMENSION_TEXTURE2D;
        memset(&sv, 0, sizeof sv);
        sv.ViewDimension = D3D11_SRV_DIMENSION_TEXTURE2D;
        sv.Texture2D.MipLevels = 1;
        if (FAILED(ID3D11Device_CreateTexture2D(s_dev, &td, NULL, &d->tex))
            || FAILED(ID3D11Device_CreateDepthStencilView(s_dev, (ID3D11Resource *)d->tex,
                                                          &dv, &d->dsv))) {
            if (d->tex) ID3D11Texture2D_Release(d->tex);
            memset(d, 0, sizeof *d);
            return NULL;
        }
        sv.Format = DXGI_FORMAT_R24_UNORM_X8_TYPELESS;
        ID3D11Device_CreateShaderResourceView(s_dev, (ID3D11Resource *)d->tex, &sv, &d->zsrv);
        sv.Format = DXGI_FORMAT_X24_TYPELESS_G8_UINT;
        ID3D11Device_CreateShaderResourceView(s_dev, (ID3D11Resource *)d->tex, &sv, &d->ssrv);
    }
    ID3D11DeviceContext_ClearDepthStencilView(s_ctx, d->dsv,
                                              D3D11_CLEAR_DEPTH | D3D11_CLEAR_STENCIL,
                                              1.0f, 0);
    d->va = va; d->w = w; d->h = h;
    d->used = ++s_use;
    d->dirty = 1;
    return d;
}

/* ---- state -------------------------------------------------------------- */

static D3D11_BLEND blend_factor(uint32_t f, int alpha)
{
    switch (f) {
    case 0x0000: return D3D11_BLEND_ZERO;
    case 0x0001: return D3D11_BLEND_ONE;
    case 0x0300: return alpha ? D3D11_BLEND_SRC_ALPHA : D3D11_BLEND_SRC_COLOR;
    case 0x0301: return alpha ? D3D11_BLEND_INV_SRC_ALPHA : D3D11_BLEND_INV_SRC_COLOR;
    case 0x0302: return D3D11_BLEND_SRC_ALPHA;
    case 0x0303: return D3D11_BLEND_INV_SRC_ALPHA;
    case 0x0304: return D3D11_BLEND_DEST_ALPHA;
    case 0x0305: return D3D11_BLEND_INV_DEST_ALPHA;
    case 0x0306: return alpha ? D3D11_BLEND_DEST_ALPHA : D3D11_BLEND_DEST_COLOR;
    case 0x0307: return alpha ? D3D11_BLEND_INV_DEST_ALPHA : D3D11_BLEND_INV_DEST_COLOR;
    case 0x0308: return D3D11_BLEND_SRC_ALPHA_SAT;
    case 0x8001: case 0x8003: return D3D11_BLEND_BLEND_FACTOR;
    case 0x8002: case 0x8004: return D3D11_BLEND_INV_BLEND_FACTOR;
    default:     return D3D11_BLEND_ONE;
    }
}

static D3D11_BLEND_OP blend_op(uint32_t eq)
{
    switch (eq) {
    case 0x800A: return D3D11_BLEND_OP_SUBTRACT;
    case 0x800B: return D3D11_BLEND_OP_REV_SUBTRACT;
    case 0x8007: return D3D11_BLEND_OP_MIN;
    case 0x8008: return D3D11_BLEND_OP_MAX;
    default:     return D3D11_BLEND_OP_ADD;
    }
}

static D3D11_COMPARISON_FUNC compare(uint32_t f)
{
    return (f >= 0x200 && f <= 0x207) ? (D3D11_COMPARISON_FUNC)(f - 0x200 + 1)
                                      : D3D11_COMPARISON_ALWAYS;
}

static D3D11_STENCIL_OP stencil_op(uint32_t op)
{
    switch (op) {
    case 0x0000: return D3D11_STENCIL_OP_ZERO;
    case 0x1E01: return D3D11_STENCIL_OP_REPLACE;
    case 0x1E02: return D3D11_STENCIL_OP_INCR_SAT;
    case 0x1E03: return D3D11_STENCIL_OP_DECR_SAT;
    case 0x150A: return D3D11_STENCIL_OP_INVERT;
    case 0x8507: return D3D11_STENCIL_OP_INCR;
    case 0x8508: return D3D11_STENCIL_OP_DECR;
    default:     return D3D11_STENCIL_OP_KEEP;
    }
}

static UINT8 write_mask(uint32_t nv)
{
    return (UINT8)(((nv & 0x00010000u) ? D3D11_COLOR_WRITE_ENABLE_RED : 0)
                 | ((nv & 0x00000100u) ? D3D11_COLOR_WRITE_ENABLE_GREEN : 0)
                 | ((nv & 0x00000001u) ? D3D11_COLOR_WRITE_ENABLE_BLUE : 0)
                 | ((nv & 0x01000000u) ? D3D11_COLOR_WRITE_ENABLE_ALPHA : 0));
}

static void argb_to_float(uint32_t argb, float out[4])
{
    out[0] = ((argb >> 16) & 0xFF) / 255.0f;
    out[1] = ((argb >> 8) & 0xFF) / 255.0f;
    out[2] = (argb & 0xFF) / 255.0f;
    out[3] = (argb >> 24) / 255.0f;
}

/* D3D11 keeps one object per distinct description, so asking each draw is
 * cheap enough here; released straight away, the runtime holds its copy. */
static void apply_state(const Nv2aRenderState *rs, int have_depth)
{
    D3D11_BLEND_DESC bd;
    D3D11_DEPTH_STENCIL_DESC dd;
    ID3D11BlendState *b = NULL;
    ID3D11DepthStencilState *d = NULL;
    float factor[4];

    memset(&bd, 0, sizeof bd);
    bd.RenderTarget[0].BlendEnable = rs->blend_enable ? TRUE : FALSE;
    bd.RenderTarget[0].SrcBlend = blend_factor(rs->blend_src, 0);
    bd.RenderTarget[0].DestBlend = blend_factor(rs->blend_dst, 0);
    bd.RenderTarget[0].BlendOp = blend_op(rs->blend_eq);
    bd.RenderTarget[0].SrcBlendAlpha = blend_factor(rs->blend_src, 1);
    bd.RenderTarget[0].DestBlendAlpha = blend_factor(rs->blend_dst, 1);
    bd.RenderTarget[0].BlendOpAlpha = blend_op(rs->blend_eq);
    bd.RenderTarget[0].RenderTargetWriteMask = write_mask(rs->color_mask);
    ID3D11Device_CreateBlendState(s_dev, &bd, &b);
    argb_to_float(rs->blend_color, factor);
    ID3D11DeviceContext_OMSetBlendState(s_ctx, b, factor, 0xFFFFFFFFu);
    if (b) ID3D11BlendState_Release(b);

    memset(&dd, 0, sizeof dd);
    dd.DepthEnable = (have_depth && (rs->depth_test_enable || rs->depth_write)) ? TRUE : FALSE;
    dd.DepthFunc = rs->depth_test_enable ? compare(rs->depth_func) : D3D11_COMPARISON_ALWAYS;
    dd.DepthWriteMask = rs->depth_write ? D3D11_DEPTH_WRITE_MASK_ALL : D3D11_DEPTH_WRITE_MASK_ZERO;
    dd.StencilEnable = (have_depth && rs->stencil_enable) ? TRUE : FALSE;
    dd.StencilReadMask = (UINT8)rs->stencil_func_mask;
    dd.StencilWriteMask = (UINT8)rs->stencil_write_mask;
    dd.FrontFace.StencilFunc = compare(rs->stencil_func);
    dd.FrontFace.StencilFailOp = stencil_op(rs->stencil_fail);
    dd.FrontFace.StencilDepthFailOp = stencil_op(rs->stencil_zfail);
    dd.FrontFace.StencilPassOp = stencil_op(rs->stencil_zpass);
    dd.BackFace = dd.FrontFace;
    ID3D11Device_CreateDepthStencilState(s_dev, &dd, &d);
    ID3D11DeviceContext_OMSetDepthStencilState(s_ctx, d, rs->stencil_ref & 0xFF);
    if (d) ID3D11DepthStencilState_Release(d);
}

/* D3D11 binds a colour and a depth target together only when their sizes
 * agree; NV2A does not care. A target smaller than its depth surface is drawn
 * through a scratch colour target of the depth's size: its pixels copied in
 * first, the drawn region copied back by target_done(). */
static ID3D11Texture2D *s_proxy;
static ID3D11RenderTargetView *s_proxy_rtv;
static uint32_t s_proxy_w, s_proxy_h;
static ColorSurf *s_proxy_for;

static ID3D11RenderTargetView *proxy_begin(ColorSurf *c, DepthSurf *d)
{
    D3D11_BOX box;
    if (!s_proxy || s_proxy_w != d->w || s_proxy_h != d->h) {
        D3D11_TEXTURE2D_DESC td;
        if (s_proxy_rtv) ID3D11RenderTargetView_Release(s_proxy_rtv);
        if (s_proxy) ID3D11Texture2D_Release(s_proxy);
        s_proxy = NULL; s_proxy_rtv = NULL;
        memset(&td, 0, sizeof td);
        td.Width = d->w; td.Height = d->h; td.MipLevels = 1; td.ArraySize = 1;
        td.Format = DXGI_FORMAT_B8G8R8A8_UNORM;
        td.SampleDesc.Count = 1;
        td.Usage = D3D11_USAGE_DEFAULT;
        td.BindFlags = D3D11_BIND_RENDER_TARGET;
        if (FAILED(ID3D11Device_CreateTexture2D(s_dev, &td, NULL, &s_proxy))
            || FAILED(ID3D11Device_CreateRenderTargetView(s_dev, (ID3D11Resource *)s_proxy,
                                                          NULL, &s_proxy_rtv)))
            return NULL;
        s_proxy_w = d->w; s_proxy_h = d->h;
    }
    box.left = 0; box.top = 0; box.front = 0;
    box.right = c->w < d->w ? c->w : d->w; box.bottom = c->h < d->h ? c->h : d->h; box.back = 1;
    ID3D11DeviceContext_CopySubresourceRegion(s_ctx, (ID3D11Resource *)s_proxy, 0, 0, 0, 0,
                                              (ID3D11Resource *)c->tex, 0, &box);
    s_proxy_for = c;
    return s_proxy_rtv;
}

/* After each clear or draw: a target drawn through the scratch target gets
 * its pixels back. */
static void target_done(void)
{
    D3D11_BOX box;
    ColorSurf *c = s_proxy_for;
    if (!c)
        return;
    s_proxy_for = NULL;
    box.left = 0; box.top = 0; box.front = 0;
    box.right = c->w < s_proxy_w ? c->w : s_proxy_w;
    box.bottom = c->h < s_proxy_h ? c->h : s_proxy_h; box.back = 1;
    ID3D11DeviceContext_CopySubresourceRegion(s_ctx, (ID3D11Resource *)c->tex, 0, 0, 0, 0,
                                              (ID3D11Resource *)s_proxy, 0, &box);
}

static void bind_surface(ColorSurf *c, DepthSurf *d, const Nv2aRenderState *rs,
                         UINT sx0, UINT sy0, UINT sx1, UINT sy1)
{
    D3D11_VIEWPORT vp;
    D3D11_RECT sc;
    Constants k;
    ID3D11RenderTargetView *rtv = c->rtv;

    if (d && (d->w != c->w || d->h != c->h)) {
        rtv = proxy_begin(c, d);
        if (!rtv) {                                   /* no scratch target: no depth */
            rtv = c->rtv;
            d = NULL;
        }
    }
    ID3D11DeviceContext_OMSetRenderTargets(s_ctx, 1, &rtv, d ? d->dsv : NULL);
    vp.TopLeftX = 0; vp.TopLeftY = 0;
    vp.Width = (float)c->w; vp.Height = (float)c->h;
    vp.MinDepth = 0.0f; vp.MaxDepth = 1.0f;
    ID3D11DeviceContext_RSSetViewports(s_ctx, 1, &vp);
    sc.left = (LONG)sx0; sc.top = (LONG)sy0; sc.right = (LONG)sx1; sc.bottom = (LONG)sy1;
    ID3D11DeviceContext_RSSetScissorRects(s_ctx, 1, &sc);
    ID3D11DeviceContext_RSSetState(s_ctx, s_rs);
    memset(&k, 0, sizeof k);
    k.surf[0] = (float)c->w;
    k.surf[1] = (float)c->h;
    k.depth_inv = rs->depth_full > 0.0f ? 1.0f / rs->depth_full : 1.0f / 16777215.0f;
    ID3D11DeviceContext_UpdateSubresource(s_ctx, (ID3D11Resource *)s_cb, 0, NULL, &k, 0, 0);
    ID3D11DeviceContext_VSSetConstantBuffers(s_ctx, 0, 1, &s_cb);
    ID3D11DeviceContext_PSSetConstantBuffers(s_ctx, 0, 1, &s_cb);
}

static void write_bmp(const char *path, const uint32_t *px, uint32_t w, uint32_t h);

/* ---- depth as a texture (phase 5) --------------------------------------- */

static void depth_note_draw(DepthSurf *d, const Nv2aRenderState *rs)
{
    if (!d)
        return;
    if (rs->zeta_pitch)
        d->pitch = rs->zeta_pitch;
    d->z16 = rs->depth_full < 70000.0f;
    if (rs->depth_write || (rs->stencil_enable && rs->stencil_write_mask))
        d->dirty = 1;
}

/* A guest region overwritten with the GPU's depth for one texture upload in
 * A/B mode, and put back afterwards: there the software rasteriser owns
 * guest memory, and its own write-back of the same surface is the
 * reference this is compared against. */
static struct { uint32_t va, bytes; uint8_t *saved; } s_zpatch[4];
static int s_zpatches;

static void depth_unpatch(void)
{
    while (s_zpatches > 0) {
        s_zpatches--;
        memcpy(guest(s_zpatch[s_zpatches].va), s_zpatch[s_zpatches].saved,
               s_zpatch[s_zpatches].bytes);
        free(s_zpatch[s_zpatches].saved);
    }
}

static void tex_forget(uint32_t va);

/* NV097 depth texture formats (swizzled and linear D24S8, F24S8, D16, F16):
 * sampled as a shadow comparison, not as colour. */
static int depth_format(uint32_t color) { return color >= 0x2A && color <= 0x31; }

/* The formats the GPU-side conversion produces (ps_zconv). */
static int zconv_format(uint32_t color) { return color == 0x41 || color == 0x12; }

/* The depth surface a stage samples, if it is one, as a texture of the
 * stage's format made on the GPU: no readback, no stall. NULL when the stage
 * samples no depth surface or a format only the readback path handles. */
static ID3D11ShaderResourceView *depth_view(const Nv2aStage *st)
{
    uint32_t i;
    DepthSurf *d = NULL;
    ID3D11RenderTargetView *saved_rtv = NULL;
    ID3D11DepthStencilView *saved_dsv = NULL;
    ID3D11ShaderResourceView *srvs[2], *nulls[2] = { NULL, NULL };
    D3D11_VIEWPORT vp;
    D3D11_RECT sc;
    Constants k;
    float zero[4] = {0, 0, 0, 0};

    if (!st->valid || !st->tex.offset || st->cube)
        return NULL;
    if (depth_format(st->tex.color)) {
        /* A shadow map: the depth itself, compared by the sampler.
         * RECOMP_GPU_SHADOWS=0 reads the stage white instead (fully lit, as
         * the software rasteriser has it). */
        static int on = -1;
        if (on < 0)
            on = !(getenv("RECOMP_GPU_SHADOWS") && getenv("RECOMP_GPU_SHADOWS")[0] == '0');
        if (!on)
            return NULL;
        for (i = 0; i < MAX_SURF; i++)
            if (s_depth[i].tex && s_depth[i].zsrv
                && (s_depth[i].va & 0x0FFFFFFFu) == (st->tex.offset & 0x0FFFFFFFu))
                return s_depth[i].zsrv;
        return NULL;
    }
    if (!zconv_format(st->tex.color) || !s_ps_zconv)
        return NULL;
    for (i = 0; i < MAX_SURF; i++)
        if (s_depth[i].tex && !s_depth[i].z16 && s_depth[i].zsrv && s_depth[i].ssrv
            && (s_depth[i].va & 0x0FFFFFFFu) == (st->tex.offset & 0x0FFFFFFFu))
            d = &s_depth[i];
    if (!d)
        return NULL;
    if (!d->conv) {
        D3D11_TEXTURE2D_DESC td;
        memset(&td, 0, sizeof td);
        td.Width = d->w; td.Height = d->h; td.MipLevels = 1; td.ArraySize = 1;
        td.Format = DXGI_FORMAT_B8G8R8A8_UNORM;
        td.SampleDesc.Count = 1;
        td.Usage = D3D11_USAGE_DEFAULT;
        td.BindFlags = D3D11_BIND_RENDER_TARGET | D3D11_BIND_SHADER_RESOURCE;
        if (FAILED(ID3D11Device_CreateTexture2D(s_dev, &td, NULL, &d->conv))
            || FAILED(ID3D11Device_CreateRenderTargetView(s_dev, (ID3D11Resource *)d->conv, NULL, &d->conv_rtv))
            || FAILED(ID3D11Device_CreateShaderResourceView(s_dev, (ID3D11Resource *)d->conv, NULL, &d->conv_srv)))
            return NULL;
    }
    if (!d->dirty && d->conv_fmt == st->tex.color)
        return d->conv_srv;

    /* Draw the conversion with the depth surface unbound from the output,
     * and put back everything the draw being prepared had set. */
    {
    D3D11_VIEWPORT svp; D3D11_RECT ssc; UINT nvp = 1, nsc = 1, sref = 0, smask = 0;
    ID3D11BlendState *sbs = NULL; ID3D11DepthStencilState *sds = NULL;
    ID3D11RasterizerState *srs = NULL; float sbf[4];
    ID3D11DeviceContext_RSGetViewports(s_ctx, &nvp, &svp);
    ID3D11DeviceContext_RSGetScissorRects(s_ctx, &nsc, &ssc);
    ID3D11DeviceContext_OMGetBlendState(s_ctx, &sbs, sbf, &smask);
    ID3D11DeviceContext_OMGetDepthStencilState(s_ctx, &sds, &sref);
    ID3D11DeviceContext_RSGetState(s_ctx, &srs);
    ID3D11DeviceContext_OMGetRenderTargets(s_ctx, 1, &saved_rtv, &saved_dsv);
    ID3D11DeviceContext_OMSetRenderTargets(s_ctx, 1, &d->conv_rtv, NULL);
    vp.TopLeftX = 0; vp.TopLeftY = 0; vp.Width = (float)d->w; vp.Height = (float)d->h;
    vp.MinDepth = 0; vp.MaxDepth = 1;
    ID3D11DeviceContext_RSSetViewports(s_ctx, 1, &vp);
    sc.left = 0; sc.top = 0; sc.right = (LONG)d->w; sc.bottom = (LONG)d->h;
    ID3D11DeviceContext_RSSetScissorRects(s_ctx, 1, &sc);
    ID3D11DeviceContext_RSSetState(s_ctx, s_rs);
    ID3D11DeviceContext_OMSetBlendState(s_ctx, NULL, zero, 0xFFFFFFFFu);
    ID3D11DeviceContext_OMSetDepthStencilState(s_ctx, NULL, 0);
    memset(&k, 0, sizeof k);
    k.surf[0] = (float)d->w; k.surf[1] = (float)d->h;
    k.clear_z = st->tex.color == 0x12 ? 1.0f : 0.0f;
    /* RECOMP_ZCONV_STENCIL_FF (diagnostic): stencil read as 255 everywhere. */
    k.clear_col[0] = getenv("RECOMP_ZCONV_STENCIL_FF") ? 1.0f : 0.0f;
    ID3D11DeviceContext_UpdateSubresource(s_ctx, (ID3D11Resource *)s_cb, 0, NULL, &k, 0, 0);
    ID3D11DeviceContext_VSSetConstantBuffers(s_ctx, 0, 1, &s_cb);
    ID3D11DeviceContext_PSSetConstantBuffers(s_ctx, 0, 1, &s_cb);
    srvs[0] = d->zsrv; srvs[1] = d->ssrv;
    ID3D11DeviceContext_PSSetShaderResources(s_ctx, 0, 2, srvs);
    ID3D11DeviceContext_IASetInputLayout(s_ctx, NULL);
    ID3D11DeviceContext_IASetPrimitiveTopology(s_ctx, D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    ID3D11DeviceContext_VSSetShader(s_ctx, s_vs_clear, NULL, 0);
    ID3D11DeviceContext_PSSetShader(s_ctx, s_ps_zconv, NULL, 0);
    ID3D11DeviceContext_Draw(s_ctx, 3, 0);
    ID3D11DeviceContext_PSSetShaderResources(s_ctx, 0, 2, nulls);
    ID3D11DeviceContext_OMSetRenderTargets(s_ctx, saved_rtv ? 1 : 0, &saved_rtv, saved_dsv);
    if (saved_rtv) ID3D11RenderTargetView_Release(saved_rtv);
    if (saved_dsv) ID3D11DepthStencilView_Release(saved_dsv);
    if (nvp) ID3D11DeviceContext_RSSetViewports(s_ctx, 1, &svp);
    if (nsc) ID3D11DeviceContext_RSSetScissorRects(s_ctx, 1, &ssc);
    ID3D11DeviceContext_OMSetBlendState(s_ctx, sbs, sbf, smask);
    ID3D11DeviceContext_OMSetDepthStencilState(s_ctx, sds, sref);
    ID3D11DeviceContext_RSSetState(s_ctx, srs);
    if (sbs) ID3D11BlendState_Release(sbs);
    if (sds) ID3D11DepthStencilState_Release(sds);
    if (srs) ID3D11RasterizerState_Release(srs);
    }
    d->dirty = 0;
    d->conv_fmt = st->tex.color;
    {
        /* RECOMP_GPU_DUMP_ZCONV=<prefix> (diagnostic): every 120 flips, the
         * converted texture's alpha (stencil for 0x41) and red (depth high
         * byte) as greyscale BMPs: which pixels the glow pass may light. */
        static const char *dump = (const char *)-1;
        static unsigned last = 0xFFFFFFFFu;
        if (dump == (const char *)-1)
            dump = getenv("RECOMP_GPU_DUMP_ZCONV");
        (void)last;
        /* Every conversion in a dump frame, so the files end as the last one
         * of the frame -- the one the glow pass reads. */
        if (dump && s_flips % 120 == 0) {
            D3D11_TEXTURE2D_DESC td;
            ID3D11Texture2D *stg = NULL;
            D3D11_MAPPED_SUBRESOURCE mm;
            last = s_flips;
            memset(&td, 0, sizeof td);
            td.Width = d->w; td.Height = d->h; td.MipLevels = 1; td.ArraySize = 1;
            td.Format = DXGI_FORMAT_B8G8R8A8_UNORM;
            td.SampleDesc.Count = 1;
            td.Usage = D3D11_USAGE_STAGING;
            td.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
            if (SUCCEEDED(ID3D11Device_CreateTexture2D(s_dev, &td, NULL, &stg))) {
                ID3D11DeviceContext_CopyResource(s_ctx, (ID3D11Resource *)stg, (ID3D11Resource *)d->conv);
                if (SUCCEEDED(ID3D11DeviceContext_Map(s_ctx, (ID3D11Resource *)stg, 0, D3D11_MAP_READ, 0, &mm))) {
                    uint32_t *a = (uint32_t *)malloc((size_t)d->w * d->h * 4);
                    uint32_t *r = (uint32_t *)malloc((size_t)d->w * d->h * 4);
                    uint32_t x, y, hist[4] = {0, 0, 0, 0};
                    if (a && r) {
                        char path[512];
                        for (y = 0; y < d->h; y++)
                            for (x = 0; x < d->w; x++) {
                                uint32_t v = ((const uint32_t *)((const uint8_t *)mm.pData + (size_t)y * mm.RowPitch))[x];
                                uint32_t av = v >> 24, rv = (v >> 16) & 0xFF;
                                a[(size_t)y * d->w + x] = 0xFF000000u | av * 0x010101u;
                                r[(size_t)y * d->w + x] = 0xFF000000u | rv * 0x010101u;
                                hist[av == 0 ? 0 : av == 0xFF ? 3 : av < 0x80 ? 1 : 2]++;
                            }
                        snprintf(path, sizeof path, "%s%05u_stencil.bmp", dump, s_flips);
                        write_bmp(path, a, d->w, d->h);
                        snprintf(path, sizeof path, "%s%05u_depthhi.bmp", dump, s_flips);
                        write_bmp(path, r, d->w, d->h);
                        fprintf(stderr, "[GPU] zconv %08X flip %u: stencil 0: %u, 1-7F: %u, 80-FE: %u, FF: %u\n",
                                d->va, s_flips, hist[0], hist[1], hist[2], hist[3]);
                    }
                    free(a); free(r);
                    ID3D11DeviceContext_Unmap(s_ctx, (ID3D11Resource *)stg, 0);
                }
                ID3D11Texture2D_Release(stg);
            }
        }
    }
    return d->conv_srv;
}

/* The depth surface a stage samples, copied back into guest memory as the
 * software rasteriser lays it out (zeta_writeback_if_sampled: Z24S8 as
 * z << 8 | stencil, or Z16), so the texture decodes from it in whatever
 * format the stage names. Brute Force's glow pass reads the main zeta that
 * way (stencil as its mask) and its shadows read the 512x512 shadow map.
 * Only when the GPU has written it since the last copy.
 * ponytail: a readback with a stall; a conversion pass on the GPU would keep
 * it there. */
static void depth_writeback_for(const Nv2aStage *st)
{
    uint32_t i, y, x, w, h;
    DepthSurf *d = NULL;
    ID3D11Texture2D *staging = NULL;
    D3D11_TEXTURE2D_DESC td;
    D3D11_MAPPED_SUBRESOURCE m;

    if (!st->valid || !st->tex.offset || depth_format(st->tex.color)
        || (zconv_format(st->tex.color) && !st->cube && s_ps_zconv))
        return;                                   /* depth_view handles it on the GPU */
    for (i = 0; i < MAX_SURF; i++)
        if (s_depth[i].tex && s_depth[i].dirty && s_depth[i].pitch
            && (s_depth[i].va & 0x0FFFFFFFu) == (st->tex.offset & 0x0FFFFFFFu))
            d = &s_depth[i];
    if (!d)
        return;
    w = d->w;
    h = d->h;
    if (d->pitch / (d->z16 ? 2u : 4u) < w)
        w = d->pitch / (d->z16 ? 2u : 4u);
    memset(&td, 0, sizeof td);
    td.Width = d->w; td.Height = d->h; td.MipLevels = 1; td.ArraySize = 1;
    td.Format = DXGI_FORMAT_R24G8_TYPELESS;
    td.SampleDesc.Count = 1;
    td.Usage = D3D11_USAGE_STAGING;
    td.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
    if (FAILED(ID3D11Device_CreateTexture2D(s_dev, &td, NULL, &staging)))
        return;
    ID3D11DeviceContext_CopyResource(s_ctx, (ID3D11Resource *)staging, (ID3D11Resource *)d->tex);
    if (FAILED(ID3D11DeviceContext_Map(s_ctx, (ID3D11Resource *)staging, 0, D3D11_MAP_READ, 0, &m))) {
        ID3D11Texture2D_Release(staging);
        return;
    }
    if (s_ab && s_zpatches < 4) {
        uint32_t bytes = d->pitch * h;
        uint8_t *saved = (uint8_t *)malloc(bytes);
        if (!saved) {
            ID3D11DeviceContext_Unmap(s_ctx, (ID3D11Resource *)staging, 0);
            ID3D11Texture2D_Release(staging);
            return;
        }
        memcpy(saved, guest(d->va), bytes);
        s_zpatch[s_zpatches].va = d->va;
        s_zpatch[s_zpatches].bytes = bytes;
        s_zpatch[s_zpatches].saved = saved;
        s_zpatches++;
    } else if (s_ab) {
        ID3D11DeviceContext_Unmap(s_ctx, (ID3D11Resource *)staging, 0);
        ID3D11Texture2D_Release(staging);
        return;
    }
    for (y = 0; y < h; y++) {
        const uint32_t *src = (const uint32_t *)((const uint8_t *)m.pData + (size_t)y * m.RowPitch);
        uint8_t *row = guest(d->va + y * d->pitch);
        for (x = 0; x < w; x++) {
            uint32_t v = src[x], z = v & 0xFFFFFFu, sten = v >> 24;
            if (d->z16)
                ((uint16_t *)row)[x] = (uint16_t)(z >> 8);
            else
                ((uint32_t *)row)[x] = (z << 8) | sten;
        }
    }
    ID3D11DeviceContext_Unmap(s_ctx, (ID3D11Resource *)staging, 0);
    ID3D11Texture2D_Release(staging);
    if (!s_ab)
        d->dirty = 0;               /* A/B: guest memory goes back, so redo it */
    tex_forget(d->va);
    {
        static int told;
        if (told++ < 4)
            fprintf(stderr, "[GPU] depth %08X (%ux%u%s) copied back to be sampled as"
                    " texture format %02X%c", d->va, w, h, d->z16 ? " Z16" : "",
                    st->tex.color, 10);
    }
}

/* ---- textures ------------------------------------------------------------ */

typedef struct {
    uint32_t offset, color, w, h, pitch, palette, cube;
    uint64_t hash;
    unsigned checked_flip, used;
    ID3D11Texture2D *tex;
    ID3D11ShaderResourceView *srv;
} TexEntry;

#define MAX_TEX 512
static TexEntry s_tex[MAX_TEX];

static DXGI_FORMAT dxt_format(uint32_t color)
{
    switch (color) {
    case 0x0C: return DXGI_FORMAT_BC1_UNORM;            /* DXT1 */
    case 0x0E: return DXGI_FORMAT_BC2_UNORM;            /* DXT2/3 */
    case 0x0F: return DXGI_FORMAT_BC3_UNORM;            /* DXT4/5 */
    default:   return DXGI_FORMAT_UNKNOWN;
    }
}

static uint64_t stage_hash(const Nv2aStage *st)
{
    uint32_t bytes = nv2a_backend_stage_bytes(st);
    uint64_t h = mem_hash(st->tex.offset, bytes & ~7u);
    if (st->palette)
        h ^= mem_hash(st->palette, 256 * 4) * 31u;
    return h;
}

static void tex_release(TexEntry *e)
{
    if (e->srv) ID3D11ShaderResourceView_Release(e->srv);
    if (e->tex) ID3D11Texture2D_Release(e->tex);
    memset(e, 0, sizeof *e);
}

/* (Re)fill a texture entry from guest memory: DXT as compressed blocks, the
 * rest decoded to B8G8R8A8 by the executor (nv2a_backend_decode_stage). */
static int tex_upload(TexEntry *e, const Nv2aStage *st)
{
    D3D11_TEXTURE2D_DESC td;
    D3D11_SUBRESOURCE_DATA init[6];
    uint32_t faces = st->cube ? 6u : 1u, f;
    DXGI_FORMAT bc = dxt_format(st->tex.color);
    uint32_t *px = NULL;
    int ok = 1;

    if (e->tex) {
        if (e->srv) ID3D11ShaderResourceView_Release(e->srv);
        ID3D11Texture2D_Release(e->tex);
        e->tex = NULL; e->srv = NULL;
    }
    memset(&td, 0, sizeof td);
    td.Width = st->tex.width;
    td.Height = st->tex.height;
    td.MipLevels = 1;
    td.ArraySize = faces;
    td.SampleDesc.Count = 1;
    td.Usage = D3D11_USAGE_IMMUTABLE;
    td.BindFlags = D3D11_BIND_SHADER_RESOURCE;
    td.MiscFlags = st->cube ? D3D11_RESOURCE_MISC_TEXTURECUBE : 0;
    if (bc != DXGI_FORMAT_UNKNOWN && !(st->tex.width & 3) && !(st->tex.height & 3)) {
        /* NV2A DXT blocks are stored in plain row order, as BCn expects. */
        uint32_t row = (st->tex.width / 4) * (bc == DXGI_FORMAT_BC1_UNORM ? 8u : 16u);
        uint32_t stride = st->cube ? nv2a_backend_stage_bytes(st) / 6u : 0u;
        td.Format = bc;
        for (f = 0; f < faces; f++) {
            init[f].pSysMem = guest(st->tex.offset + f * stride);
            init[f].SysMemPitch = row;
            init[f].SysMemSlicePitch = 0;
        }
    } else {
        size_t n = (size_t)st->tex.width * st->tex.height;
        td.Format = DXGI_FORMAT_B8G8R8A8_UNORM;
        px = (uint32_t *)malloc(n * 4 * faces);
        if (!px)
            return 0;
        for (f = 0; f < faces && ok; f++) {
            ok = nv2a_backend_decode_stage(st, f, px + n * f);
            init[f].pSysMem = px + n * f;
            init[f].SysMemPitch = st->tex.width * 4;
            init[f].SysMemSlicePitch = 0;
        }
    }
    if (ok)
        ok = SUCCEEDED(ID3D11Device_CreateTexture2D(s_dev, &td, init, &e->tex))
          && SUCCEEDED(ID3D11Device_CreateShaderResourceView(s_dev, (ID3D11Resource *)e->tex,
                                                              NULL, &e->srv));
    free(px);
    return ok;
}

static void tex_forget(uint32_t va)
{
    uint32_t i;
    for (i = 0; i < MAX_TEX; i++)
        if (s_tex[i].tex && (s_tex[i].offset & 0x0FFFFFFFu) == (va & 0x0FFFFFFFu))
            s_tex[i].checked_flip = s_flips - 1u;
}

static ColorSurf *color_by_va(uint32_t va)
{
    uint32_t i;
    for (i = 0; i < MAX_SURF; i++)
        if (s_color[i].tex && s_color[i].va == va)
            return &s_color[i];
    return NULL;
}

/* The view a stage samples: a render target the title drew into (bound as
 * it is on the GPU), or the guest texture, uploaded on first use and again
 * whenever its bytes change (checked once a frame). */
static ID3D11ShaderResourceView *stage_view(const Nv2aStage *st, int *from_rt)
{
    uint32_t i, victim = 0;
    TexEntry *e;
    ColorSurf *rt;

    *from_rt = 0;
    if (!st->valid || !st->tex.offset || !st->tex.width || !st->tex.height)
        return NULL;
    {
        ID3D11ShaderResourceView *zv = depth_view(st);
        if (zv)
            return zv;
    }
    if (!st->cube && (rt = color_by_va(st->tex.offset)) != NULL) {
        *from_rt = 1;
        return rt->srv;
    }
    for (i = 0; i < MAX_TEX; i++) {
        e = &s_tex[i];
        if (e->tex && e->offset == st->tex.offset && e->color == st->tex.color
            && e->w == st->tex.width && e->h == st->tex.height
            && e->pitch == st->tex.pitch && e->palette == st->palette
            && e->cube == (uint32_t)st->cube) {
            e->used = ++s_use;
            if (e->checked_flip != s_flips) {
                uint64_t h = stage_hash(st);
                e->checked_flip = s_flips;
                if (h != e->hash) {
                    e->hash = h;
                    if (!tex_upload(e, st))
                        return NULL;
                }
            }
            return e->srv;
        }
    }
    for (i = 0; i < MAX_TEX; i++) {
        if (!s_tex[i].tex) { victim = i; break; }
        if (s_tex[i].used < s_tex[victim].used)
            victim = i;
    }
    e = &s_tex[victim];
    tex_release(e);
    e->offset = st->tex.offset; e->color = st->tex.color;
    e->w = st->tex.width; e->h = st->tex.height; e->pitch = st->tex.pitch;
    e->palette = st->palette; e->cube = (uint32_t)st->cube;
    e->hash = stage_hash(st);
    e->checked_flip = s_flips;
    e->used = ++s_use;
    if (!tex_upload(e, st)) {
        tex_release(e);
        return NULL;
    }
    return e->srv;
}

static D3D11_TEXTURE_ADDRESS_MODE address(uint32_t m)
{
    switch (m) {
    case 2:  return D3D11_TEXTURE_ADDRESS_MIRROR;
    case 3:  return D3D11_TEXTURE_ADDRESS_CLAMP;
    case 4:  return D3D11_TEXTURE_ADDRESS_BORDER;
    case 5:  return D3D11_TEXTURE_ADDRESS_CLAMP;
    default: return D3D11_TEXTURE_ADDRESS_WRAP;
    }
}

/* Level 0, bilinear when the filter asks for tent anywhere -- the software
 * rasteriser's rule (rc_texel), so A/B compares like with like. */
static void bind_stage_sampler(int slot, const Nv2aStage *st)
{
    D3D11_SAMPLER_DESC sd;
    ID3D11SamplerState *ss = NULL;
    uint32_t mag = (st->tex.filter >> 24) & 0xF, min = (st->tex.filter >> 16) & 0xFF;
    int linear = mag == 2 || min == 2 || min == 4 || min == 6;

    memset(&sd, 0, sizeof sd);
    sd.Filter = linear ? D3D11_FILTER_MIN_MAG_MIP_LINEAR : D3D11_FILTER_MIN_MAG_MIP_POINT;
    sd.AddressU = address(st->tex.addr_u);
    sd.AddressV = address(st->tex.addr_v);
    sd.AddressW = D3D11_TEXTURE_ADDRESS_CLAMP;
    if (st->border_color)
        argb_to_float(st->border, sd.BorderColor);
    sd.ComparisonFunc = D3D11_COMPARISON_NEVER;
    sd.MaxLOD = 0.0f;
    ID3D11Device_CreateSamplerState(s_dev, &sd, &ss);
    ID3D11DeviceContext_PSSetSamplers(s_ctx, (UINT)slot, 1, &ss);
    if (ss) ID3D11SamplerState_Release(ss);
}

/* A depth-format stage's comparison: SET_SHADOW_COMPARE_FUNC through xemu's
 * table (NEVER, GREATER, EQUAL, GEQUAL, LESS, NOTEQUAL, LEQUAL, ALWAYS), as
 * "r/q FUNC stored depth"; PCF when the stage filters. RECOMP_SHADOW_FUNC=<n>
 * forces a D3D11 comparison (1 never .. 8 always) for checking it by eye. */
static void bind_shadow_sampler(int slot, const Nv2aStage *st, uint32_t func)
{
    static const D3D11_COMPARISON_FUNC map[8] = {
        D3D11_COMPARISON_NEVER, D3D11_COMPARISON_GREATER, D3D11_COMPARISON_EQUAL,
        D3D11_COMPARISON_GREATER_EQUAL, D3D11_COMPARISON_LESS, D3D11_COMPARISON_NOT_EQUAL,
        D3D11_COMPARISON_LESS_EQUAL, D3D11_COMPARISON_ALWAYS };
    static int force = -1, told;
    D3D11_SAMPLER_DESC sd;
    ID3D11SamplerState *ss = NULL;
    uint32_t mag = (st->tex.filter >> 24) & 0xF, min = (st->tex.filter >> 16) & 0xFF;
    int linear = mag == 2 || min == 2 || min == 4 || min == 6;

    if (force < 0) {
        const char *e = getenv("RECOMP_SHADOW_FUNC");
        force = e ? atoi(e) : 0;
    }
    if (told++ < 2)
        fprintf(stderr, "[GPU] shadow map %08X format %02X: compare func %u%s\n",
                st->tex.offset, st->tex.color, func, force ? " (overridden)" : "");
    memset(&sd, 0, sizeof sd);
    sd.Filter = linear ? D3D11_FILTER_COMPARISON_MIN_MAG_LINEAR_MIP_POINT
                       : D3D11_FILTER_COMPARISON_MIN_MAG_MIP_POINT;
    sd.AddressU = address(st->tex.addr_u);
    sd.AddressV = address(st->tex.addr_v);
    sd.AddressW = D3D11_TEXTURE_ADDRESS_CLAMP;
    if (st->border_color)
        argb_to_float(st->border, sd.BorderColor);
    sd.ComparisonFunc = (force >= 1 && force <= 8) ? (D3D11_COMPARISON_FUNC)force : map[func & 7];
    sd.MaxLOD = 0.0f;
    ID3D11Device_CreateSamplerState(s_dev, &sd, &ss);
    ID3D11DeviceContext_PSSetSamplers(s_ctx, (UINT)(4 + slot), 1, &ss);
    if (ss) ID3D11SamplerState_Release(ss);
}

/* ---- the back end ------------------------------------------------------- */

static void be_clear(const Nv2aSurface *s, const Nv2aRenderState *rs,
                     uint32_t flags, uint32_t argb, uint32_t zstencil)
{
    ColorSurf *c;
    DepthSurf *d = NULL;
    Constants k;
    Nv2aRenderState st;
    D3D11_DEPTH_STENCIL_DESC dd;
    D3D11_BLEND_DESC bd;
    ID3D11DepthStencilState *ds = NULL;
    ID3D11BlendState *b = NULL;
    UINT x1, y1;
    float zero[4] = {0, 0, 0, 0};

    if (!device_init() || !(c = color_surface(s)))
        return;
    if (flags & 0x03)
        d = depth_surface(rs->zeta_va, c->w, c->h);
    if (d) {
        d->dirty = 1;
        if (rs->zeta_pitch) d->pitch = rs->zeta_pitch;
        d->z16 = rs->depth_full < 70000.0f;
    }
    x1 = rs->clear_x1 < c->w ? rs->clear_x1 : c->w;
    y1 = rs->clear_y1 < c->h ? rs->clear_y1 : c->h;
    if (rs->clear_x0 >= x1 || rs->clear_y0 >= y1)
        return;
    st = *rs;
    bind_surface(c, d, &st, rs->clear_x0, rs->clear_y0, x1, y1);

    /* Colour channels (CLEAR_SURFACE R 0x10, G 0x20, B 0x40, A 0x80) through
     * the write mask, depth through an ALWAYS test that writes, stencil
     * through REPLACE: one triangle covers every combination, and the
     * scissor is the clear rect. */
    memset(&bd, 0, sizeof bd);
    bd.RenderTarget[0].RenderTargetWriteMask =
        (UINT8)(((flags & 0x10) ? D3D11_COLOR_WRITE_ENABLE_RED : 0)
              | ((flags & 0x20) ? D3D11_COLOR_WRITE_ENABLE_GREEN : 0)
              | ((flags & 0x40) ? D3D11_COLOR_WRITE_ENABLE_BLUE : 0)
              | ((flags & 0x80) ? D3D11_COLOR_WRITE_ENABLE_ALPHA : 0));
    ID3D11Device_CreateBlendState(s_dev, &bd, &b);
    ID3D11DeviceContext_OMSetBlendState(s_ctx, b, zero, 0xFFFFFFFFu);
    if (b) ID3D11BlendState_Release(b);
    memset(&dd, 0, sizeof dd);
    dd.DepthEnable = (d && (flags & 0x01)) ? TRUE : FALSE;
    dd.DepthFunc = D3D11_COMPARISON_ALWAYS;
    dd.DepthWriteMask = D3D11_DEPTH_WRITE_MASK_ALL;
    dd.StencilEnable = (d && (flags & 0x02)) ? TRUE : FALSE;
    dd.StencilReadMask = 0xFF;
    dd.StencilWriteMask = 0xFF;
    dd.FrontFace.StencilFunc = D3D11_COMPARISON_ALWAYS;
    dd.FrontFace.StencilFailOp = D3D11_STENCIL_OP_REPLACE;
    dd.FrontFace.StencilDepthFailOp = D3D11_STENCIL_OP_REPLACE;
    dd.FrontFace.StencilPassOp = D3D11_STENCIL_OP_REPLACE;
    dd.BackFace = dd.FrontFace;
    ID3D11Device_CreateDepthStencilState(s_dev, &dd, &ds);
    ID3D11DeviceContext_OMSetDepthStencilState(s_ctx, ds,
                                               rs->depth_full < 70000.0f ? 0 : (zstencil & 0xFF));
    if (ds) ID3D11DepthStencilState_Release(ds);

    memset(&k, 0, sizeof k);
    k.surf[0] = (float)c->w;
    k.surf[1] = (float)c->h;
    if (rs->depth_full < 70000.0f)                 /* Z16 */
        k.clear_z = (float)(zstencil & 0xFFFF) / 65535.0f;
    else                                           /* Z24S8: depth on top */
        k.clear_z = (float)(zstencil >> 8) / 16777215.0f;
    argb_to_float(argb, k.clear_col);
    ID3D11DeviceContext_UpdateSubresource(s_ctx, (ID3D11Resource *)s_cb, 0, NULL, &k, 0, 0);
    ID3D11DeviceContext_IASetInputLayout(s_ctx, NULL);
    ID3D11DeviceContext_IASetPrimitiveTopology(s_ctx, D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    ID3D11DeviceContext_VSSetShader(s_ctx, s_vs_clear, NULL, 0);
    ID3D11DeviceContext_PSSetShader(s_ctx, s_ps_clear, NULL, 0);
    ID3D11DeviceContext_Draw(s_ctx, 3, 0);
    target_done();

    /* A surface the CPU has been writing lately (a movie playing into the back
     * buffer): the clear goes into guest memory too, as it would on the
     * console. Otherwise guest memory still holds the last movie frame, Bink
     * blitting that same frame again (the movie runs slower than the flips)
     * changes no byte, the write goes unseen, and the cleared surface is
     * shown -- the movie's black flashes. Surfaces only the GPU draws (all
     * of them in game) skip this. */
    if ((flags & 0xF0) && c->snap && c->cpu_flip && s_flips - c->cpu_flip <= 120
        && !cpuwrite_off()) {
        uint32_t mask = ((flags & 0x10) ? 0x00FF0000u : 0) | ((flags & 0x20) ? 0x0000FF00u : 0)
                      | ((flags & 0x40) ? 0x000000FFu : 0) | ((flags & 0x80) ? 0xFF000000u : 0);
        uint32_t fill = argb & mask, y, x;
        for (y = rs->clear_y0; y < y1; y++) {
            uint32_t *g = (uint32_t *)guest(c->va + y * c->pitch);
            uint32_t *sn = (uint32_t *)(c->snap + (size_t)y * c->pitch);
            for (x = rs->clear_x0; x < x1; x++) {
                uint32_t v = (sn[x] & ~mask) | fill;
                sn[x] = v;
                g[x] = v;
            }
        }
        color_hashes(c);
    }
}

/* A vertex-program batch: every output, the stage textures, depth bias and
 * the alpha test. Split into pieces when it outgrows the vertex ring. */
/* Everything on the pixel side of a full or program batch: rasterizer
 * state with depth bias, the stage textures and samplers, the combiner and
 * alpha-test constants, and ps_full. */
static void prepare_pixel(ColorSurf *c, const Nv2aBatch *b)
{
    const Nv2aRenderState *rs = b->state;
    D3D11_RASTERIZER_DESC rd;
    ID3D11RasterizerState *r = NULL;
    ID3D11ShaderResourceView *views[8] = {0};
    Constants k;
    int st, from_rt;

    memset(&rd, 0, sizeof rd);
    rd.FillMode = D3D11_FILL_SOLID;
    rd.CullMode = D3D11_CULL_NONE;
    rd.DepthClipEnable = FALSE;
    rd.ScissorEnable = TRUE;
    if (rs->poly_offset_enable) {
        /* One depth unit is one step of a D24 (or D16) buffer, which is
         * D3D11's "r"; the slope term is in the same units. */
        rd.DepthBias = (INT)rs->poly_offset_units;
        rd.SlopeScaledDepthBias = rs->poly_offset_factor;
    }
    ID3D11Device_CreateRasterizerState(s_dev, &rd, &r);
    ID3D11DeviceContext_RSSetState(s_ctx, r);
    if (r) ID3D11RasterizerState_Release(r);

    for (st = 0; st < 4; st++)
        depth_writeback_for(&b->stages[st]);
    for (st = 0; st < 4; st++) {
        ID3D11ShaderResourceView *v = stage_view(&b->stages[st], &from_rt);
        views[(b->stages[st].cube ? 4 : 0) + st] = v;
        if (v)
            bind_stage_sampler(st, &b->stages[st]);
        if (v && depth_format(b->stages[st].tex.color))
            bind_shadow_sampler(st, &b->stages[st], b->shadow_func);
    }
    depth_unpatch();
    ID3D11DeviceContext_PSSetShaderResources(s_ctx, 0, 8, views);

    memset(&k, 0, sizeof k);
    k.surf[0] = (float)c->w;
    k.surf[1] = (float)c->h;
    k.depth_inv = rs->depth_full > 0.0f ? 1.0f / rs->depth_full : 1.0f / 16777215.0f;
    k.st0_size[0] = (float)(b->stages[0].tex.width ? b->stages[0].tex.width : 1);
    k.st0_size[1] = (float)(b->stages[0].tex.height ? b->stages[0].tex.height : 1);
    k.st0_mode = (views[0] || views[4]) ? (float)b->stages[0].mode : 0.0f;
    k.st0_norm = nv2a_backend_stage_normalised(&b->stages[0]) ? 1.0f : 0.0f;
    {
        /* The combiner program and everything per-batch it reads. */
        RcConstants rk;
        const Nv2aCombiner *rc = &b->rc;
        uint32_t flags = rc->control >> 8, i2;
        memset(&rk, 0, sizeof rk);
        for (i2 = 0; i2 < 8; i2++) {
            rk.cw[i2][0] = rc->color_icw[i2];
            rk.cw[i2][1] = rc->alpha_icw[i2];
            rk.cw[i2][2] = rc->color_ocw[i2];
            rk.cw[i2][3] = rc->alpha_ocw[i2];
            argb_to_float(rc->factor0[(flags & 0x010) ? i2 : 0], rk.c0[i2]);
            argb_to_float(rc->factor1[(flags & 0x100) ? i2 : 0], rk.c1[i2]);
        }
        rk.misc[0] = rc->control;
        rk.misc[1] = rc->final0;
        rk.misc[2] = rc->final1;
        rk.misc[3] = rc->stage_program;
        argb_to_float(rc->final_c0, rk.fc0);
        argb_to_float(rc->final_c1, rk.fc1);
        /* SET_FOG_COLOR has R in bits 0-7, the reverse of a D3DCOLOR. */
        rk.fogc[0] = (b->fog_color & 0xFF) / 255.0f;
        rk.fogc[1] = ((b->fog_color >> 8) & 0xFF) / 255.0f;
        rk.fogc[2] = ((b->fog_color >> 16) & 0xFF) / 255.0f;
        for (i2 = 0; i2 < 4; i2++) {
            const Nv2aStage *sg = &b->stages[i2];
            rk.st_info[i2][0] = (float)(sg->tex.width ? sg->tex.width : 1);
            rk.st_info[i2][1] = (float)(sg->tex.height ? sg->tex.height : 1);
            rk.st_info[i2][2] = nv2a_backend_stage_normalised(sg) ? 1.0f : 0.0f;
            rk.st_info[i2][3] = (views[i2] || views[4 + i2]) ? 1.0f : 0.0f;
            if (sg->cube)
                rk.flags[3] |= 1u << i2;
            if (depth_format(sg->tex.color) && (views[i2] || views[4 + i2]))
                rk.shadow[0] |= 1u << i2;
            rk.zscale[i2] = (sg->tex.color == 0x2C || sg->tex.color == 0x2D
                             || sg->tex.color == 0x30 || sg->tex.color == 0x31)
                          ? 1.0f / 65535.0f : 1.0f / 16777215.0f;
        }
        rk.flags[0] = b->use_rc ? 1u : 0u;
        rk.flags[1] = b->fixed_textured ? 1u : 0u;
        rk.flags[2] = b->clip_plane_mode;
        ID3D11DeviceContext_UpdateSubresource(s_ctx, (ID3D11Resource *)s_cb_rc, 0, NULL,
                                              &rk, 0, 0);
        ID3D11DeviceContext_PSSetConstantBuffers(s_ctx, 1, 1, &s_cb_rc);
    }
    k.alpha_on = rs->alpha_test_enable ? 1.0f : 0.0f;
    k.alpha_func = rs->alpha_func >= 0x200 && rs->alpha_func <= 0x207
                 ? (float)(rs->alpha_func - 0x200) : 7.0f;
    k.alpha_ref = (float)(rs->alpha_ref & 0xFF);
    ID3D11DeviceContext_UpdateSubresource(s_ctx, (ID3D11Resource *)s_cb, 0, NULL, &k, 0, 0);
    ID3D11DeviceContext_PSSetShader(s_ctx, s_ps_full, NULL, 0);
}

static void draw_full(ColorSurf *c, const Nv2aBatch *b)
{
    UINT stride = sizeof(Nv2aVertexFull), per = (VB_BYTES / stride) / 3 * 3, done = 0;

    prepare_pixel(c, b);
    ID3D11DeviceContext_IASetInputLayout(s_ctx, s_layout_full);
    ID3D11DeviceContext_IASetPrimitiveTopology(s_ctx, D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    ID3D11DeviceContext_VSSetShader(s_ctx, s_vs_full, NULL, 0);
    while (done < b->count) {
        D3D11_MAPPED_SUBRESOURCE m;
        UINT n = b->count - done, bytes, off;
        if (n > per) n = per;
        bytes = n * stride;
        if (s_vb_pos + bytes > VB_BYTES)
            s_vb_pos = 0;
        if (FAILED(ID3D11DeviceContext_Map(s_ctx, (ID3D11Resource *)s_vb, 0,
                                           s_vb_pos ? D3D11_MAP_WRITE_NO_OVERWRITE
                                                    : D3D11_MAP_WRITE_DISCARD, 0, &m))) {
            target_done();
            return;
        }
        memcpy((uint8_t *)m.pData + s_vb_pos, b->full + done, bytes);
        ID3D11DeviceContext_Unmap(s_ctx, (ID3D11Resource *)s_vb, 0);
        off = s_vb_pos;
        s_vb_pos += bytes;
        /* Keep every vertex at a multiple of the stride from offset 0. */
        s_vb_pos = (s_vb_pos + 127u) & ~127u;
        ID3D11DeviceContext_IASetVertexBuffers(s_ctx, 0, 1, &s_vb, &stride, &off);
        ID3D11DeviceContext_Draw(s_ctx, n, 0);
        done += n;
    }
    ID3D11DeviceContext_RSSetState(s_ctx, s_rs);
    target_done();
}

static const char k_vsh_prelude[] =
    "/* The NV2A vertex program on the GPU (nv2a_vsh_hlsl writes vsh_prog). The\n"
    " * attributes come from a raw copy of the draw's vertex data, decoded as\n"
    " * fetch_attr does; the program's outputs get what transform_vertex and the\n"
    " * near-plane clipper do on the CPU, then the pixel side is ps_full's. */\n"
    "cbuffer C : register(b0) { float2 surf; float depth_inv; float clear_z; float4 clear_col;\n"
    "  float2 st0_size; float st0_mode; float st0_norm; float alpha_ref; float alpha_func; float alpha_on; float pad0; };\n"
    "cbuffer VCB : register(b2) { float4 VC[192]; };\n"
    "cbuffer VA : register(b3) {\n"
    "  uint4 va_desc[16];   /* x byte of element `first`, y stride (0: use value), z type | size << 8, w first */\n"
    "  float4 va_value[16];\n"
    "  float4 vp;           /* aa_sx, aa_sy, clip_min, clip_w */\n"
    "  uint4 fogm;          /* fog enable, mode */\n"
    "  float4 fogp;         /* fog params */\n"
    "};\n"
    "ByteAddressBuffer VB : register(t8);\n"
    "\n"
    "uint ld32(uint a) {\n"
    "  uint s = (a & 3) * 8, w0 = VB.Load(a & ~3u);\n"
    "  if (s == 0) return w0;\n"
    "  return (w0 >> s) | (VB.Load((a & ~3u) + 4) << (32 - s));\n"
    "}\n"
    "uint ld8(uint a) { return (VB.Load(a & ~3u) >> ((a & 3) * 8)) & 0xFF; }\n"
    "int ld16s(uint a) { uint v = ld8(a) | (ld8(a + 1) << 8); return (int)(v << 16) >> 16; }\n"
    "\n"
    "float4 fetch(uint k, uint idx) {\n"
    "  uint4 d = va_desc[k];\n"
    "  if (d.y == 0) return va_value[k];\n"
    "  uint a = d.x + (idx - d.w) * d.y, type = d.z & 0xFF, size = d.z >> 8, i;\n"
    "  float4 r = float4(0, 0, 0, 1);\n"
    "  if (type == 0) {                                     /* D3DCOLOR: B,G,R,A bytes */\n"
    "    uint c = ld32(a);\n"
    "    return float4((c >> 16) & 0xFF, (c >> 8) & 0xFF, c & 0xFF, c >> 24) / 255.0;\n"
    "  }\n"
    "  if (type == 6) {                                     /* packed 11:11:10 normal */\n"
    "    uint c = ld32(a);\n"
    "    return float4((float)((int)(c << 21) >> 21) / 1023.0, (float)((int)(c << 10) >> 21) / 1023.0,\n"
    "                  (float)((int)c >> 22) / 511.0, 1.0);\n"
    "  }\n"
    "  [unroll] for (i = 0; i < 4; i++) {\n"
    "    if (i < size) {\n"
    "      if (type == 2) r[i] = asfloat(ld32(a + i * 4));\n"
    "      else if (type == 4) r[i] = ld8(a + i) / 255.0;\n"
    "      else if (type == 1) r[i] = ld16s(a + i * 2) / 32767.0;\n"
    "      else if (type == 5) r[i] = (float)ld16s(a + i * 2);\n"
    "    }\n"
    "  }\n"
    "  return r;\n"
    "}\n"
    "\n"
    "int cidx(int i) { return (i >= 0 && i < 192) ? i : 0; }\n"
    "float rcc(float x) {\n"
    "  float f = 1.0 / x, m = abs(f);\n"
    "  if (m < 5.42101e-20) f = f < 0 ? -5.42101e-20 : 5.42101e-20;\n"
    "  if (m > 1.884467e19) f = f < 0 ? -1.884467e19 : 1.884467e19;\n"
    "  return f;\n"
    "}\n"
    "float4 ilu_exp(float x) { float fl = floor(x); return float4(exp2(fl), x - fl, exp2(x), 1.0); }\n"
    "float4 ilu_log(float x) {\n"
    "  float ax = abs(x);\n"
    "  if (ax == 0.0) return float4(-1.#INF, 1.0, -1.#INF, 1.0);\n"
    "  float e = floor(log2(ax));\n"
    "  return float4(e, ax / exp2(e), log2(ax), 1.0);\n"
    "}\n"
    "float4 ilu_lit(float4 c) {\n"
    "  float nl = max(c.x, 0.0), nh = max(c.y, 0.0), p = clamp(c.w, -127.9961, 127.9961);\n"
    "  float sp = (nh == 0.0 && p == 0.0) ? 1.0 : pow(nh, p);\n"
    "  return float4(1.0, nl, c.x > 0.0 ? sp : 0.0, 1.0);\n"
    "}\n"
    "\n"
    "/* The fixed-function fog unit (fog_factor in the executor). */\n"
    "float fog_factor(float d) {\n"
    "  if (fogm.x == 0) return 1.0;\n"
    "  uint m = fogm.y; float f;\n"
    "  if (isinf(d)) return (m == 0x801 || m == 0x802 || m == 0x803) ? 0.0 : 1.0;\n"
    "  if (m == 0x800 || m == 0x802) f = fogp.x + exp2(d * fogp.y * 16.0) - 1.5;\n"
    "  else if (m == 0x801 || m == 0x803) f = fogp.x + exp2(-d * d * fogp.y * fogp.y * 32.0) - 1.5;\n"
    "  else f = fogp.x + d * fogp.y - 1.0;\n"
    "  if (m == 0x802 || m == 0x803 || m == 0x804) f = abs(f);\n"
    "  if (isnan(f)) f = 1.0;\n"
    "  return saturate(f);\n"
    "}\n";
static const char k_vsh_main[] =
    "struct PO { float4 p : SV_Position;\n"
    "  float4 d0 : COLOR0; float4 d1 : COLOR1; float fogf : FOG;\n"
    "  float4 t0 : TEXCOORD0; float4 t1 : TEXCOORD1; float4 t2 : TEXCOORD2; float4 t3 : TEXCOORD3;\n"
    "  float2 clip : SV_ClipDistance0; };\n"
    "PO vs_prog(uint vid : SV_VertexID) {\n"
    "  float4 v[16], P, O[13]; PO o;\n"
    "  [unroll] for (uint k = 0; k < 16; k++) v[k] = fetch(k, vid);\n"
    "  vsh_prog(v, P, O);\n"
    "  /* transform_vertex: a w of +0 or +inf draws at w = 1; the AA scale. */\n"
    "  if ((P.w == 0.0 || isinf(P.w)) && !(asuint(P.w) & 0x80000000u)) P.w = 1.0;\n"
    "  P.x *= vp.x; P.y *= vp.y;\n"
    "  float w = P.w, x = P.x / surf.x * 2.0 - 1.0, y = 1.0 - P.y / surf.y * 2.0;\n"
    "  o.p = float4(x * w, y * w, P.z * depth_inv * w, w);\n"
    "  /* raster_xf_clipped's planes: w >= NV_CLIP_W and z >= clip_min, in (z*w, w). */\n"
    "  o.clip = float2(w - vp.w, P.z * w - vp.z * w);\n"
    "  o.d0 = saturate(O[3]); o.d1 = saturate(O[4]); o.fogf = fog_factor(O[5].x);\n"
    "  o.t0 = O[9]; o.t1 = O[10]; o.t2 = O[11]; o.t3 = O[12];\n"
    "  return o;\n"
    "}\n";

/* ---- vertex programs on the GPU (draw_program) -------------------------- */

typedef struct {
    uint32_t desc[16][4];
    float    value[16][4];
    float    vp[4];
    uint32_t fogm[4];
    float    fogp[4];
} VaConstants;

#define RAW_BYTES (32u << 20)
#define IB_BYTES  (16u << 20)
#define MAX_PROG  256
static struct { uint32_t hash; ID3D11VertexShader *vs; int failed; } s_prog[MAX_PROG];
static ID3D11Buffer *s_raw, *s_ib, *s_cb_vc, *s_cb_va;
static ID3D11ShaderResourceView *s_raw_srv;
static uint32_t s_raw_pos, s_ib_pos, s_vc_rev = 0xFFFFFFFFu;
static int s_prog_init, s_prog_failed;

static int prog_init(void)
{
    D3D11_BUFFER_DESC bd;
    D3D11_SHADER_RESOURCE_VIEW_DESC sd;

    if (s_prog_init || s_prog_failed)
        return s_prog_init;
    memset(&bd, 0, sizeof bd);
    bd.ByteWidth = RAW_BYTES;
    bd.Usage = D3D11_USAGE_DEFAULT;
    bd.BindFlags = D3D11_BIND_SHADER_RESOURCE;
    bd.MiscFlags = D3D11_RESOURCE_MISC_BUFFER_ALLOW_RAW_VIEWS;
    ID3D11Device_CreateBuffer(s_dev, &bd, NULL, &s_raw);
    memset(&sd, 0, sizeof sd);
    sd.Format = DXGI_FORMAT_R32_TYPELESS;
    sd.ViewDimension = D3D11_SRV_DIMENSION_BUFFEREX;
    sd.BufferEx.NumElements = RAW_BYTES / 4;
    sd.BufferEx.Flags = D3D11_BUFFEREX_SRV_FLAG_RAW;
    if (s_raw)
        ID3D11Device_CreateShaderResourceView(s_dev, (ID3D11Resource *)s_raw, &sd, &s_raw_srv);
    memset(&bd, 0, sizeof bd);
    bd.ByteWidth = IB_BYTES;
    bd.Usage = D3D11_USAGE_DYNAMIC;
    bd.BindFlags = D3D11_BIND_INDEX_BUFFER;
    bd.CPUAccessFlags = D3D11_CPU_ACCESS_WRITE;
    ID3D11Device_CreateBuffer(s_dev, &bd, NULL, &s_ib);
    memset(&bd, 0, sizeof bd);
    bd.Usage = D3D11_USAGE_DEFAULT;
    bd.BindFlags = D3D11_BIND_CONSTANT_BUFFER;
    bd.ByteWidth = 192 * 16;
    ID3D11Device_CreateBuffer(s_dev, &bd, NULL, &s_cb_vc);
    bd.ByteWidth = sizeof(VaConstants);
    ID3D11Device_CreateBuffer(s_dev, &bd, NULL, &s_cb_va);
    s_prog_init = s_raw && s_raw_srv && s_ib && s_cb_vc && s_cb_va;
    s_prog_failed = !s_prog_init;
    return s_prog_init;
}

/* The program's vertex shader: compiled the first time its hash is seen. */
static ID3D11VertexShader *prog_shader(const Nv2aProgramDraw *pd)
{
    uint32_t slot = (pd->hash * 2654435761u) >> 24, i;
    size_t n1 = strlen(k_vsh_prelude), n2 = strlen(pd->hlsl), n3 = strlen(k_vsh_main);
    char *src;
    ID3DBlob *code = NULL, *err = NULL;
    HRESULT hr;

    for (i = 0; i < MAX_PROG; i++) {
        uint32_t k = (slot + i) % MAX_PROG;
        if (s_prog[k].vs || s_prog[k].failed) {
            if (s_prog[k].hash == pd->hash)
                return s_prog[k].vs;
            continue;
        }
        slot = k;
        break;
    }
    if (i == MAX_PROG)
        return NULL;
    src = (char *)malloc(n1 + n2 + n3 + 1);
    if (!src)
        return NULL;
    memcpy(src, k_vsh_prelude, n1);
    memcpy(src + n1, pd->hlsl, n2);
    memcpy(src + n1 + n2, k_vsh_main, n3 + 1);
    hr = D3DCompile(src, n1 + n2 + n3, "nv2a_vsh", NULL, NULL, "vs_prog", "vs_5_0",
                    D3DCOMPILE_OPTIMIZATION_LEVEL1, 0, &code, &err);
    s_prog[slot].hash = pd->hash;
    if (FAILED(hr)) {
        static int told;
        if (told++ < 4)
            fprintf(stderr, "[GPU] vertex program %08X failed to compile: %s\n", pd->hash,
                    err ? (const char *)ID3D10Blob_GetBufferPointer(err) : "?");
        s_prog[slot].failed = 1;
    } else {
        ID3D11Device_CreateVertexShader(s_dev, ID3D10Blob_GetBufferPointer(code),
                                        ID3D10Blob_GetBufferSize(code), NULL, &s_prog[slot].vs);
        if (!s_prog[slot].vs)
            s_prog[slot].failed = 1;
    }
    if (code) ID3D10Blob_Release(code);
    if (err) ID3D10Blob_Release(err);
    free(src);
    return s_prog[slot].vs;
}

static int be_draw_program(const Nv2aSurface *s, const Nv2aBatch *b)
{
    const Nv2aProgramDraw *pd = b->prog;
    ColorSurf *c;
    DepthSurf *d;
    ID3D11VertexShader *vs;
    VaConstants va;
    D3D11_MAPPED_SUBRESOURCE m;
    uint32_t a, ib_bytes = pd->index_count * 4, total = 0;
    static int off = -1;

    if (off < 0)
        off = getenv("RECOMP_GPU_VSH") && getenv("RECOMP_GPU_VSH")[0] == '0';
    if (off || !device_init() || !prog_init() || !(c = color_surface(s)))
        return 0;
    if (!(vs = prog_shader(pd)))
        return 0;                                 /* the CPU runs it instead */
    for (a = 0; a < 16; a++)
        if (pd->attrs[a].data)
            total += ((pd->attrs[a].bytes + 7u) & ~3u) + 4u;
    if (total > RAW_BYTES || ib_bytes > IB_BYTES)
        return 0;
    d = depth_surface(b->state->zeta_va, c->w, c->h);
    depth_note_draw(d, b->state);
    bind_surface(c, d, b->state, 0, 0, c->w, c->h);
    apply_state(b->state, d != NULL);
    prepare_pixel(c, b);

    /* The attributes: each used range copied, 4-byte aligned, into the raw
     * buffer; the shader reads element `first` at desc.x. */
    if (s_raw_pos + total > RAW_BYTES)
        s_raw_pos = 0;
    memset(&va, 0, sizeof va);
    for (a = 0; a < 16; a++) {
        const Nv2aAttr *at = &pd->attrs[a];
        memcpy(va.value[a], at->value, sizeof va.value[a]);
        if (!at->data)
            continue;
        {
            uintptr_t mis = (uintptr_t)at->data & 3u;
            uint32_t bytes = (at->bytes + (uint32_t)mis + 3u) & ~3u;
            D3D11_BOX box;
            box.left = s_raw_pos; box.right = s_raw_pos + bytes;
            box.top = 0; box.bottom = 1; box.front = 0; box.back = 1;
            ID3D11DeviceContext_UpdateSubresource(s_ctx, (ID3D11Resource *)s_raw, 0, &box,
                                                  at->data - mis, 0, 0);
            va.desc[a][0] = s_raw_pos + (uint32_t)mis;
            va.desc[a][1] = at->stride;
            va.desc[a][2] = at->type | (at->size << 8);
            va.desc[a][3] = at->first;
            s_raw_pos += bytes + 4u;
        }
    }
    va.vp[0] = pd->aa_sx; va.vp[1] = pd->aa_sy;
    va.vp[2] = pd->clip_min; va.vp[3] = pd->clip_w;
    va.fogm[0] = pd->fog_enable; va.fogm[1] = pd->fog_mode;
    va.fogp[0] = pd->fog_param[0]; va.fogp[1] = pd->fog_param[1];
    ID3D11DeviceContext_UpdateSubresource(s_ctx, (ID3D11Resource *)s_cb_va, 0, NULL, &va, 0, 0);
    if (pd->const_rev != s_vc_rev) {
        ID3D11DeviceContext_UpdateSubresource(s_ctx, (ID3D11Resource *)s_cb_vc, 0, NULL,
                                              pd->constants, 0, 0);
        s_vc_rev = pd->const_rev;
    }

    if (s_ib_pos + ib_bytes > IB_BYTES)
        s_ib_pos = 0;
    if (FAILED(ID3D11DeviceContext_Map(s_ctx, (ID3D11Resource *)s_ib, 0,
                                       s_ib_pos ? D3D11_MAP_WRITE_NO_OVERWRITE
                                                : D3D11_MAP_WRITE_DISCARD, 0, &m))) {
        target_done();
        return 0;
    }
    memcpy((uint8_t *)m.pData + s_ib_pos, pd->indices, ib_bytes);
    ID3D11DeviceContext_Unmap(s_ctx, (ID3D11Resource *)s_ib, 0);

    {
        ID3D11Buffer *vcb[2] = { s_cb_vc, s_cb_va };
        ID3D11DeviceContext_VSSetConstantBuffers(s_ctx, 2, 2, vcb);
        ID3D11DeviceContext_VSSetShaderResources(s_ctx, 8, 1, &s_raw_srv);
    }
    ID3D11DeviceContext_IASetInputLayout(s_ctx, NULL);
    ID3D11DeviceContext_IASetIndexBuffer(s_ctx, s_ib, DXGI_FORMAT_R32_UINT, 0);
    ID3D11DeviceContext_IASetPrimitiveTopology(s_ctx, D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    ID3D11DeviceContext_VSSetShader(s_ctx, vs, NULL, 0);
    ID3D11DeviceContext_DrawIndexed(s_ctx, pd->index_count, s_ib_pos / 4, 0);
    s_ib_pos += ib_bytes;
    ID3D11DeviceContext_RSSetState(s_ctx, s_rs);
    target_done();
    return 1;
}

static void be_draw(const Nv2aSurface *s, const Nv2aBatch *b)
{
    ColorSurf *c;
    DepthSurf *d;
    D3D11_MAPPED_SUBRESOURCE m;
    UINT bytes = b->count * (UINT)sizeof(Nv2aVertex), stride = sizeof(Nv2aVertex), off;

    if (!b->count || !device_init() || !(c = color_surface(s)))
        return;
    d = depth_surface(b->state->zeta_va, c->w, c->h);
    depth_note_draw(d, b->state);
    bind_surface(c, d, b->state, 0, 0, c->w, c->h);
    apply_state(b->state, d != NULL);
    if (b->full) {
        draw_full(c, b);
        return;
    }
    if (bytes > VB_BYTES) {
        target_done();
        return;
    }

    if (s_vb_pos + bytes > VB_BYTES)
        s_vb_pos = 0;
    if (FAILED(ID3D11DeviceContext_Map(s_ctx, (ID3D11Resource *)s_vb, 0,
                                       s_vb_pos ? D3D11_MAP_WRITE_NO_OVERWRITE
                                                : D3D11_MAP_WRITE_DISCARD, 0, &m))) {
        target_done();
        return;
    }
    memcpy((uint8_t *)m.pData + s_vb_pos, b->vertices, bytes);
    ID3D11DeviceContext_Unmap(s_ctx, (ID3D11Resource *)s_vb, 0);
    off = s_vb_pos;
    s_vb_pos += bytes;

    ID3D11DeviceContext_IASetInputLayout(s_ctx, s_layout);
    ID3D11DeviceContext_IASetVertexBuffers(s_ctx, 0, 1, &s_vb, &stride, &off);
    ID3D11DeviceContext_IASetPrimitiveTopology(s_ctx, D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    ID3D11DeviceContext_VSSetShader(s_ctx, s_vs, NULL, 0);
    ID3D11DeviceContext_PSSetShader(s_ctx, s_ps, NULL, 0);
    ID3D11DeviceContext_Draw(s_ctx, b->count, 0);
    target_done();
}

/* ---- the frame back to guest memory, or compared with it ---------------- */

static void write_bmp(const char *path, const uint32_t *px, uint32_t w, uint32_t h)
{
    FILE *f = fopen(path, "wb");
    uint32_t y, size = 54 + w * h * 4;
    uint8_t hd[54];
    if (!f)
        return;
    memset(hd, 0, sizeof hd);
    hd[0] = 'B'; hd[1] = 'M';
    memcpy(hd + 2, &size, 4);
    hd[10] = 54; hd[14] = 40;
    memcpy(hd + 18, &w, 4);
    memcpy(hd + 22, &h, 4);
    hd[26] = 1; hd[28] = 32;
    fwrite(hd, 1, 54, f);
    for (y = h; y-- > 0;)
        fwrite(px + (size_t)y * w, 4, w, f);
    fclose(f);
}

static void be_present_sync(void)
{
    uint32_t va, pitch, x0, y0, w, h, bpp, i, x, y;
    ColorSurf *c = NULL;
    ID3D11Texture2D *staging = NULL;
    D3D11_TEXTURE2D_DESC td;
    D3D11_MAPPED_SUBRESOURCE m;
    D3D11_BOX box;

    s_flips++;
    if (!s_dev)
        return;
    {
        /* RECOMP_GPU_DUMP_RT=<prefix>:<va>[,<va>...] (diagnostic): every 120
         * flips, those colour targets as BMPs, RGB and alpha side by side. */
        static const char *spec = (const char *)-1;
        if (spec == (const char *)-1)
            spec = getenv("RECOMP_GPU_DUMP_RT");
        if (spec && s_flips % 120 == 0) {
            const char *colon = strrchr(spec, ':');
            const char *q = colon ? colon + 1 : NULL;
            while (q && *q) {
                char *end;
                uint32_t want = (uint32_t)strtoul(q, &end, 16) & 0x0FFFFFFFu;
                ColorSurf *rt = NULL;
                for (i = 0; i < MAX_SURF; i++)
                    if (s_color[i].tex && (s_color[i].va & 0x0FFFFFFFu) == want)
                        rt = &s_color[i];
                if (rt) {
                    D3D11_TEXTURE2D_DESC sd;
                    ID3D11Texture2D *stg = NULL;
                    D3D11_MAPPED_SUBRESOURCE mm;
                    memset(&sd, 0, sizeof sd);
                    sd.Width = rt->w; sd.Height = rt->h; sd.MipLevels = 1; sd.ArraySize = 1;
                    sd.Format = DXGI_FORMAT_B8G8R8A8_UNORM; sd.SampleDesc.Count = 1;
                    sd.Usage = D3D11_USAGE_STAGING; sd.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
                    if (SUCCEEDED(ID3D11Device_CreateTexture2D(s_dev, &sd, NULL, &stg))) {
                        ID3D11DeviceContext_CopyResource(s_ctx, (ID3D11Resource *)stg, (ID3D11Resource *)rt->tex);
                        if (SUCCEEDED(ID3D11DeviceContext_Map(s_ctx, (ID3D11Resource *)stg, 0, D3D11_MAP_READ, 0, &mm))) {
                            uint32_t *px = (uint32_t *)malloc((size_t)rt->w * 2 * rt->h * 4);
                            if (px) {
                                char path[512];
                                for (y = 0; y < rt->h; y++)
                                    for (x = 0; x < rt->w; x++) {
                                        uint32_t v = ((const uint32_t *)((const uint8_t *)mm.pData + (size_t)y * mm.RowPitch))[x];
                                        px[(size_t)y * rt->w * 2 + x] = v | 0xFF000000u;
                                        px[(size_t)y * rt->w * 2 + rt->w + x] = 0xFF000000u | (v >> 24) * 0x010101u;
                                    }
                                snprintf(path, sizeof path, "%.*s%08X_%05u.bmp", (int)(colon - spec), spec,
                                         rt->va, s_flips);
                                write_bmp(path, px, rt->w * 2, rt->h);
                                free(px);
                            }
                            ID3D11DeviceContext_Unmap(s_ctx, (ID3D11Resource *)stg, 0);
                        }
                        ID3D11Texture2D_Release(stg);
                    }
                }
                q = (*end == ',') ? end + 1 : NULL;
            }
        }
    }
    {
        /* RECOMP_GPU_DUMP_DEPTH=<prefix>:<va> (diagnostic): every 120 flips,
         * that depth surface as greyscale (stretched between its nearest and
         * farthest value, the far clear left white). */
        static const char *spec = (const char *)-1;
        if (spec == (const char *)-1)
            spec = getenv("RECOMP_GPU_DUMP_DEPTH");
        if (spec && s_flips % 120 == 0) {
            const char *colon = strrchr(spec, ':');
            uint32_t want = colon ? (uint32_t)strtoul(colon + 1, NULL, 16) & 0x0FFFFFFFu : 0;
            DepthSurf *ds = NULL;
            for (i = 0; i < MAX_SURF; i++)
                if (s_depth[i].tex && (s_depth[i].va & 0x0FFFFFFFu) == want)
                    ds = &s_depth[i];
            if (ds) {
                D3D11_TEXTURE2D_DESC sd;
                ID3D11Texture2D *stg = NULL;
                D3D11_MAPPED_SUBRESOURCE mm;
                memset(&sd, 0, sizeof sd);
                sd.Width = ds->w; sd.Height = ds->h; sd.MipLevels = 1; sd.ArraySize = 1;
                sd.Format = DXGI_FORMAT_R24G8_TYPELESS; sd.SampleDesc.Count = 1;
                sd.Usage = D3D11_USAGE_STAGING; sd.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
                if (SUCCEEDED(ID3D11Device_CreateTexture2D(s_dev, &sd, NULL, &stg))) {
                    ID3D11DeviceContext_CopyResource(s_ctx, (ID3D11Resource *)stg, (ID3D11Resource *)ds->tex);
                    if (SUCCEEDED(ID3D11DeviceContext_Map(s_ctx, (ID3D11Resource *)stg, 0, D3D11_MAP_READ, 0, &mm))) {
                        uint32_t *px = (uint32_t *)malloc((size_t)ds->w * ds->h * 4);
                        uint32_t lo = 0xFFFFFFu, hi = 0, zz;
                        for (y = 0; y < ds->h; y++)
                            for (x = 0; x < ds->w; x++) {
                                zz = ((const uint32_t *)((const uint8_t *)mm.pData + (size_t)y * mm.RowPitch))[x] & 0xFFFFFFu;
                                if (zz != 0xFFFFFFu) { if (zz < lo) lo = zz; if (zz > hi) hi = zz; }
                            }
                        if (px) {
                            char path[512];
                            for (y = 0; y < ds->h; y++)
                                for (x = 0; x < ds->w; x++) {
                                    uint32_t g;
                                    zz = ((const uint32_t *)((const uint8_t *)mm.pData + (size_t)y * mm.RowPitch))[x] & 0xFFFFFFu;
                                    g = (zz == 0xFFFFFFu || hi <= lo) ? 255u
                                      : (uint32_t)(((uint64_t)(zz - lo) * 200u) / (hi - lo));
                                    px[(size_t)y * ds->w + x] = 0xFF000000u | g * 0x010101u;
                                }
                            snprintf(path, sizeof path, "%.*s%08X_%05u_depth.bmp", (int)(colon - spec), spec,
                                     ds->va, s_flips);
                            write_bmp(path, px, ds->w, ds->h);
                            free(px);
                        }
                        fprintf(stderr, "[GPU] depth dump %08X %ux%u: nearest %06X farthest %06X\n",
                                ds->va, ds->w, ds->h, lo, hi);
                        ID3D11DeviceContext_Unmap(s_ctx, (ID3D11Resource *)stg, 0);
                    }
                    ID3D11Texture2D_Release(stg);
                }
            }
        }
    }
    nv2a_backend_presented_surface(&va, &pitch, &x0, &y0, &w, &h, &bpp);
    for (i = 0; i < MAX_SURF; i++)
        if (s_color[i].tex && s_color[i].va == va)
            c = &s_color[i];
    if (!c || !w || !h)
        return;
    if (!s_ab)
        color_refresh_from_guest(c, "at the flip");
    if (x0 + w > c->w) w = c->w - x0;
    if (y0 + h > c->h) h = c->h - y0;

    memset(&td, 0, sizeof td);
    td.Width = w; td.Height = h; td.MipLevels = 1; td.ArraySize = 1;
    td.Format = DXGI_FORMAT_B8G8R8A8_UNORM;
    td.SampleDesc.Count = 1;
    td.Usage = D3D11_USAGE_STAGING;
    td.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
    if (FAILED(ID3D11Device_CreateTexture2D(s_dev, &td, NULL, &staging)))
        return;
    box.left = x0; box.top = y0; box.front = 0;
    box.right = x0 + w; box.bottom = y0 + h; box.back = 1;
    ID3D11DeviceContext_CopySubresourceRegion(s_ctx, (ID3D11Resource *)staging, 0, 0, 0, 0,
                                              (ID3D11Resource *)c->tex, 0, &box);
    if (FAILED(ID3D11DeviceContext_Map(s_ctx, (ID3D11Resource *)staging, 0,
                                       D3D11_MAP_READ, 0, &m))) {
        ID3D11Texture2D_Release(staging);
        return;
    }
    if (!s_ab) {
        /* Three ways: a pixel the CPU changed since the copy was taken keeps
         * the CPU's value (it is newer than every draw executed so far --
         * Bink blits the next movie frame while this one is read back, and
         * writing the GPU's clear over it lost whole movie frames: black
         * flashes); every other pixel gets the GPU's. The copy records what
         * was written, so a CPU write landing after this still looks new. */
        uint32_t cx0 = w, cx1 = 0, cy0 = h, cy1 = 0;
        for (y = 0; y < h; y++) {
            uint32_t *g = (uint32_t *)guest(va + (y0 + y) * pitch + x0 * 4);
            const uint32_t *t = (const uint32_t *)((const uint8_t *)m.pData + (size_t)y * m.RowPitch);
            uint32_t *sn = (c->snap && !cpuwrite_off()) ? (uint32_t *)(c->snap + (size_t)(y0 + y) * c->pitch + x0 * 4)
                                   : NULL;
            if (!sn) {
                memcpy(g, t, (size_t)w * 4);
                continue;
            }
            for (x = 0; x < w; x++) {
                uint32_t gv = g[x];
                if (gv == sn[x]) {
                    g[x] = t[x];
                    sn[x] = t[x];
                } else {                  /* the CPU's, newer */
                    sn[x] = gv;
                    if (x < cx0) cx0 = x;
                    if (x + 1 > cx1) cx1 = x + 1;
                    if (y < cy0) cy0 = y;
                    cy1 = y + 1;
                }
            }
        }
        if (cx0 < cx1 && c->snap) {       /* and into the texture */
            D3D11_BOX cb;
            cb.left = x0 + cx0; cb.right = x0 + cx1; cb.top = y0 + cy0; cb.bottom = y0 + cy1;
            cb.front = 0; cb.back = 1;
            ID3D11DeviceContext_UpdateSubresource(s_ctx, (ID3D11Resource *)c->tex, 0, &cb,
                                                  c->snap + (size_t)cb.top * c->pitch + cb.left * 4,
                                                  c->pitch, 0);
            c->cpu_flip = s_flips ? s_flips : 1;
            {
                static int log = -1;
                if (log < 0) log = getenv("RECOMP_GPU_CPUWRITE_LOG") != NULL;
                if (log)
                    fprintf(stderr, "[CPUW] flip %u surface %08X: CPU wrote %u,%u-%u,%u"
                            " (during write-back)\n", s_flips, c->va,
                            cb.left, cb.top, cb.right, cb.bottom);
            }
        }
        color_hashes(c);
    } else {
        /* Software drew the same frame into guest memory: compare RGB. */
        static const char *dump = (const char *)-1;
        static unsigned every;
        uint64_t sum = 0;
        uint32_t bad = 0, worst = 0;
        int want_dump;
        if (dump == (const char *)-1) {
            const char *e = getenv("RECOMP_AB_EVERY");
            dump = getenv("RECOMP_AB_DUMP");
            every = e ? (unsigned)atoi(e) : 60;
            if (!every) every = 60;
        }
        want_dump = dump && s_flips % every == 0;
        {
            uint32_t *gpu = want_dump ? (uint32_t *)malloc((size_t)w * h * 4) : NULL;
            uint32_t *sw = want_dump ? (uint32_t *)malloc((size_t)w * h * 4) : NULL;
            uint32_t *df = want_dump ? (uint32_t *)malloc((size_t)w * h * 4) : NULL;
            for (y = 0; y < h; y++) {
                const uint32_t *g = (const uint32_t *)((const uint8_t *)m.pData + (size_t)y * m.RowPitch);
                const uint32_t *r = (const uint32_t *)guest(va + (y0 + y) * pitch + x0 * 4);
                for (x = 0; x < w; x++) {
                    uint32_t a = g[x], bsw = r[x], dmax = 0, k;
                    for (k = 0; k < 24; k += 8) {
                        int dd = (int)((a >> k) & 0xFF) - (int)((bsw >> k) & 0xFF);
                        uint32_t ad = (uint32_t)(dd < 0 ? -dd : dd);
                        if (ad > dmax) dmax = ad;
                    }
                    sum += dmax;
                    if (dmax > 16) bad++;
                    if (dmax > worst) worst = dmax;
                    if (gpu) {
                        size_t o = (size_t)y * w + x;
                        uint32_t v = dmax * 4 > 255 ? 255 : dmax * 4;
                        gpu[o] = a | 0xFF000000u;
                        sw[o] = bsw | 0xFF000000u;
                        df[o] = 0xFF000000u | (v << 16) | (v << 8) | v;
                    }
                }
            }
            fprintf(stderr, "[AB] flip %u surface %08X %ux%u: mean diff %.2f, %.2f%% of"
                    " pixels off by more than 16, worst %u\n", s_flips, va, w, h,
                    (double)sum / ((double)w * h), 100.0 * bad / ((double)w * h), worst);
            if (gpu && sw && df) {
                char path[512];
                snprintf(path, sizeof path, "%s%05u_gpu.bmp", dump, s_flips);
                write_bmp(path, gpu, w, h);
                snprintf(path, sizeof path, "%s%05u_sw.bmp", dump, s_flips);
                write_bmp(path, sw, w, h);
                snprintf(path, sizeof path, "%s%05u_diff.bmp", dump, s_flips);
                write_bmp(path, df, w, h);
            }
            free(gpu); free(sw); free(df);
        }
    }
    ID3D11DeviceContext_Unmap(s_ctx, (ID3D11Resource *)staging, 0);
    ID3D11Texture2D_Release(staging);
}

/* ---- visibility tests (phase 6) ------------------------------------------ */

/* NV2A counts depth-passing pixels between CLEAR_REPORT_VALUE and GET_REPORT
 * while SET_ZPASS_PIXEL_COUNT_ENABLE is on; here each enabled stretch is one
 * D3D11 occlusion query, a report sums the stretches since the clear, and
 * the answer goes into the guest slot when the GPU has it. */
#define MAX_QUERIES 4096
#define MAX_PER_REPORT 8
static ID3D11Query *s_qfree[MAX_QUERIES];
static int s_nqfree;
static ID3D11Query *s_qactive;                    /* the stretch being counted */
static ID3D11Query *s_qgroup[MAX_PER_REPORT];     /* stretches since the clear */
static int s_nqgroup;
static struct { uint32_t at; int n; ID3D11Query *q[MAX_PER_REPORT]; } s_qpend[MAX_QUERIES];
static int s_qhead, s_qtail;                      /* ring of reports awaiting answers */
static uint32_t s_qstamp;

static ID3D11Query *query_get(void)
{
    D3D11_QUERY_DESC qd;
    ID3D11Query *q = NULL;
    if (s_nqfree)
        return s_qfree[--s_nqfree];
    qd.Query = D3D11_QUERY_OCCLUSION;
    qd.MiscFlags = 0;
    ID3D11Device_CreateQuery(s_dev, &qd, &q);
    return q;
}

static void query_put(ID3D11Query *q)
{
    if (!q)
        return;
    if (s_nqfree < MAX_QUERIES)
        s_qfree[s_nqfree++] = q;
    else
        ID3D11Query_Release(q);
}

static void query_stop(void)
{
    if (!s_qactive)
        return;
    ID3D11DeviceContext_End(s_ctx, (ID3D11Asynchronous *)s_qactive);
    if (s_nqgroup < MAX_PER_REPORT)
        s_qgroup[s_nqgroup++] = s_qactive;
    else
        query_put(s_qactive);                     /* too many stretches: drop one */
    s_qactive = NULL;
}

static void query_start(void)
{
    if (s_qactive || !(s_qactive = query_get()))
        return;
    ID3D11DeviceContext_Begin(s_ctx, (ID3D11Asynchronous *)s_qactive);
}

/* Fill every slot whose answers have arrived, oldest first; stop at the first
 * that has not (the GPU answers in order). `wait`: flush and keep asking. */
static void query_poll(int wait)
{
    while (s_qhead != s_qtail) {
        int i, ready = 1;
        uint64_t total = 0;
        for (i = 0; i < s_qpend[s_qhead].n; i++) {
            UINT64 n = 0;
            HRESULT hr = ID3D11DeviceContext_GetData(s_ctx, (ID3D11Asynchronous *)s_qpend[s_qhead].q[i],
                                                     &n, sizeof n,
                                                     wait ? 0 : D3D11_ASYNC_GETDATA_DONOTFLUSH);
            if (hr != S_OK) { ready = 0; break; }
            total += n;
        }
        if (!ready) {
            if (!wait)
                return;
            continue;                                 /* flushed: ask again */
        }
        {
            uint8_t *slot = guest(s_qpend[s_qhead].at);
            uint64_t stamp = (uint64_t)++s_qstamp * 1000u;
            uint32_t count = total > 0xFFFFFFFFu ? 0xFFFFFFFFu : (uint32_t)total, done = 0;
            memcpy(slot, &stamp, 8);
            memcpy(slot + 8, &count, 4);
            memcpy(slot + 12, &done, 4);              /* last: the "done" word */
        }
        for (i = 0; i < s_qpend[s_qhead].n; i++)
            query_put(s_qpend[s_qhead].q[i]);
        s_qhead = (s_qhead + 1) % MAX_QUERIES;
    }
}

static void be_query(uint32_t op, uint32_t arg)
{
    int i;
    if (!device_init())
        return;
    switch (op) {
    case NV2A_QUERY_CLEAR: {
        int was = s_qactive != NULL;
        query_stop();
        for (i = 0; i < s_nqgroup; i++)
            query_put(s_qgroup[i]);
        s_nqgroup = 0;
        if (was)
            query_start();
        break;
    }
    case NV2A_QUERY_ENABLE:
        if (arg) query_start(); else query_stop();
        break;
    case NV2A_QUERY_REPORT: {
        int was = s_qactive != NULL, next = (s_qtail + 1) % MAX_QUERIES;
        query_stop();
        if (next == s_qhead)
            query_poll(1);                            /* ring full: wait for the oldest */
        s_qpend[s_qtail].at = arg;
        s_qpend[s_qtail].n = s_nqgroup;
        for (i = 0; i < s_nqgroup; i++)
            s_qpend[s_qtail].q[i] = s_qgroup[i];
        s_nqgroup = 0;
        s_qtail = next;
        if (was)
            query_start();
        break;
    }
    default:
        break;
    }
    query_poll(0);
}

static void be_flip(void)
{
    if (s_dev)
        query_poll(0);
}

static const Nv2aBackend k_backend = { be_clear, be_draw, be_flip, be_draw_program, be_query };

/* RECOMP_GPU=1 (or ab): register this back end. Call before the title starts
 * submitting work. */
int nv2a_d3d11_register(void)
{
    const char *e = getenv("RECOMP_GPU");
    if (!e || !e[0] || e[0] == '0')
        return 0;
    s_ab = (e[0] == 'a' || e[0] == 'A');
    nv2a_backend_set_ab(s_ab);
    nv2a_backend_register_with_present_sync(&k_backend, be_present_sync);
    fprintf(stderr, "[GPU] RECOMP_GPU=%s: D3D11 back end registered\n", e);
    return 1;
}
#else
int nv2a_d3d11_register(void) { return 0; }
#endif
