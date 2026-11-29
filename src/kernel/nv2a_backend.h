/*
 * NV2A render back-end interface.
 *
 * The pushbuffer executor (nv2a_pb_exec.c) decodes what a title asks the GPU
 * to do. By default it carries that out itself, on the CPU, into guest memory.
 * A game project can instead register a back end -- a D3D11 renderer, say --
 * and the executor hands it the work in already-decoded form:
 *
 *   surface state + clears, triangles (transformed to surface pixels, with
 *   per-vertex colour and texel-space UVs), the texture each batch samples,
 *   and the flip that ends a frame.
 *
 * Everything is called on the NV2A poll thread, one call at a time, so a back
 * end may create its window and device lazily on the first call and pump its
 * window messages from flip().
 *
 * Fixed-function, pre-transformed and vertex-program batches all arrive the
 * same way: the executor transforms fixed-function vertices itself, runs
 * vertex programs on the CPU (nv2a_vsh_interp.c) and clips at the near plane,
 * so a back end only ever sees surface pixels. Blend, depth, alpha, cull and
 * stencil state arrive in Nv2aRenderState.
 *
 * ponytail: register-combiner state and texture stages 1-3 are not passed on:
 * a back end sees stage 0 and the diffuse colour. Extend Nv2aBatch when that
 * matters rather than adding callbacks.
 */
#ifndef NV2A_BACKEND_H
#define NV2A_BACKEND_H

#include <stdint.h>
#include "nv2a_combiner.h"

/* The colour surface being drawn into, in real (anti-aliased) pixels.
 * aa_sx/aa_sy give the anti-aliasing factor, so width/aa_sx is the logical
 * size the title thinks it renders at (e.g. 640x480). */
typedef struct {
    uint32_t color_va;          /* guest address of pixel (0,0) */
    uint32_t width, height;     /* clip rectangle size, real pixels */
    uint32_t pitch;             /* bytes per row */
    uint32_t bytes_per_pixel;   /* 2 or 4 */
    uint32_t aa_sx, aa_sy;      /* 1 or 2 each */
} Nv2aSurface;

/* A texture as the title programmed it. uv in Nv2aVertex are in texels. */
typedef struct {
    uint32_t offset;            /* guest address of texel (0,0) */
    uint32_t width, height;
    uint32_t pitch;             /* linear formats only */
    uint32_t color;             /* NV097 colour-format code */
    uint32_t addr_u, addr_v;    /* NV097 wrap mode per axis (1 wrap, 3 clamp) */
    /* Mip levels stored after level 0 (the format word's MIPMAP_LEVELS; 1 for
     * a linear texture) and the raw SET_TEXTURE_FILTER word (MIN in bits
     * 16-23). A back end that ignores them samples level 0. */
    uint32_t levels, filter;
} Nv2aTexture;

typedef struct {
    float    x, y, z;           /* surface pixels; z as the title produced it */
    float    rhw;               /* 1/w, 1 for pre-transformed batches */
    uint32_t diffuse;           /* 0xAARRGGBB */
    float    u, v;              /* texels */
} Nv2aVertex;

/* Render state as the title set it, in NV2A's own (OpenGL) enum values:
 * blend factors GL_ZERO/GL_ONE/0x300..0x308/0x8001..0x8004, equations
 * GL_FUNC_ADD 0x8006 etc., compare functions GL_NEVER 0x200 .. GL_ALWAYS 0x207.
 * color_mask uses NV2A's bytes: A 0x01000000, R 0x00010000, G 0x100, B 0x1. */
typedef struct {
    uint32_t blend_enable, blend_src, blend_dst, blend_eq, blend_color;
    uint32_t alpha_test_enable, alpha_func, alpha_ref;   /* ref 0..255 */
    uint32_t depth_test_enable, depth_func, depth_write;
    uint32_t color_mask;
    uint32_t cull_enable, cull_face, front_face;
    uint32_t zeta_va;                                    /* 0: no depth surface */
    uint32_t zeta_pitch;                                 /* its bytes per row */
    float    depth_min, depth_max;                       /* SET_CLIP_MIN/MAX */
    /* SET_STENCIL_*: compare function as above; ops GL_KEEP 0x1E00, GL_ZERO 0,
     * GL_REPLACE 0x1E01, GL_INCR 0x1E02, GL_DECR 0x1E03, GL_INVERT 0x150A,
     * GL_INCR_WRAP 0x8507, GL_DECR_WRAP 0x8508. Reset values GL_ALWAYS, masks
     * 0xFF, GL_KEEP. A title can confine a pass to the pixels an earlier pass
     * marked (a full-screen quad that only marked pixels pass); a back end
     * that ignores these draws that pass over the whole surface. */
    uint32_t stencil_enable, stencil_func, stencil_ref, stencil_func_mask;
    uint32_t stencil_write_mask, stencil_fail, stencil_zfail, stencil_zpass;
    /* For clear(): the area CLEAR_SURFACE covers, in real pixels, x1/y1
     * exclusive -- CLEAR_RECT when the title set it, else the whole surface.
     * Brute Force letterboxes with depth-0 clear rects, so a back end that
     * clears everything breaks every depth test after. */
    uint32_t clear_x0, clear_y0, clear_x1, clear_y1;
    /* The depth surface's full scale: vertex z and the clear value are in
     * these units (16777215 for Z24S8, 65535 for Z16). */
    float depth_full;
    /* SET_POLY_OFFSET_FILL_ENABLE and its factor/units: depth + factor * max
     * depth slope + units, in depth units (the GL rule). */
    uint32_t poly_offset_enable;
    float    poly_offset_factor, poly_offset_units;
} Nv2aRenderState;

/* Everything a vertex program (or the fixed-function path) produced, after
 * near-plane clipping: pos is x, y in surface pixels, z in depth units and the
 * clip-space w; the rest as the program wrote them (tex[i] is s, t, r, q),
 * except fog[3], which holds the fixed-function fog factor for the vertex
 * (0 fogged .. 1 clear, 1 with fog off): what the combiners read as fog.a. */
typedef struct {
    float pos[4];
    float d0[4], d1[4];
    float fog[4];
    float tex[4][4];
} Nv2aVertexFull;

/* One texture stage: the texture, how the stage reads it (SET_SHADER_STAGE_
 * PROGRAM's 5-bit mode: 0 none, 1 2D, 2 3D, 3 cube map, 4 pass-through, 5 clip
 * plane, 6+ the dependent modes), and the rest of its state. Coordinates are
 * normalised for swizzled and DXT formats and in texels for linear ones
 * (nv2a_backend_stage_normalised). */
typedef struct {
    Nv2aTexture tex;
    uint32_t mode;
    uint32_t palette;               /* guest address of the CLUT (I8) */
    uint32_t border;                /* BORDER colour, ARGB */
    int      border_color;          /* BORDER reads `border` */
    int      cube;                  /* six faces */
    int      valid;                 /* a texture is bound and usable */
} Nv2aStage;

/* One vertex attribute of a program batch, as the vertex program reads it:
 * `data` points at the element of index `first` (host memory: guest memory or
 * the inline payload), `bytes` covers up to the last index used. NV097 data
 * type (0 D3DCOLOR, 1 short normalised, 2 float, 4 ubyte normalised, 5 short,
 * 6 packed 11:11:10). data NULL: every vertex reads `value` (the attribute's
 * current value, or 0,0,0,1 for an array that cannot be read). */
typedef struct {
    const uint8_t *data;
    uint32_t bytes, stride, type, size, first;
    float    value[4];
} Nv2aAttr;

/* A batch whose vertex program a back end may run itself (draw_program):
 * the program as HLSL (nv2a_vsh_hlsl), keyed by hash; the 192 constants and
 * their revision; the attributes; a triangle list of vertex indices; and what
 * the executor does to each program output before drawing (anti-aliasing
 * scale, near plane at z >= clip_min * w and w >= clip_w, fog unit). */
typedef struct {
    const char *hlsl;
    uint32_t hash;
    const float *constants;
    uint32_t const_rev;
    Nv2aAttr attrs[16];
    const uint32_t *indices;
    uint32_t index_count;
    float aa_sx, aa_sy, clip_min, clip_w;
    uint32_t fog_enable, fog_mode;
    float fog_param[2];
} Nv2aProgramDraw;

typedef struct {
    const Nv2aVertex  *vertices;    /* triangle list: count is a multiple of 3 */
    uint32_t           count;
    const Nv2aTexture *texture;     /* NULL: untextured */
    const Nv2aRenderState *state;
    /* Batches from the vertex-program and fixed-function paths also carry
     * every output (count of them, same triangles as `vertices`) and all four
     * texture stages; NULL / unused for the screen-space path. */
    const Nv2aVertexFull *full;
    Nv2aStage stages[4];
    /* Pixel state for `full` batches. use_rc: the register combiners shade
     * (otherwise stage 0 times the diffuse colour, the fixed path, sampled
     * only if fixed_textured). fog_color: SET_FOG_COLOR as the title wrote
     * it (R in bits 0-7). clip_plane_mode: SET_TEXTURE_CLIP_PLANE_MODE, for
     * stage mode 5. */
    Nv2aCombiner rc;
    int      use_rc, fixed_textured;
    uint32_t fog_color, clip_plane_mode;
    /* SET_SHADOW_COMPARE_FUNC (0x1E6C): how a stage reading a depth-format
     * texture compares its r/q with the stored depth. */
    uint32_t shadow_func;
    /* draw_program batches: the program and raw vertices instead of
     * `vertices`/`full` (count 0). */
    const Nv2aProgramDraw *prog;
} Nv2aBatch;

typedef struct {
    /* flags: CLEAR_SURFACE bits (Z 0x1, stencil 0x2, colour 0xF0).
     * zstencil: SET_ZSTENCIL_CLEAR_VALUE (depth in the top 24 bits for Z24S8). */
    void (*clear)(const Nv2aSurface *s, const Nv2aRenderState *rs,
                  uint32_t flags, uint32_t argb, uint32_t zstencil);
    void (*draw)(const Nv2aSurface *s, const Nv2aBatch *b);
    void (*flip)(void);
    /* Optional: run the batch's vertex program on the back end (b->prog).
     * Return 0 to decline, and the executor transforms it on the CPU and
     * calls draw() as before. */
    int (*draw_program)(const Nv2aSurface *s, const Nv2aBatch *b);
    /* Optional: the visibility-test methods, so the back end counts the
     * pixels it draws. op NV2A_QUERY_CLEAR (CLEAR_REPORT_VALUE), _ENABLE
     * (SET_ZPASS_PIXEL_COUNT_ENABLE, arg 0/1), _REPORT (GET_REPORT, arg the
     * guest address of the 16-byte slot). With it the executor leaves the
     * slot to the back end, which writes timestamp, count and 0 ("done")
     * there once the GPU has the answer. */
    void (*query)(uint32_t op, uint32_t arg);
} Nv2aBackend;

enum { NV2A_QUERY_CLEAR = 0, NV2A_QUERY_ENABLE = 1, NV2A_QUERY_REPORT = 2 };

/* Register (or, with NULL, remove) the back end. Call before the title starts
 * submitting work; the executor must also be enabled (RECOMP_PB_EXEC). */
void nv2a_backend_register(const Nv2aBackend *backend);

/* Register a back end that must synchronize a surface into guest memory
 * before the flip's window snapshot or framebuffer dump. present_sync runs
 * synchronously on the executor thread and must complete pending GPU work and
 * readback before returning; it must not present a window. flip still runs
 * after the snapshot and dump. A NULL present_sync disables synchronization;
 * a NULL backend removes both registrations. A later nv2a_backend_register
 * call replaces both registrations. */
void nv2a_backend_register_with_present_sync(const Nv2aBackend *backend,
                                             void (*present_sync)(void));

/* RECOMP_GPU=ab: the executor keeps rasterising in software into guest
 * memory and hands the back end the same work, so the two pictures of one
 * frame can be compared (the back end must then leave guest memory alone). */
void nv2a_backend_set_ab(int on);
int  nv2a_backend_ab(void);

/* The surface the frame being flipped was drawn into (guest address, pitch,
 * the drawn area and bytes per pixel): what present_sync must write back. */
void nv2a_backend_presented_surface(uint32_t *va, uint32_t *pitch, uint32_t *x,
                                    uint32_t *y, uint32_t *w, uint32_t *h,
                                    uint32_t *bpp);

/* Decode one face (0 unless cube) of a stage's level 0 to 0xAARRGGBB,
 * row-major, width*height entries, palettes and every sampled format
 * included. Returns 0 if the format is not supported. */
int nv2a_backend_decode_stage(const Nv2aStage *stage, uint32_t face, uint32_t *argb_out);
/* Bytes of guest memory the stage's texture occupies (all faces and levels):
 * what to hash to notice the title rewriting it. */
uint32_t nv2a_backend_stage_bytes(const Nv2aStage *stage);
/* 1 if the stage's coordinates are normalised (swizzled, DXT), 0 if texels. */
int nv2a_backend_stage_normalised(const Nv2aStage *stage);

/* Decode a whole texture to 0xAARRGGBB, row-major, width*height entries.
 * Handles every format the executor can sample (swizzled, linear, DXT).
 * Returns 0 if the format is not supported. */
int nv2a_backend_decode_texture(const Nv2aTexture *tex, uint32_t *argb_out);

/* Where BACK_END_WRITE_SEMAPHORE_RELEASE (0x1D70) values land: the guest VA
 * of the semaphore the title reads GPU progress from (for XDK D3D, the
 * pointer at device+0x30). The executor writes each release there once it
 * has executed everything before it -- which is
 * what lets D3D's fence waits and ring-space checks see real progress.
 *
 * ponytail: the title supplies the address instead of the executor resolving
 * the semaphore context DMA object through RAMIN. */
void nv2a_pb_set_semaphore_target(uint32_t guest_va);

#endif /* NV2A_BACKEND_H */
