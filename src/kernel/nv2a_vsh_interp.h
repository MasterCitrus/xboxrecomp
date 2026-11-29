/**
 * NV2A vertex program interpreter, for the software pushbuffer executor.
 *
 * The executor (nv2a_pb_exec.c) could only draw vertices that arrive already
 * in screen space. A title running vertex programs -- every 3D scene on the
 * Xbox -- sends model-space positions and lets the GPU transform them, so
 * those batches were counted and skipped. This runs the uploaded program on
 * the CPU, one vertex at a time, and hands back the outputs the rasteriser
 * needs.
 *
 * Programs and constants arrive through the pushbuffer exactly as the GPU
 * would take them (SET_TRANSFORM_PROGRAM_LOAD / _PROGRAM, _CONSTANT_LOAD /
 * _CONSTANT), so the executor forwards those methods here and nothing about
 * a title's D3D state has to be known.
 *
 * Instruction encoding: the field table at the top of nv2a_vsh_interp.c.
 * Portable C; no
 * graphics API.
 */
#ifndef XBOXRECOMP_NV2A_VSH_INTERP_H
#define XBOXRECOMP_NV2A_VSH_INTERP_H

#include <stdint.h>

#define NV2A_VSH_SLOTS      136     /* program memory, 128-bit instructions */
#define NV2A_VSH_CONSTANTS  192     /* c[0..191]; D3D's c0 is c[96]          */
#define NV2A_VSH_INPUTS     16      /* v0..v15                                */

/* What one vertex comes out as. Position is whatever the program wrote to
 * oPos: on Xbox D3D that is already screen space -- x, y in pixels, z in the
 * depth buffer's range -- because the runtime appends the viewport transform
 * and the divide by w to every shader, with w left as the clip-space w. */
typedef struct {
    float pos[4];
    float d0[4], d1[4];
    float fog[4];
    float tex[4][4];
} Nv2aVshOutput;

void nv2a_vsh_set_load_slot(uint32_t slot);           /* _PROGRAM_LOAD      */
void nv2a_vsh_program_word(uint32_t word);            /* _PROGRAM(i)        */
void nv2a_vsh_set_start_slot(uint32_t slot);          /* _PROGRAM_START     */
void nv2a_vsh_set_constant_load(uint32_t index);      /* _CONSTANT_LOAD     */
void nv2a_vsh_constant_word(uint32_t word);           /* _CONSTANT(i)       */
void nv2a_vsh_set_cxt_write(uint32_t enable);         /* _CXT_WRITE_EN      */

/* Run the program from the start slot on one vertex. Inputs are the ten
 * attribute values as floats. Returns 0 if there is no program to run (no
 * FINAL flag within program memory), which the caller treats as "cannot
 * transform this batch" rather than drawing garbage. */
int  nv2a_vsh_run(const float in[NV2A_VSH_INPUTS][4], Nv2aVshOutput *out);

/* Direct access, for the self-test. */
void nv2a_vsh_set_constant(uint32_t index, const float v[4]);
const float *nv2a_vsh_constant(uint32_t index);   /* for traces */
uint32_t nv2a_vsh_program_hash(void);              /* for traces */
/* 1 when nv2a_vsh_run may be called from several threads at once for the
 * current program: the decoded interpreter, already decoded (call it once
 * first), and a program that cannot write constants. */
int nv2a_vsh_parallel_ok(void);

/* The current program as HLSL, for a GPU back end: writes into buf a
 *   void vsh_prog(float4 v[16], out float4 P, out float4 O[13])
 * that does what nv2a_vsh_run does (P is oPos, O[k] the output registers:
 * 3 d0, 4 d1, 5 fog, 9-12 texture coordinates; the colours unclamped) and
 * reads the constants from VC[192] (a cbuffer the caller declares). Returns
 * the length, or 0 when the program cannot run there (it writes constants)
 * or buf is too small. */
size_t nv2a_vsh_hlsl(char *buf, size_t cap);
/* All 192 constants, contiguous, and a counter bumped on every write. */
const float *nv2a_vsh_constants(void);
uint32_t nv2a_vsh_constant_revision(void);
void nv2a_vsh_dump_current(void);                  /* for traces */
/* One component of a constant, raw bits: the viewport methods write c[58]
 * (scale) and c[59] (offset) a word at a time rather than via _CONSTANT. */
void nv2a_vsh_constant_component(uint32_t index, uint32_t comp, uint32_t word);
void nv2a_vsh_set_instruction(uint32_t slot, const uint32_t words[4]);

#endif
