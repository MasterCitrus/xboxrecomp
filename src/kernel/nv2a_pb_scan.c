/*
 * Read-only survey of the pushbuffer a title submits.
 *
 * The title builds NV2A commands in guest RAM and advances DMA_PUT; nothing
 * here executes them, so the framebuffer stays black however far the game
 * gets. Before any of that can be made to draw, the question is what it
 * actually asks for -- which methods, on which object classes, how many of
 * them -- because that is the difference between "the existing PGRAPH
 * translator nearly covers this" and "this needs a real one".
 *
 * Purely a reader: it walks the buffer and counts, and never writes to guest
 * memory or to the GPU state. Enabled with RECOMP_PB_SCAN.
 *
 * Pushbuffer encoding (NV20/NV2A), one dword per command header:
 *   (w & 0xE0030003) == 0x00000000  increasing methods
 *   (w & 0xE0030003) == 0x40000000  non-increasing (same method, count params)
 *   (w & 0x00000003) == 0x00000001  jump
 *   (w & 0x00000003) == 0x00000002  call
 *   (w & 0xFFFF0003) == 0x00020000  return
 * For a method header: count = (w >> 18) & 0x7FF, subchannel = (w >> 13) & 7,
 * method = w & 0x1FFC.
 */
#include <stdio.h>
#include <stdint.h>
#include <stddef.h>   /* ptrdiff_t */
#include <stdlib.h>
#include <string.h>

extern ptrdiff_t xbox_GetMemoryOffset(void);

#define PB_MAX_METHODS 4096

static struct { uint32_t method, subch, count; } s_seen[PB_MAX_METHODS];
static int s_seen_count;

/* Parse health. An inventory is only worth reading if the walk stayed in step
 * with the command stream: a decoder that desynchronises produces plausible
 * looking method numbers out of parameter data, and the counts then describe
 * nothing. Unrecognised words are the tell. */
static uint32_t s_tot_words, s_tot_unknown, s_tot_jumps, s_tot_segments;
static uint32_t s_tot_calls;
static uint32_t s_tot_traps, s_tot_call_jumpouts, s_tot_call_returns;
/* Walker totals for RECOMP_FRAME_SUMMARY's per-frame deltas. */
void nv2a_pb_scan_stats(uint32_t out[7])
{
    out[0] = s_tot_words; out[1] = s_tot_unknown; out[2] = s_tot_jumps;
    out[3] = s_tot_calls; out[4] = s_tot_traps; out[5] = s_tot_call_jumpouts;
    out[6] = s_tot_call_returns;
}

/* Executing is opt-in separately from surveying: a survey is read-only, while
 * the executor writes to guest memory. */
extern void nv2a_pb_exec_method(uint32_t subch, uint32_t method, uint32_t param);
extern int nv2a_pb_exec_constant_word(uint32_t method, uint32_t param);
extern void nv2a_pb_exec_report(void);

/* One word to the executor. SET_TRANSFORM_CONSTANT words, the bulk of a
 * skinning title's stream, take the executor's short path (see
 * nv2a_pb_exec_constant_word). */
static void exec_word(uint32_t subch, uint32_t method, uint32_t param)
{
    if (subch == 0 && method >= 0x0B80u && method < 0x0C00u
            && nv2a_pb_exec_constant_word(method, param))
        return;
    nv2a_pb_exec_method(subch, method, param);
}
static int s_exec_enabled = -1;
static int s_scan_enabled = -1;

/* Clears the NV2A request bits (xbox_memory_layout.c); called every 256
 * words while executing, so kickoffs are answered mid-walk. */
extern void xbox_Nv2aAckBusyBits(void);
static uint32_t s_ack_tick;

/* Either switch, read once. The answer "not set" has to be cached as well as
 * "set": this runs on every pass of the NV2A poll loop, and on the default
 * path -- neither switch set -- a cache that only remembered "set" called
 * getenv on every pass, which walks the whole environment. */
static int pb_walk_enabled(void)
{
    if (s_exec_enabled < 0)
        s_exec_enabled = getenv("RECOMP_PB_EXEC") != NULL;
    if (s_scan_enabled < 0)
        s_scan_enabled = getenv("RECOMP_PB_SCAN") != NULL;
    return s_exec_enabled || s_scan_enabled;
}

/* Slot + 1 of each (subchannel, method) in s_seen. note() runs for every
 * pushbuffer word, so a linear search here was the executor's largest cost
 * (about 40% of its thread in X-Men Legends' levels). */
static uint16_t s_seen_slot[8][0x2000 / 4];

static void note(uint32_t subch, uint32_t method)
{
    uint16_t *slot = &s_seen_slot[subch & 7][(method & 0x1FFC) / 4];

    if (*slot) {
        s_seen[*slot - 1].count++;
        return;
    }
    if (s_seen_count >= PB_MAX_METHODS) {
        /* Silently dropping past the cap is how a truncated inventory reads as
         * "the title never does that" -- exactly the wrong conclusion when the
         * inventory is being used to decide what to implement. */
        static int warned;
        if (!warned) {
            warned = 1;
            fprintf(stderr, "[PB] method table full at %d -- inventory is"
                            " truncated\n", PB_MAX_METHODS);
        }
    }
    if (s_seen_count < PB_MAX_METHODS) {
        s_seen[s_seen_count].method = method;
        s_seen[s_seen_count].subch  = subch;
        s_seen[s_seen_count].count  = 1;
        s_seen_count++;
        *slot = (uint16_t)s_seen_count;
    }
}

/* NV097 (Kelvin 3D class) methods worth naming. The point of the survey is to
 * decide what a translator has to implement, and a bare method number does not
 * answer that -- "0x1818 x412" only means something once it reads
 * INLINE_ARRAY. Unnamed ones still get counted. */
static const struct { uint32_t m; const char *name; } NV097_NAMES[] = {
    { 0x0000, "SET_OBJECT" },
    { 0x0100, "NO_OPERATION" },
    { 0x0104, "SET_WARNING_ENABLE" },
    { 0x0130, "SET_FLIP_READ" },
    { 0x0200, "SET_SURFACE_CLIP_HORIZONTAL" },
    { 0x0204, "SET_SURFACE_CLIP_VERTICAL" },
    { 0x0208, "SET_SURFACE_FORMAT" },
    { 0x020C, "SET_SURFACE_PITCH" },
    { 0x0210, "SET_SURFACE_COLOR_OFFSET" },
    { 0x0214, "SET_SURFACE_ZETA_OFFSET" },
    { 0x0300, "SET_ALPHA_TEST_ENABLE" },
    { 0x0304, "SET_BLEND_ENABLE" },
    { 0x030C, "SET_DEPTH_TEST_ENABLE" },
    { 0x0310, "SET_DITHER_ENABLE" },
    { 0x0314, "SET_LIGHTING_ENABLE" },
    { 0x033C, "SET_CULL_FACE_ENABLE" },
    { 0x0340, "SET_DEPTH_MASK" },
    { 0x0350, "SET_CLEAR_DEPTH_VALUE" },
    { 0x1D8C, "SET_CLEAR_DEPTH" },
    { 0x1D90, "SET_COLOR_CLEAR_VALUE" },
    { 0x1D94, "CLEAR_SURFACE" },
    { 0x1D6C, "SET_ZSTENCIL_CLEAR" },
    { 0x0B80, "SET_TRANSFORM_PROGRAM" },
    { 0x0B00, "SET_TRANSFORM_CONSTANT" },
    { 0x1720, "SET_VERTEX_DATA_ARRAY_OFFSET" },
    { 0x1760, "SET_VERTEX_DATA_ARRAY_FORMAT" },
    { 0x17FC, "SET_BEGIN_END" },
    { 0x1800, "ARRAY_ELEMENT16" },
    { 0x1808, "ARRAY_ELEMENT32" },
    { 0x1810, "DRAW_ARRAYS" },
    { 0x1818, "INLINE_ARRAY" },
    { 0x1B00, "SET_TEXTURE_OFFSET" },
    { 0x1B04, "SET_TEXTURE_FORMAT" },
    { 0x1B08, "SET_TEXTURE_ADDRESS" },
    { 0x1B0C, "SET_TEXTURE_CONTROL0" },
    { 0x1B14, "SET_TEXTURE_IMAGE_RECT" },
    { 0x0FD8, "SET_COMBINER_*" },
    { 0x0000, NULL },
};

static const char *nv097_name(uint32_t m)
{
    int i;
    for (i = 0; NV097_NAMES[i].name; i++)
        if (NV097_NAMES[i].m == m)
            return NV097_NAMES[i].name;
    return "";
}

void nv2a_pb_scan_report(void)
{
    int i;

    if (s_exec_enabled > 0) {
        nv2a_pb_exec_report();
        fprintf(stderr, "[PB] %u pushbuffer calls followed\n", s_tot_calls);
    }
    if (!s_seen_count || !getenv("RECOMP_PB_SCAN"))
        return;
    fprintf(stderr, "[PB] %u segments, %u words, %u jumps, %u calls,"
                    " %u unrecognised -- %d distinct (subchannel, method)"
                    " pairs\n",
            s_tot_segments, s_tot_words, s_tot_jumps, s_tot_calls,
            s_tot_unknown, s_seen_count);
    for (i = 0; i < s_seen_count; i++)
        fprintf(stderr, "  [PB]   subch %u  method 0x%04X  x%-6u %s\n",
                s_seen[i].subch, s_seen[i].method, s_seen[i].count,
                nv097_name(s_seen[i].method));
    fflush(stderr);
}

/* Walk the pushbuffer the way the GPU's DMA engine does, from our own read
 * position up to the title's DMA_PUT.
 *
 * This used to scan only the bytes between the previous PUT and this one,
 * stop at the first jump, skip subroutine calls, and skip the whole segment
 * whenever PUT wrapped back to the start of the ring. Each of those drops
 * commands: XDK D3D sends state and vertex-program uploads through CALLs into
 * pre-built pushbuffers, and every wrap lost a segment. What survived drew
 * with stale state -- untransformed meshes run through the pre-transformed
 * pass-through program, garbled text.
 *
 * So: keep a GET of our own (physical, like the register), follow JUMP and
 * CALL/RETURN (NV2A has one level of subroutine), and stop when GET reaches
 * PUT. Addresses are physical; the contiguous window at XBOX_CONTIG_BASE is
 * the physical view.
 *
 * ponytail: if the walk desynchronises (a run of words that decode as
 * nothing), GET snaps to PUT rather than wandering through guest RAM. */
#define PB_PHYS_MASK 0x0FFFFFFCu
#define PB_RAM_BYTES (64u * 1024u * 1024u)   /* XBOX_CONTIG_SIZE */

/* A jump or call outside RAM means the walk is reading data as commands. */
/* The last command headers decoded, so a desync can be traced back to the
 * command that caused it. */
#define PB_HIST 8
static struct { uint32_t at, w; } s_hist[PB_HIST];
static unsigned s_hist_n;
/* The last jumps/calls/returns taken, and resyncs (w = 0xFFFFFFFF). */
static struct { uint32_t at, w, to; } s_flow[PB_HIST];
static unsigned s_flow_n;
static void pb_flow(uint32_t at, uint32_t w, uint32_t to)
{
    s_flow[s_flow_n % PB_HIST].at = at;
    s_flow[s_flow_n % PB_HIST].w = w;
    s_flow[s_flow_n % PB_HIST].to = to;
    s_flow_n++;
}

static int pb_bad_target(uint32_t w, uint32_t at, uint32_t target, uint32_t put)
{
    static unsigned total;
    unsigned k;
    if (target < PB_RAM_BYTES)
        return 0;
    if (++total <= 16 || total % 100 == 0) {
        fprintf(stderr, "  [PB] bad target #%u 0x%08X from word 0x%08X at 0x%08X"
                        " (PUT 0x%08X); resync\n", total, target, w, at, put);
        if (total <= 4)
            for (k = 0; k < PB_HIST && k < s_hist_n; k++) {
                unsigned i = (s_hist_n - 1 - k) % PB_HIST;
                fprintf(stderr, "  [PB]   earlier header 0x%08X at 0x%08X\n",
                        s_hist[i].w, s_hist[i].at);
            }
        if (total <= 4)
            for (k = 0; k < PB_HIST && k < s_flow_n; k++) {
                unsigned i = (s_flow_n - 1 - k) % PB_HIST;
                fprintf(stderr, "  [PB]   earlier flow 0x%08X at 0x%08X -> 0x%08X\n",
                        s_flow[i].w, s_flow[i].at, s_flow[i].to);
            }
    }
    return 1;
}
static uint32_t s_get = 0xFFFFFFFFu, s_ret;
static int      s_in_call;

/* A method whose parameters the walk has not all reached: the header said
 * `count` words and PUT came first. The DMA engine stalls at PUT and carries
 * on with the same method when PUT moves; reading the next word as a new
 * header instead would decode vertex data as commands. (D3D streams large
 * inline arrays across several kicks, so this is routine, not a desync.) */
static uint32_t s_pend_left, s_pend_i, s_pend_method, s_pend_subch;
static int      s_pend_noninc;

/* DMA_GET is the GPU's fetch pointer: nothing at or past it has been read, and
 * XDK D3D relies on exactly that. Its fence wait reads GET and, when the fence
 * is far enough on, patches a "wake me" software method into the pushbuffer at
 * the fence and sleeps on an event. If GET lagged the executor -- it used to
 * move only when the walk reached PUT -- D3D patched commands the executor had
 * already passed and slept for good. So under RECOMP_PB_EXEC the walk publishes
 * its position before every command (s_pub is the last value it wrote); a GET
 * that is not what it last wrote means the title moved it, and the walk
 * follows. */
extern volatile uint32_t *xbox_Nv2aRegPtr(uint32_t offset);
#define NV2A_USER_DMA_GET 0x800044u
static uint32_t s_pub = 0xFFFFFFFFu;

/* The title moved GET itself: XDK D3D resets the ring by writing DMA_PUT and
 * DMA_GET together (CDevice::KickOff's restart path). Walking on from the old
 * position would read whatever lies between as commands. */
void nv2a_pb_resync(uint32_t get_phys)
{
    if (!pb_walk_enabled())
        return;
    pb_flow(s_get, 0xFFFFFFFFu, get_phys & PB_PHYS_MASK);
    s_get = get_phys & PB_PHYS_MASK;
    s_in_call = 0;
    s_pend_left = 0;
    s_pub = s_get;
}

/* Feed the parameters of the method in progress to the survey and the
 * executor, up to PUT. */
static void pb_consume(const uint8_t *mem, uint32_t put, uint32_t *words)
{
    while (s_pend_left && s_get < PB_RAM_BYTES && s_get != put) {
        uint32_t m = s_pend_noninc ? s_pend_method : s_pend_method + s_pend_i * 4;
        uint32_t param = *(const uint32_t *)(mem + (0x80000000u | s_get));

        note(s_pend_subch, m);
        /* Same walk, two consumers: the survey counts, the executor
         * acts. Keeping them on one decode means they can never
         * disagree about what the stream said. */
        if (s_exec_enabled)
            exec_word(s_pend_subch, m, param);
        s_get = (s_get + 4) & PB_PHYS_MASK;
        s_pend_i++;
        s_pend_left--;
        (*words)++;
    }
}

void nv2a_pb_scan(uint32_t put_phys)
{
    const uint8_t *mem = (const uint8_t *)xbox_GetMemoryOffset();
    uint32_t put = put_phys & PB_PHYS_MASK;
    volatile uint32_t *get_reg = NULL;
    uint32_t words = 0, jumps = 0, unknown = 0;

    if (!pb_walk_enabled())
        return;
    if (s_get == 0xFFFFFFFFu) {               /* never resynced: start at PUT */
        s_get = put, s_pend_left = 0;
        return;
    }
    if (s_exec_enabled)
        get_reg = xbox_Nv2aRegPtr(NV2A_USER_DMA_GET);

    pb_consume(mem, put, &words);             /* the method PUT stalled inside */

    while (s_get != put) {
        uint32_t at, target;
        uint32_t w;

        if (get_reg) {
            uint32_t g = *get_reg;

            if (g != s_pub) {                 /* the title moved GET mid-walk */
                pb_flow(s_get, 0xFFFFFFFFu, g & PB_PHYS_MASK);
                s_get = g & PB_PHYS_MASK;
                s_in_call = 0;
                s_pend_left = 0;
                s_pub = s_get;
                continue;
            }
            *get_reg = s_get;
            s_pub = s_get;
        }
        at = s_get;

        /* Keep answering kickoffs while executing; see xbox_Nv2aAckBusyBits. */
        if (s_exec_enabled && (++s_ack_tick & 0xFFu) == 0)
            xbox_Nv2aAckBusyBits();

        if (s_get >= PB_RAM_BYTES) {
            s_get = put, s_pend_left = 0;
            break;
        }
        w = *(const uint32_t *)(mem + (0x80000000u | s_get));
        s_hist[s_hist_n % PB_HIST].at = at;
        s_hist[s_hist_n % PB_HIST].w = w;
        s_hist_n++;

        if (++words > 0x400000u || unknown > 64) {
            s_get = put, s_pend_left = 0;                      /* lost sync, or runaway */
            break;
        }
        s_get = (s_get + 4) & PB_PHYS_MASK;

        if ((w & 0xE0000003u) == 0x20000000u) {         /* old-style jump */
            target = w & 0x1FFFFFFCu;
            if (pb_bad_target(w, at, target, put)) { s_get = put, s_pend_left = 0; break; }
            pb_flow(at, w, target);
            s_get = target;
            jumps++;
            continue;
        }
        if ((w & 3u) == 1u) {                            /* jump */
            target = w & 0xFFFFFFFCu;
            if (pb_bad_target(w, at, target, put)) { s_get = put, s_pend_left = 0; break; }
            pb_flow(at, w, target);
            s_get = target;
            jumps++;
            continue;
        }
        if ((w & 3u) == 2u) {                            /* call */
            target = w & 0xFFFFFFFCu;
            if (pb_bad_target(w, at, target, put)) { s_get = put, s_pend_left = 0; break; }
            if (s_in_call) {
                /* One level only: the hardware raises a CALL error and stops
                 * the pusher. Taking it would overwrite the return address
                 * and send the first RETURN to the wrong place. */
                s_in_call = 0;
                s_get = put, s_pend_left = 0;
                break;
            }
            s_ret = s_get;
            s_in_call = 1;
            s_tot_calls++;
            pb_flow(at, w, target);
            s_get = target;
            continue;
        }
        if ((w & 0xFFFF0003u) == 0x00020000u) {          /* return */
            if (s_in_call) {
                pb_flow(at, w, s_ret);
                s_get = s_ret;
                s_in_call = 0;
            }
            continue;
        }
        if ((w & 0x00030003u) == 0u) {
            uint32_t count  = (w >> 18) & 0x7FFu;
            uint32_t subch  = (w >> 13) & 7u;
            uint32_t method =  w & 0x1FFCu;
            int noninc = (w & 0xE0000000u) == 0x40000000u;

            /* PUT bounds the parameters too. A count that runs past it must
             * not carry s_get beyond PUT (the outer loop would then replay a
             * lap of stale ring contents), nor be forgotten (the leftover
             * parameters would be read as headers): the method stays pending
             * and the next walk finishes it. */
            s_pend_left = count;
            s_pend_i = 0;
            s_pend_method = method;
            s_pend_subch = subch;
            s_pend_noninc = noninc;
            pb_consume(mem, put, &words);
            unknown = 0;
            continue;
        }
        unknown++;
    }

    if (get_reg) {                            /* what the poll thread writes too */
        *get_reg = s_get;
        s_pub = s_get;
    }
    s_tot_words += words;
    s_tot_unknown += unknown;
    s_tot_jumps += jumps;
    s_tot_segments++;
}

/* RECOMP_PB_WALK=dma selects the DMA-engine walk above. The default is the
 * segment scan below, which is what the executor did before the walk existed.
 *
 * The walk is the more faithful of the two: it follows JUMPs and ring wraps,
 * keeps its own GET, publishes it before every command, and answers kickoffs
 * mid-walk. That fidelity changes what XDK D3D does. Told exactly how far the
 * GPU has got, D3D's fence code takes its "GPU far behind" path: it patches a
 * software method (NO_OPERATION with a value) into the pushbuffer and sleeps
 * on an event that the GPU's interrupt for that method signals. A runtime that
 * does not deliver that interrupt leaves the title asleep for good -- a title
 * that ran under the segment scan froze on the first screen whose pushbuffer
 * made the walk long enough. So the walk is opt-in, for projects that deliver
 * the GPU's software-method interrupt. */
int nv2a_pb_dma_walk(void)
{
    static int on = -1;
    if (on < 0) {
        const char *e = getenv("RECOMP_PB_WALK");
        on = e && !strcmp(e, "dma");
    }
    return on;
}

/* The segment scan: walk commands from va to end_va. Returns the words
 * consumed.
 *
 * A CALL runs a subroutine -- a pushbuffer somewhere else in memory -- up to
 * its RETURN, then carries on after the CALL. RenderWare on the Xbox compiles
 * static geometry into pushbuffers and draws it with a CALL, so skipping CALLs
 * loses whole meshes. The NV2A has one level of subroutine, so a CALL inside a
 * call is not followed. A JUMP outside a call ends the segment: the ring's
 * wrap is handled by the caller, which scans the two pieces separately.
 * Addresses are physical, like PUT's, and reach guest memory through the
 * contiguous window. */
/* Whether the walk is inside a pushbuffer CALL, for the executor: a flip
 * hold is only armed at the top level (nv2a_pb_exec.c). */
static int s_in_call;
int nv2a_pb_scan_in_call(void) { return s_in_call; }

/* The contiguous window is 64 MB (0x80000000..0x84000000). A CALL or JUMP
 * whose target lands past it (Brute Force's tutorial produced 0x8F4D4B54)
 * used to be read anyway and crashed the game in this walker. Such a target
 * is reported and skipped; the walk carries on after it. */
#define PB_WIN_LO 0x80000000u
#define PB_WIN_HI (0x80000000u + 64u * 1024u * 1024u)

static int pb_target_ok(uint32_t va, uint32_t w, const char *what)
{
    static int reported;
    if (va >= PB_WIN_LO && va + 4u <= PB_WIN_HI)
        return 1;
    if (reported < 8) {
        reported++;
        fprintf(stderr, "[PB] %s word %08X targets %08X, outside the 64 MB"
                " window -- skipped\n", what, w, va);
        if (reported <= 4) {               /* what led there */
            unsigned k;
            for (k = 0; k < PB_HIST && k < s_hist_n; k++) {
                unsigned i = (s_hist_n - 1 - k) % PB_HIST;
                fprintf(stderr, "[PB]   earlier word 0x%08X at 0x%08X%c",
                        s_hist[i].w, s_hist[i].at, 10);
            }
        }
    }
    return 0;
}

/* The segment walk's method left unfinished at PUT (see s_pend_left for the
 * DMA walk's): D3D streams large inline arrays across several kicks, so a
 * header's parameters can run past PUT. Cutting the method off there and
 * reading the rest as headers next time decoded vertex floats as commands --
 * 0x3F800000 (1.0) as a JUMP -- and lost everything up to the next lucky
 * resync. The next walk finishes the method first. Top level only: a CALL's
 * subroutine and a prerecorded pushbuffer are complete when run. */
/* Where the last top-level JUMP word was, for the frame trace. */
static uint32_t s_last_jump_at;
/* Where a called pushbuffer JUMPed out to (see the CALL case). */
static uint32_t s_call_jump_to;
/* Address of the CALL being walked: its return JUMP lands just past it. */
static uint32_t s_call_site;
/* Where the last top-level segment walk stopped reading. */
static uint32_t s_walk_stop;
static uint32_t s_seg_pend_left, s_seg_pend_i, s_seg_pend_method;
static uint32_t s_seg_pend_subch;
static int      s_seg_pend_noninc;

/* XDK D3D's deferred RunPushBuffer, done where the GPU would trap.
 *
 * RunPushBuffer either applies a pushbuffer's fixups on the CPU at once, or,
 * when the GPU may still be reading that pushbuffer, writes
 *     NO_OPERATION  (block << 5) | 3 or 4      -- 4: JUMP in, 3: CALL in
 *     JUMP/CALL     pushbuffer
 * into the ring. The non-zero NOP traps to D3D's interrupt handler (Brute
 * Force: dispatch 0x377F80, codes 3/4 -> 0x377F00), which copies the fixup
 * records into the pushbuffer and patches the JUMP at its end back to the
 * ring, before the GPU goes on to the JUMP in. Nothing delivers that trap
 * here, so the walker does the same work in stream order:
 *   block[0] fixup records {u32 size, u32 offset, size bytes} ending in
 *            size 0xFFFFFFFF (or 0: none); block[1] pushbuffer base;
 *   block[2] offset of the pushbuffer's final JUMP; block[3] return address.
 * Without it Brute Force's terrain ran with its per-frame vertex constants
 * and chunk patches missing. */
static void pb_d3d_fixup_trap(uint32_t param)
{
    s_tot_traps++;
    uint8_t *mem = (uint8_t *)xbox_GetMemoryOffset();
    uint32_t block = 0x80000000u | (param >> 5);
    uint32_t fix, base, end_off, ret;
    int records = 0;
    static int told;

    if (block + 16u > PB_WIN_HI)
        return;
    fix     = *(uint32_t *)(mem + block);
    base    = *(uint32_t *)(mem + block + 4);
    end_off = *(uint32_t *)(mem + block + 8);
    ret     = *(uint32_t *)(mem + block + 12);
    if (base < PB_WIN_LO || base >= PB_WIN_HI)
        return;
    /* The records live wherever the title allocated the fixup object --
     * ordinary heap (Brute Force: 0x01CDxxxx) as often as the contiguous
     * window. */
    #define FIX_OK(va, n) (((va) >= 0x00010000u && (va) + (n) <= 0x04000000u)                            || ((va) >= PB_WIN_LO && (va) + (n) <= PB_WIN_HI))
    if (fix && FIX_OK(fix, 4u)) {
        while (records < 65536) {
            uint32_t size = *(uint32_t *)(mem + fix), off;
            if (size == 0xFFFFFFFFu || !FIX_OK(fix, 8u))
                break;
            off = *(uint32_t *)(mem + fix + 4);
            if (base + off + size > PB_WIN_HI || !FIX_OK(fix, 8u + size))
                break;
            memmove(mem + base + off, mem + fix + 8, size);
            fix += 8u + size;
            records++;
        }
    }
    if (base + end_off + 4u <= PB_WIN_HI)
        *(uint32_t *)(mem + base + end_off) = (ret & 0x0FFFFFFFu) + 1u;
    {
        extern int nv2a_pb_exec_ftrace_active(void);
        if (nv2a_pb_exec_ftrace_active())
            fprintf(stderr, "[FTRACE] -- fixup trap %08X: %d record(s) into %08X,"
                    " return JUMP at %08X -> %08X --%c", param, records, base,
                    base + end_off, ret, 10);
    }
    if (told < 4) {
        told++;
        fprintf(stderr, "[PB] D3D fixup trap %08X: %d record(s) into %08X,"
                " return JUMP at +0x%X -> %08X%c", param, records, base,
                end_off, ret, 10);
    }
}

/* Parameters of the current method, from va until done or end_va. Returns
 * how many were consumed. */
static uint32_t pb_method_params(const uint8_t *mem, uint32_t *va,
                                 uint32_t end_va, uint32_t subch,
                                 uint32_t method, int noninc,
                                 uint32_t first, uint32_t count)
{
    uint32_t i;
    for (i = first; i < count && *va < end_va; i++) {
        uint32_t m = noninc ? method : method + i * 4;
        if (m == 0x0100) {                    /* NO_OPERATION: D3D traps */
            uint32_t p = *(const uint32_t *)(mem + *va);
            if ((p & 0x1Fu) == 3u || (p & 0x1Fu) == 4u)
                pb_d3d_fixup_trap(p);
        }
        note(subch, m);
        if (s_exec_enabled)
            exec_word(subch, m, *(const uint32_t *)(mem + *va));
        *va += 4;
    }
    return i - first;
}

/* jump_to, when not NULL, receives the target of the top-level JUMP that
 * ended the walk (the ring's wrap), or stays 0 if none did. */
static uint32_t pb_walk_segment(uint32_t va, uint32_t end_va, int in_call,
                                uint32_t *jumps, uint32_t *unknown,
                                uint32_t *jump_to)
{
    const uint8_t *mem = (const uint8_t *)xbox_GetMemoryOffset();
    uint32_t words = 0;

    if (end_va > PB_WIN_HI)
        end_va = PB_WIN_HI;
    if (!in_call && s_seg_pend_left && va >= PB_WIN_LO) {
        uint32_t n = pb_method_params(mem, &va, end_va, s_seg_pend_subch,
                                      s_seg_pend_method, s_seg_pend_noninc,
                                      s_seg_pend_i, s_seg_pend_i + s_seg_pend_left);
        words += n;
        s_seg_pend_i += n;
        s_seg_pend_left -= n;
    }
    while (va < end_va && words < 0x100000u) {
        uint32_t w;
        if (va < PB_WIN_LO)
            break;
        w = *(const uint32_t *)(mem + va);
        s_hist[s_hist_n % PB_HIST].at = va;
        s_hist[s_hist_n % PB_HIST].w = w;
        s_hist_n++;
        va += 4;
        words++;

        if ((w & 3u) == 1u || (w & 0xE0000003u) == 0x20000000u) {
            uint32_t target = (w & 3u) == 1u ? (w & 0xFFFFFFFCu)
                                             : (w & 0x1FFFFFFCu);
            (*jumps)++;
            if (!in_call) {                   /* the ring: a jump ends it */
                s_last_jump_at = va - 4;
                if (jump_to)
                    *jump_to = 0x80000000u | (target & 0x0FFFFFFFu);
                break;
            }
            /* Inside a called pushbuffer a JUMP is just a JUMP: the GPU
             * follows it, as it does at the top level. One of them goes back
             * to the ring: XDK's deferred RunPushBuffer CALLs the pushbuffer
             * and patches its end with a JUMP to just past the inline data
             * that follows the CALL. That one hands the walk back to the
             * caller, which resumes there, still bounded by PUT.
             *
             * Treating every JUMP as that return lost the rest of the
             * pushbuffer and the rest of the ring segment whenever a
             * prerecorded pushbuffer skipped part of itself with a JUMP --
             * Brute Force's terrain does, every frame -- so on frames where
             * D3D took the CALL path, the terrain layers and everything
             * drawn after them (characters, props) vanished: the objects
             * that popped in and out on alternate frames. */
            {
                uint32_t to = 0x80000000u | (target & 0x0FFFFFFFu);
                if (to > s_call_site && to <= s_call_site + 0x40u) {
                    s_call_jump_to = to;
                    s_tot_call_jumpouts++;
                    break;
                }
                va = to;
                if (!pb_target_ok(va, w, "JUMP in a call"))
                    break;
                end_va = va + 0x400000u;
                if (end_va > PB_WIN_HI)
                    end_va = PB_WIN_HI;
                continue;
            }
        }
        if ((w & 0xFFFF0003u) == 0x00020000u) {  /* RETURN */
            if (in_call) {
                s_tot_call_returns++;
                break;
            }
            continue;
        }
        if ((w & 3u) == 2u) {                    /* CALL */
            if (!in_call) {
                uint32_t sub = 0x80000000u | ((w & 0xFFFFFFFCu) & 0x0FFFFFFFu);
                if (!pb_target_ok(sub, w, "CALL"))
                    continue;
                s_tot_calls++;
                {
                    extern int nv2a_pb_exec_ftrace_active(void);
                    if (nv2a_pb_exec_ftrace_active())
                        fprintf(stderr, "[FTRACE] -- pushbuffer CALL at %08X -> %08X --%c",
                                va - 4, sub, 10);
                }
                s_in_call = 1;
                s_call_jump_to = 0;
                s_call_site = va - 4;
                words += pb_walk_segment(sub, sub + 0x400000u, 1, jumps, unknown, NULL);
                s_in_call = 0;
                {
                    extern int nv2a_pb_exec_ftrace_active(void);
                    if (nv2a_pb_exec_ftrace_active())
                        fprintf(stderr, "[FTRACE] -- called pushbuffer %s -> %08X"
                                " (caller was at %08X, segment ends %08X) --%c",
                                s_call_jump_to ? "JUMPed out" : "RETURNed",
                                s_call_jump_to ? s_call_jump_to : va, va, end_va, 10);
                }
                if (s_call_jump_to && pb_target_ok(s_call_jump_to, w, "JUMP back")) {
                    va = s_call_jump_to;
                    if (va >= end_va)          /* landed at or past PUT */
                        break;
                }
            }
            continue;
        }
        if ((w & 0x00030003u) == 0u) {
            uint32_t count  = (w >> 18) & 0x7FFu;
            uint32_t subch  = (w >> 13) & 7u;
            uint32_t method =  w & 0x1FFCu;
            int noninc = (w & 0xE0000000u) == 0x40000000u;

            uint32_t n = pb_method_params(mem, &va, end_va, subch, method,
                                          noninc, 0, count);
            words += n;
            if (n < count && !in_call) {          /* PUT came first */
                s_seg_pend_left = count - n;
                s_seg_pend_i = n;
                s_seg_pend_method = method;
                s_seg_pend_subch = subch;
                s_seg_pend_noninc = noninc;
            }
            continue;
        }
        (*unknown)++;
    }
    if (!in_call)
        s_walk_stop = va;
    return words;
}

void nv2a_pb_scan_segment(uint32_t start_va, uint32_t end_va)
{
    uint32_t words, jumps = 0, unknown = 0;

    if (!pb_walk_enabled() || end_va <= start_va)
        return;
    if (end_va - start_va > 0x400000u)        /* a sane single-frame bound */
        end_va = start_va + 0x400000u;

    if (s_exec_enabled) {
        extern void nv2a_pb_exec_walk_begin(void);
        nv2a_pb_exec_walk_begin();      /* the flip hold's vblank */
    }
    words = pb_walk_segment(start_va, end_va, 0, &jumps, &unknown, NULL);

    s_tot_words += words;
    s_tot_unknown += unknown;
    s_tot_jumps += jumps;
    s_tot_segments++;
}

/* Execute what the title submitted between the previous PUT and this one,
 * the way the DMA engine does: from from_va, following every top-level JUMP,
 * until the walk reaches to_va.
 *
 * The caller used to walk [previous PUT, PUT) as one flat range, stop at the
 * first JUMP, and on a wrap guess the ring's ends from the highest and lowest
 * PUT seen so far. Both lost commands. D3D wraps wherever the next batch no
 * longer fits, so the wrap's JUMP is often past the highest PUT so far and
 * its target below the lowest; and a JUMP inside a segment ended the walk
 * with the rest of the segment unread. Brute Force lost whole runs of
 * visibility-test reports that way: each test that never answered left a
 * terrain chunk "pending" for good, and the terrain vanished.
 *
 * Returns where the next walk starts: to_va, or a little past it when a JUMP
 * back landed there (see below). */
uint32_t nv2a_pb_scan_to(uint32_t from_va, uint32_t to_va)
{
    static int told;
    uint32_t words = 0, jumps = 0, unknown = 0, cur = from_va;
    int hops;

    if (!pb_walk_enabled() || from_va == to_va)
        return to_va;
    if (s_exec_enabled) {
        extern void nv2a_pb_exec_walk_begin(void);
        nv2a_pb_exec_walk_begin();
    }
    /* One hop per prerecorded pushbuffer: a level chains hundreds. The cap
     * only stops a JUMP loop. */
    for (hops = 0; hops < 4096; hops++) {
        /* Behind the goal: walk up to it. Past it (the lap's tail, before
         * the wrap): walk until the JUMP that ends the lap. */
        uint32_t end = cur <= to_va ? to_va : cur + 0x400000u;
        uint32_t target = 0;
        words += pb_walk_segment(cur, end, 0, &jumps, &unknown, &target);
        /* A called pushbuffer's JUMP back can land a little past PUT too
         * (see the CALL case in pb_walk_segment): resume there. */
        if (!target && cur <= to_va && s_walk_stop > to_va
                && s_walk_stop - to_va <= 0x1000u) {
            cur = s_walk_stop;
            goto out;
        }
        if (!target && cur > to_va) {
            static int said;
            if (said++ < 8)
                fprintf(stderr, "[PB] no JUMP within 4 MB of %08X (PUT %08X):"
                        " the ring was reset, not wrapped?%c", cur, to_va, 10);
        }
        if (!target)
            break;                        /* reached the goal */
        if (!pb_target_ok(target, target, "top-level JUMP"))
            break;
        if (told < 8 && !(cur > to_va && target <= to_va)) {
            told++;
            fprintf(stderr, "[PB] following a JUMP inside a segment: walk"
                    " %08X..%08X jumped to %08X%c", cur, to_va, target, 10);
        }
        {
            /* In a traced frame, say where the stream went: draws from a
             * prerecorded pushbuffer look like any others otherwise. */
            extern int nv2a_pb_exec_ftrace_active(void);
            if (nv2a_pb_exec_ftrace_active()) {
                /* ... and what the target holds now (fixups patch it at
                 * runtime). Only while tracing: this was once outside the
                 * test and logged every JUMP of every frame. */
                const uint32_t *t = (const uint32_t *)
                    ((const uint8_t *)xbox_GetMemoryOffset() + target);
                int k;
                fprintf(stderr, "[FTRACE] -- pushbuffer JUMP at %08X (walk from %08X) -> %08X --%c",
                        s_last_jump_at, cur, target, 10);
                fprintf(stderr, "[FTRACE]    at target:");
                for (k = 0; k < 12; k++)
                    fprintf(stderr, " %08X", t[k]);
                fprintf(stderr, "%c", 10);
            }
        }
        cur = target;
        if (cur == to_va)
            break;
        /* A JUMP back from a prerecorded pushbuffer can land a few words past
         * PUT: D3D leaves room after its JUMP out and returns behind it, and
         * kicks before writing more. The ring past that point is not written
         * yet -- walking on would execute last lap's leftovers (stale draws,
         * garbage JUMPs). Stop, and start the next walk from here. */
        if (cur > to_va && cur - to_va <= 0x1000u)
            goto out;
    }
    cur = to_va;
out:
    s_tot_words += words;
    s_tot_unknown += unknown;
    s_tot_jumps += jumps;
    s_tot_segments++;
    return cur;
}
