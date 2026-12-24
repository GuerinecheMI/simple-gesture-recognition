/*
  s3_timing.c - QEMU plugin that lets the emulated ESP32-S3 run at about the speed of the real chip.

  Every instruction costs time, and so does every access that misses the chip's caches: PSRAM and flash are slow and hang
  on one bus that both cores share. The plugin adds this up per core, keeps the two cores in step and sets QEMU's clock to
  the result, so millis() in the firmware shows it. While both cores sleep the clock jumps ahead.
  tools/speed.py builds it, checks it against the times Espressif measured on real chips, and measures our app.

  Arguments: cpi=<cycles per instruction>  wait=<cycles before the first byte arrives>
             byte=<cycles per byte of PSRAM: 1.5 = 8 bits, both edges, 80 MHz>  dsize= dline= isize= iline=<bytes>
             free=<address> freeend=<address>  code that takes no time (what makes up the camera pictures)
*/
#include <glib.h>
#include <math.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <qemu-plugin.h>

QEMU_PLUGIN_EXPORT int qemu_plugin_version = QEMU_PLUGIN_VERSION;

#define MHZ 240.0
#define QUANTUM 1200            /* cycles the cores may drift apart: 5 us */
#define IDLE_STEP 20000         /* ns */
#define WAYS 8
#define CORES 2

typedef struct { uint32_t tag[WAYS]; uint32_t used[WAYS]; uint8_t dirty[WAYS]; } Set;
typedef struct { Set *set; int nset, shift, bytes; uint32_t clock; } Cache;
typedef struct { uint32_t pc, end; double cost; int nline; bool branch, free; uint32_t line[]; } Block;
typedef struct {
    _Atomic double now;         /* cycles */
    double quantum;
    _Atomic int64_t slept, started;     /* ns; when it went to sleep, and the interrupt that ended its last sleep */
    _Atomic bool active;
    uint32_t next, lastLine;
    bool lastBranch, free;
    uint64_t insns, dmiss, dback, imiss;
} __attribute__((aligned(128))) Core;

static Core core[CORES];
static Cache dc = {.bytes = 32768, .shift = 5}, ic = {.bytes = 16384, .shift = 5};
static double cpi = 1, waitCost = 60, perByte = 1.5;
static uint32_t freeFrom, freeTo;
static double flashByte = 6;                        /* 4 bits at 80 MHz */
static _Atomic double busFree;
static atomic_flag busLock = ATOMIC_FLAG_INIT, timeLock = ATOMIC_FLAG_INIT;
static int64_t virtualNs;
static const void *handle;

static void lock(atomic_flag *f) { while (atomic_flag_test_and_set_explicit(f, memory_order_acquire)) __builtin_ia32_pause(); }
static void unlock(atomic_flag *f) { atomic_flag_clear_explicit(f, memory_order_release); }

/* The bus serves one request after the other. The core goes on as soon as the first bytes are there, the rest of the
   line and a line that has to be written back keep the bus busy behind its back. */
static void transfer(Core *c, double busy, double after) {
    double t = c->now;
    lock(&busLock);
    if (busFree > t && busFree < t + 100 * QUANTUM) t = busFree;
    t += waitCost;
    busFree = t + busy + after;
    unlock(&busLock);
    c->now = t;
}

/* -> 0 hit, 1 miss, 2 miss that first has to write a changed line back */
static int look(Cache *c, uint32_t addr, bool store) {
    const uint32_t tag = addr >> c->shift;
    Set *s = &c->set[tag & (c->nset - 1)];
    const uint32_t clock = ++c->clock;
    int old = 0;
    for (int w = 0; w < WAYS; w++) {
        if (s->tag[w] == tag) {
            s->used[w] = clock;
            s->dirty[w] |= store;
            return 0;
        }
        if (s->used[w] < s->used[old]) old = w;
    }
    const int back = s->dirty[old];
    s->tag[old] = tag, s->used[old] = clock, s->dirty[old] = store;
    return 1 + back;
}

static void on_mem(unsigned int cpu, qemu_plugin_meminfo_t info, uint64_t vaddr, void *udata) {
    const uint32_t a = vaddr;
    if (a < 0x3C000000 || a >= 0x3E000000) return;           /* internal memory: no delay */
    Core *c = &core[cpu];
    if (c->free) return;
    const bool store = qemu_plugin_mem_is_store(info);
    const uint32_t line = a >> dc.shift;
    if (line == c->lastLine && !store) return;
    c->lastLine = line;
    const int r = look(&dc, a, store);
    if (!r) return;
    c->dmiss++;
    const double busy = perByte * (1 << dc.shift);
    if (r == 2) c->dback++;
    transfer(c, busy, r == 2 ? waitCost + busy : 0);
}

static void set_time(double cycles) {                          /* only ever forward */
    const int64_t ns = cycles * 1000 / MHZ;
    lock(&timeLock);
    const bool go = ns > virtualNs;
    if (go) virtualNs = ns;
    unlock(&timeLock);
    if (go) qemu_plugin_update_ns(handle, ns);
}

/* it has been woken, but the PC has not got round to running it yet */
static bool waking(unsigned int cpu) {
    const int64_t w = qemu_plugin_woken_ns(cpu);
    return !core[cpu].active && w > core[cpu].started && w >= core[cpu].slept;
}

static void in_step(unsigned int cpu, Core *c) {
    Core *o = &core[1 - cpu];
    c->quantum = c->now + QUANTUM;
    for (int i = 0; i < 20000 && (o->active ? c->now > o->now + QUANTUM : i < 3000 && waking(1 - cpu)); i++) {   /* gives up in time: the other may need us */
        if (i < 2000) __builtin_ia32_pause(); else usleep(1);
    }
    set_time(o->active && o->now < c->now ? o->now : c->now);
}

static void on_block(unsigned int cpu, void *udata) {
    const Block *b = udata;
    Core *c = &core[cpu];
    if (!c->active) {
        const int64_t w = qemu_plugin_woken_ns(cpu);
        const double t = (w > c->started && w >= c->slept ? w : virtualNs) * MHZ / 1000;
        c->started = w;
        if (t > c->now) c->now = t;
        c->quantum = c->now + QUANTUM;
        c->active = true;
    }
    if ((c->free = b->free)) return;
    double t = b->cost;
    if (b->pc != c->next && c->lastBranch) t += 2;             /* branch taken; the hardware loop is free */
    c->next = b->end;
    c->lastBranch = b->branch;
    c->now = c->now + t;
    for (int i = 0; i < b->nline; i++)
        if (look(&ic, b->line[i], false)) c->imiss++, transfer(c, flashByte * (1 << ic.shift), 0);
    if (c->now >= c->quantum) in_step(cpu, c);
}

static double extra(const char *d) {
    if (!strncmp(d, "quo", 3) || !strncmp(d, "rem", 3)) return 10;
    if (!strncmp(d, "waiti", 5) || !strncmp(d, "isync", 5) || !strncmp(d, "rsync", 5) || !strncmp(d, "memw", 4)) return 2;
    return 0;
}
static bool is_branch(const char *d) {
    return d[0] == 'b' || d[0] == 'j' || !strncmp(d, "call", 4) || !strncmp(d, "ret", 3) || !strncmp(d, "rf", 2);
}

static void on_trans(qemu_plugin_id_t id, struct qemu_plugin_tb *tb) {
    const size_t n = qemu_plugin_tb_n_insns(tb);
    Block *b = g_malloc0(sizeof *b + (n + 1) * sizeof b->line[0]);
    b->pc = qemu_plugin_tb_vaddr(tb);
    b->free = b->pc >= freeFrom && b->pc < freeTo;
    uint32_t last = 0;
    for (size_t i = 0; i < n; i++) {
        struct qemu_plugin_insn *in = qemu_plugin_tb_get_insn(tb, i);
        const uint32_t pc = qemu_plugin_insn_vaddr(in);
        b->end = pc + qemu_plugin_insn_size(in);
        if (pc >= 0x42000000 && pc < 0x44000000)
            for (uint32_t l = pc >> ic.shift; l <= (b->end - 1) >> ic.shift; l++)
                if (l != last) b->line[b->nline++] = l << ic.shift, last = l;
        char *d = qemu_plugin_insn_disas(in);
        const char *m = d ? d : "";
        while (*m == ' ' || *m == '\t') m++;
        b->cost += cpi + extra(m);
        if (i == n - 1) b->branch = is_branch(m);
        g_free(d);
        qemu_plugin_register_vcpu_mem_cb(in, on_mem, QEMU_PLUGIN_CB_NO_REGS, QEMU_PLUGIN_MEM_RW, NULL);
    }
    qemu_plugin_register_vcpu_tb_exec_cb(tb, on_block, QEMU_PLUGIN_CB_NO_REGS, b);
}

static void on_idle(qemu_plugin_id_t id, unsigned int cpu) {
    if (cpu >= CORES) return;
    core[cpu].slept = virtualNs;
    core[cpu].active = false;
    if (core[1 - cpu].active || !core[0].next) return;      /* the other one keeps the time, or nothing has started */
    lock(&timeLock);
    const int64_t ns = virtualNs += IDLE_STEP;
    unlock(&timeLock);
    qemu_plugin_update_ns(handle, ns);
}

static void prepare(Cache *c) {
    c->nset = (c->bytes >> c->shift) / WAYS;
    c->set = calloc(c->nset, sizeof(Set));
}

QEMU_PLUGIN_EXPORT int qemu_plugin_install(qemu_plugin_id_t id, const qemu_info_t *info, int argc, char **argv) {
    for (int i = 0; i < argc; i++) {
        char *v = strchr(argv[i], '=');
        if (!v) return -1;
        const double x = atof(v + 1);
        *v = 0;
        if (!strcmp(argv[i], "cpi")) cpi = x;
        else if (!strcmp(argv[i], "wait")) waitCost = x;
        else if (!strcmp(argv[i], "byte")) perByte = x;
        else if (!strcmp(argv[i], "free")) freeFrom = x;
        else if (!strcmp(argv[i], "freeend")) freeTo = x;
        else if (!strcmp(argv[i], "dsize")) dc.bytes = x;
        else if (!strcmp(argv[i], "dline")) dc.shift = lrint(log2(x));
        else if (!strcmp(argv[i], "isize")) ic.bytes = x;
        else if (!strcmp(argv[i], "iline")) ic.shift = lrint(log2(x));
        else return -1;
    }
    prepare(&dc);
    prepare(&ic);
    if (!(handle = qemu_plugin_request_time_control())) return -1;
    qemu_plugin_register_vcpu_tb_trans_cb(id, on_trans);
    qemu_plugin_register_vcpu_idle_cb(id, on_idle);
    return 0;
}
