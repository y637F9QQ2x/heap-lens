/* Deterministic glibc heap scenario for Heap Lens real-process fixtures.
 *
 * Freestanding on purpose (no system headers): the same source is linked
 * against several extracted glibc builds, for x86-64 and i386.  The
 * program reports the address of its label table on stdout, builds the
 * heap state, stops itself with SIGSTOP so that the driver can copy its
 * memory, and on SIGCONT prints malloc_info() to stderr.
 */

typedef __SIZE_TYPE__ size_t;

void *malloc(size_t);
void free(void *);
int malloc_info(int, void *);
int kill(int, int);
int getpid(void);
long write(int, const void *, size_t);
void exit(int);
int usleep(unsigned int);
int pthread_create(void *, const void *, void *(*)(void *), void *);
int strcmp(const char *, const char *);
void *sbrk(long);
extern void *stderr;

struct label { const char *name; void *ptr; };
struct table { struct label items[256]; int count; volatile int ready; };
struct table labels;

static void add(const char *name, void *ptr)
{
    labels.items[labels.count].name = name;
    labels.items[labels.count].ptr = ptr;
    labels.count++;
}

#define FILL 16  /* tcache_count is 7 before glibc 2.43 and 16 since */
#define P (sizeof(void *))

static void *keep[4096];
static int nkeep;

/* guards use a request size that is never freed, so they never reuse free chunks */
static void *guard(void)
{
    void *g = malloc(5 * P);
    keep[nkeep++] = g;
    return g;
}

struct spray { void *items[64]; int n; const char *name; };

static void spray_alloc(struct spray *s, size_t req, int n, const char *name)
{
    s->n = n;
    s->name = name;
    for (int i = 0; i < n; i++) {
        s->items[i] = malloc(req);
        guard();
    }
}

static void spray_free(struct spray *s)
{
    for (int i = 0; i < s->n; i++) {
        free(s->items[i]);
        add(s->name, s->items[i]);
    }
}

static void *thread_main(void *arg)
{
    int big = arg != 0;
    struct spray small, mid, l;
    void *a = malloc(3 * P);
    add("thread_used", a);
    guard();
    spray_alloc(&small, 3 * P, FILL + 2, "thread_small_freed");
    spray_alloc(&mid, 17 * P, FILL + 2, "thread_mid_freed");
    spray_alloc(&l, 0x438, 2, "thread_large_freed");
    spray_free(&mid);
    spray_free(&l);
    keep[nkeep++] = malloc(0x1000);   /* sorts the thread's unsorted chunks */
    spray_free(&small);
    if (big) {
        /* about 70 MiB in chunks below the mmap threshold: forces a second heap */
        for (int i = 0; i < 700; i++)
            keep[nkeep++] = malloc(100 * 1024);
        add("thread_last_big", keep[nkeep - 1]);
        void *x = malloc(17 * P);
        guard();
        free(x);
        add("thread_after_big_freed", x);
    }
    labels.ready = 1;
    for (;;)
        usleep(100000);
    return 0;
}

int main(int argc, char **argv)
{
    int threads = argc > 1 && argv[1][0] == 't';
    int big = argc > 1 && argv[1][0] == 'b';
    struct table *t = &labels;
    write(1, &t, sizeof t);
    add("brk_start", sbrk(0));  /* where the main heap will start (mp_.sbrk_base) */

    struct spray small, mid, s100, large1, large2, large3, large4;
    void *first = malloc(P);
    add("first_used", first);
    guard();
    spray_alloc(&small, 3 * P, FILL + 3, "small_freed");
    spray_alloc(&mid, 17 * P, FILL + 2, "mid_freed");
    spray_alloc(&s100, 31 * P, FILL + 2, "s100_freed");
    spray_alloc(&large1, 0x418, 2, "large_freed");
    spray_alloc(&large2, 0x438, 1, "large_freed");
    spray_alloc(&large3, 0x458, 1, "large_freed");
    spray_alloc(&large4, 0x988, 1, "large_freed");
    void *u = malloc(17 * P);
    guard();
    /* an mmapped chunk; allocated now because a large request later would consolidate the fastbins */
    void *m = malloc(0x200000);
    add("mmapped_used", m);
    add("last_used", guard());
    /* tcache fills first; the rest goes to the unsorted bin */
    spray_free(&mid);
    spray_free(&s100);
    spray_free(&large1);
    spray_free(&large2);
    spray_free(&large3);
    spray_free(&large4);
    /* a large request sorts the unsorted chunks into small and large bins */
    keep[nkeep++] = malloc(0x1000);
    /* tcache, then fastbins (before 2.43) or the unsorted bin (2.43+) */
    spray_free(&small);
    /* one chunk left in the unsorted bin */
    free(u);
    add("unsorted_freed", u);
    if (threads || big) {
        char tid[64];
        pthread_create(tid, 0, thread_main, big ? (void *) 1 : 0);
        while (!labels.ready)
            usleep(1000);
    }
    kill(getpid(), 19);   /* SIGSTOP: the driver copies memory now */
    malloc_info(0, stderr);
    exit(0);
}
