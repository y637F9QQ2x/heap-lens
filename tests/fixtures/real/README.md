# Real-process heap fixtures

Each `glibc-<version>-<arch>-<scenario>.json` file is memory copied from a
live process that ran `heapscene.c` against an unmodified Ubuntu build of that
glibc (package named in the `package` field). They test Heap Lens against
heaps that glibc itself built, not against images made from Heap Lens' own
layout definitions.

## How they were captured

1. The `libc6` and `libc6-dbg` packages of the version were downloaded from
   `archive.ubuntu.com/ubuntu/pool/main/g/glibc/` (`ports.ubuntu.com` for
   arm64, armhf and s390x) and unpacked.
2. `heapscene.c` was linked against that libc with `-nostdlib` and the
   matching `start64.S`/`start32.S` (`-m32` for i386) or, for the other
   architectures, `start_arm64.S`, `start_armhf.S` and `start_s390x.S` with
   the cross compilers, with the unpacked `ld-linux` as the program
   interpreter, so that no newer glibc symbol version was needed. The
   aarch64, armv7 and s390x programs ran under qemu-user (`emulated` field);
   their memory was read at guest address plus qemu's guest base, found from
   the mapping of the program itself (0 in all of these captures).
3. The program allocates and frees in a fixed pattern (tcache, fastbins or,
   from glibc 2.43, the unsorted and small bins, large bins with two chunks
   of one size, an mmapped chunk and, for the `threads`/`big` scenarios, a
   thread with its own arena; `big` makes that arena grow a second heap). It
   then stops itself with `SIGSTOP`.
4. While it was stopped, its memory was read through `/proc/<pid>/mem`: the
   `[heap]` mapping, every thread heap (anonymous mappings aligned to
   `HEAP_MAX_SIZE`), a window at `main_arena`, `mp_` and `global_max_fast`,
   the first page of the mmapped chunk and the libc banner.
5. After `SIGCONT` the program printed `malloc_info()`, stored as an
   independent account of the free chunks and arena sizes.

Symbol addresses (`main_arena`, `mp_`, `global_max_fast`) come from the libc
debug symbols, never from Heap Lens. `labels` lists the pointers the program
got from `malloc()` under the role it gave them, plus `brk_start`, the value
of `sbrk(0)` before the first allocation (where the main heap starts).

## Format

```
id, glibc, package, arch, ptrsize, endian (when not little), scenario, tunables, emulated
symbols: {main_arena, mp_, global_max_fast}
heap: [start, end] of [heap]; thread_heaps: [[start, end], ...]
banner: address of "GNU C Library ..." (or null)
labels: [[role, user pointer], ...]
malloc_info: the XML text
regions: [[start, base64(zlib(bytes))], ...]
```
