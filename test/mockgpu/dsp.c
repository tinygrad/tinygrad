// what the DSP's system does for a kernel, compiled after its entry. https://gpages.juszkiewicz.com.pl/syscalls-table/syscalls.html
static long syscall(long r0, long r1, long r2, long r3, long r4, long r5, long r6) {
  long retval;
  __asm__ volatile("r0 = %1; r1 = %2; r2 = %3; r3 = %4; r4 = %5; r5 = %6; r6 = %7; trap0(#1); %0 = r0" : "=r" (retval)
    : "r" (r0), "r" (r1), "r" (r2), "r" (r3), "r" (r4), "r" (r5), "r" (r6) : "r0", "r1", "r2", "r3", "r4", "r5", "r6", "memory");
  return retval;
}

int HAP_power_set(void* context, void* request) { return 0; }
int qurt_mem_cache_cleaninvall(void) { return 0; }
// control register 21 is HEX_REG_QEMU_INSN_CNT, 0x6a15c000 loads it. as if an instruction took a nanosecond
unsigned long long HAP_perf_get_time_us(void) {
  unsigned int count;
  __asm__ volatile(".word 0x6a15c000; %0 = R0" : "=r" (count) : : "r0");
  return count / 1000;
}

float truncf(float x) { return __builtin_fabsf(x) < 0x1p23f ? __builtin_copysignf((int)x, x) : x; }

// clang calls these to divide integers by a variable. noinline, or the 8 copies of the loop double the time every kernel compiles
__attribute__((noinline)) static unsigned long long udiv(unsigned long long a, unsigned long long b) {
  unsigned long long q = 0;
  for (int i = 63; i >= 0; i--) if (a>>i >= b) { a -= b<<i; q |= 1ull<<i; }
  return q;
}
#define DIVMOD(T, u, s) \
  T __hexagon_##u##div##s(T a, T b) { \
    unsigned long long q = udiv(a < 0 ? 0ull-a : a, b < 0 ? 0ull-b : b); \
    return (a < 0) != (b < 0) ? -q : q; } \
  T __hexagon_##u##mod##s(T a, T b) { return a - __hexagon_##u##div##s(a, b)*b; }
DIVMOD(int,,si3) DIVMOD(unsigned int,u,si3) DIVMOD(long long,,di3) DIVMOD(unsigned long long,u,di3)

// runs the kernel once. stdin has the heap's fd, address and size, then the arguments. stdout gets the time
void _start(void) {
  static unsigned long long in[1<<17];
  int len = 0, r;
  while ((r = syscall(0, (long)in + len, sizeof(in) - len, 0, 0, 0, 63)) > 0) len += r;
  syscall(in[1], in[2], 3 /* PROT_READ|PROT_WRITE */, 0x11 /* MAP_SHARED|MAP_FIXED */, in[0], 0, 222);
  unsigned long long timer;
  remote_arg pra[2] = {{.buf = {in + 3, len - 24}}, {.buf = {&timer, 8}}};
  entry(0, 2 << 24, pra);
  syscall(1, (long)&timer, 8, 0, 0, 0, 64);
  syscall(0, 0, 0, 0, 0, 0, 93);
}
