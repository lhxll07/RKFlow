/* Build aid for a new AArch64 cross sysroot targeting an older board glibc.
 * Link object with -Wl,--wrap=sqrtf. Uses the stable AArch64 GLIBC_2.17 symbol.
 * Required here because the host sysroot defaults sqrtf to GLIBC_2.43 while
 * the board has glibc 2.41. Does not replace any board system libraries.
 */
extern float board_sqrtf(float);
__asm__(".symver board_sqrtf,sqrtf@GLIBC_2.17");
__attribute__((visibility("hidden"))) float __wrap_sqrtf(float x) {
    return board_sqrtf(x);
}
