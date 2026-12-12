/* Release builds only (outils/build_release.sh, force-included in every C/C++ file): bind the few libm symbols that newer
   glibc versions re-versioned to their x86_64 baseline versions, so the binary runs on glibc 2.38 or newer
   (the remaining 2.38 requirement is the C23 strtol/sscanf family). */
#if defined(__x86_64__) && defined(__linux__)
__asm__(".symver sqrtf,sqrtf@GLIBC_2.2.5");
__asm__(".symver atan2f,atan2f@GLIBC_2.2.5");
__asm__(".symver fmod,fmod@GLIBC_2.2.5");
#endif
