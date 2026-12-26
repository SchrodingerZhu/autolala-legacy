alignas(64) volatile double ARRAY_0[256];
alignas(64) volatile double ARRAY_1[256];
alignas(64) volatile double ARRAY_2[256][256];
alignas(64) volatile double ARRAY_3[256];
alignas(64) volatile double ARRAY_4[256][256];
extern "C" void _start() {
	for (int ivar_0 = 0; ivar_0 < 256; ivar_0 += 1) {
		{
			{ ARRAY_0[ivar_0] = 0; __asm__ __volatile__ ("" ::: "memory"); }
			{ ARRAY_1[ivar_0] = 0; __asm__ __volatile__ ("" ::: "memory"); }
			for (int ivar_1 = 0; ivar_1 < 256; ivar_1 += 1) {
				{
					{ ARRAY_0[ivar_0] = 0; __asm__ __volatile__ ("" ::: "memory"); }
					{ ARRAY_2[ivar_0][ivar_1] = 0; __asm__ __volatile__ ("" ::: "memory"); }
					{ ARRAY_3[ivar_1] = 0; __asm__ __volatile__ ("" ::: "memory"); }
					{ ARRAY_0[ivar_0] = 0; __asm__ __volatile__ ("" ::: "memory"); }
					{ ARRAY_1[ivar_0] = 0; __asm__ __volatile__ ("" ::: "memory"); }
					{ ARRAY_4[ivar_0][ivar_1] = 0; __asm__ __volatile__ ("" ::: "memory"); }
					{ ARRAY_3[ivar_1] = 0; __asm__ __volatile__ ("" ::: "memory"); }
					{ ARRAY_1[ivar_0] = 0; __asm__ __volatile__ ("" ::: "memory"); }
				}
			}

			{ ARRAY_0[ivar_0] = 0; __asm__ __volatile__ ("" ::: "memory"); }
			{ ARRAY_1[ivar_0] = 0; __asm__ __volatile__ ("" ::: "memory"); }
			{ ARRAY_1[ivar_0] = 0; __asm__ __volatile__ ("" ::: "memory"); }
		}
	}
	asm volatile("mov x0, #0\n\tmov x8, #93\n\tsvc #0");
}
