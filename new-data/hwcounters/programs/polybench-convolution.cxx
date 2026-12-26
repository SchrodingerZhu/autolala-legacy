alignas(64) volatile double ARRAY_0[16][16];
alignas(64) volatile double ARRAY_1[512][512];
alignas(64) volatile double ARRAY_2[497][504];
extern "C" void _start() {
	for (int ivar_0 = 0; ivar_0 < 497; ivar_0 += 1) {
		for (int ivar_1 = 0; ivar_1 < 497; ivar_1 += 1) {
			{
				for (int ivar_2 = 0; ivar_2 < 16; ivar_2 += 1) {
					for (int ivar_3 = 0; ivar_3 < 16; ivar_3 += 1) {
						{
							{ ARRAY_0[ivar_2][ivar_3] = 0; __asm__ __volatile__ ("" ::: "memory"); }
							{ ARRAY_1[(ivar_0 +ivar_2)][(ivar_1 +ivar_3)] = 0; __asm__ __volatile__ ("" ::: "memory"); }
						}
					}
				}

				{ ARRAY_2[ivar_0][ivar_1] = 0; __asm__ __volatile__ ("" ::: "memory"); }
			}
		}
	}
	asm volatile("mov x0, #0\n\tmov x8, #93\n\tsvc #0");
}
