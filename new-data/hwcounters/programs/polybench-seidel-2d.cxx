alignas(64) volatile double ARRAY_0[400][400];
extern "C" void _start() {
	for (int ivar_0 = 0; ivar_0 < 100; ivar_0 += 1) {
		for (int ivar_1 = 1; ivar_1 < 399; ivar_1 += 1) {
			for (int ivar_2 = 1; ivar_2 < 399; ivar_2 += 1) {
				{
					{ ARRAY_0[(ivar_1 +(-1))][(ivar_2 +(-1))] = 0; __asm__ __volatile__ ("" ::: "memory"); }
					{ ARRAY_0[(ivar_1 +(-1))][ivar_2] = 0; __asm__ __volatile__ ("" ::: "memory"); }
					{ ARRAY_0[(ivar_1 +(-1))][(ivar_2 +1)] = 0; __asm__ __volatile__ ("" ::: "memory"); }
					{ ARRAY_0[ivar_1][(ivar_2 +(-1))] = 0; __asm__ __volatile__ ("" ::: "memory"); }
					{ ARRAY_0[ivar_1][ivar_2] = 0; __asm__ __volatile__ ("" ::: "memory"); }
					{ ARRAY_0[ivar_1][(ivar_2 +1)] = 0; __asm__ __volatile__ ("" ::: "memory"); }
					{ ARRAY_0[(ivar_1 +1)][(ivar_2 +(-1))] = 0; __asm__ __volatile__ ("" ::: "memory"); }
					{ ARRAY_0[(ivar_1 +1)][ivar_2] = 0; __asm__ __volatile__ ("" ::: "memory"); }
					{ ARRAY_0[(ivar_1 +1)][(ivar_2 +1)] = 0; __asm__ __volatile__ ("" ::: "memory"); }
					{ ARRAY_0[ivar_1][ivar_2] = 0; __asm__ __volatile__ ("" ::: "memory"); }
				}
			}
		}
	}
	asm volatile("mov x0, #0\n\tmov x8, #93\n\tsvc #0");
}
