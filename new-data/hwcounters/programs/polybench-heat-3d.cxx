alignas(64) volatile double ARRAY_0[40][40][40];
alignas(64) volatile double ARRAY_1[40][40][40];
extern "C" void _start() {
	for (int ivar_0 = 0; ivar_0 < 1; ivar_0 += 1) {
		for (int ivar_1 = 0; ivar_1 < 100; ivar_1 += 1) {
			{
				for (int ivar_2 = 1; ivar_2 < 39; ivar_2 += 1) {
					for (int ivar_3 = 1; ivar_3 < 39; ivar_3 += 1) {
						for (int ivar_4 = 1; ivar_4 < 39; ivar_4 += 1) {
							{
								{ ARRAY_0[(ivar_2 +1)][ivar_3][ivar_4] = 0; __asm__ __volatile__ ("" ::: "memory"); }
								{ ARRAY_0[ivar_2][ivar_3][ivar_4] = 0; __asm__ __volatile__ ("" ::: "memory"); }
								{ ARRAY_0[(ivar_2 +(-1))][ivar_3][ivar_4] = 0; __asm__ __volatile__ ("" ::: "memory"); }
								{ ARRAY_0[ivar_2][(ivar_3 +1)][ivar_4] = 0; __asm__ __volatile__ ("" ::: "memory"); }
								{ ARRAY_0[ivar_2][ivar_3][ivar_4] = 0; __asm__ __volatile__ ("" ::: "memory"); }
								{ ARRAY_0[ivar_2][(ivar_3 +(-1))][ivar_4] = 0; __asm__ __volatile__ ("" ::: "memory"); }
								{ ARRAY_0[ivar_2][ivar_3][(ivar_4 +1)] = 0; __asm__ __volatile__ ("" ::: "memory"); }
								{ ARRAY_0[ivar_2][ivar_3][ivar_4] = 0; __asm__ __volatile__ ("" ::: "memory"); }
								{ ARRAY_0[ivar_2][ivar_3][(ivar_4 +(-1))] = 0; __asm__ __volatile__ ("" ::: "memory"); }
								{ ARRAY_0[ivar_2][ivar_3][ivar_4] = 0; __asm__ __volatile__ ("" ::: "memory"); }
								{ ARRAY_1[ivar_2][ivar_3][ivar_4] = 0; __asm__ __volatile__ ("" ::: "memory"); }
							}
						}
					}
				}

				for (int ivar_2 = 1; ivar_2 < 39; ivar_2 += 1) {
					for (int ivar_3 = 1; ivar_3 < 39; ivar_3 += 1) {
						for (int ivar_4 = 1; ivar_4 < 39; ivar_4 += 1) {
							{
								{ ARRAY_1[(ivar_2 +1)][ivar_3][ivar_4] = 0; __asm__ __volatile__ ("" ::: "memory"); }
								{ ARRAY_1[ivar_2][ivar_3][ivar_4] = 0; __asm__ __volatile__ ("" ::: "memory"); }
								{ ARRAY_1[(ivar_2 +(-1))][ivar_3][ivar_4] = 0; __asm__ __volatile__ ("" ::: "memory"); }
								{ ARRAY_1[ivar_2][(ivar_3 +1)][ivar_4] = 0; __asm__ __volatile__ ("" ::: "memory"); }
								{ ARRAY_1[ivar_2][ivar_3][ivar_4] = 0; __asm__ __volatile__ ("" ::: "memory"); }
								{ ARRAY_1[ivar_2][(ivar_3 +(-1))][ivar_4] = 0; __asm__ __volatile__ ("" ::: "memory"); }
								{ ARRAY_1[ivar_2][ivar_3][(ivar_4 +1)] = 0; __asm__ __volatile__ ("" ::: "memory"); }
								{ ARRAY_1[ivar_2][ivar_3][ivar_4] = 0; __asm__ __volatile__ ("" ::: "memory"); }
								{ ARRAY_1[ivar_2][ivar_3][(ivar_4 +(-1))] = 0; __asm__ __volatile__ ("" ::: "memory"); }
								{ ARRAY_1[ivar_2][ivar_3][ivar_4] = 0; __asm__ __volatile__ ("" ::: "memory"); }
								{ ARRAY_0[ivar_2][ivar_3][ivar_4] = 0; __asm__ __volatile__ ("" ::: "memory"); }
							}
						}
					}
				}

			}
		}
	}
	asm volatile("mov x0, #0\n\tmov x8, #93\n\tsvc #0");
}
