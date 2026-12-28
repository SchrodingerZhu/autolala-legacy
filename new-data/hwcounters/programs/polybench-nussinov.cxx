alignas(64) volatile double ARRAY_0[500][504];
alignas(64) volatile double ARRAY_1[504];
extern "C" void _start() {
	for (int ivar_0 = 0; ivar_0 < 1; ivar_0 += 1) {
		for (int ivar_1 = 1; ivar_1 < 500; ivar_1 += 1) {
			{
				for (int ivar_2 = ((ivar_1 *(-1)) +500); ivar_2 < ((ivar_1 *(-1)) +501); ivar_2 += 1) {
					{
						{ ARRAY_0[((ivar_1 *(-1)) +499)][ivar_2] = 0; __asm__ __volatile__ ("" ::: "memory"); }
						{ ARRAY_0[((ivar_1 *(-1)) +499)][(ivar_2 +(-1))] = 0; __asm__ __volatile__ ("" ::: "memory"); }
						{ ARRAY_0[((ivar_1 *(-1)) +499)][ivar_2] = 0; __asm__ __volatile__ ("" ::: "memory"); }
						{ ARRAY_0[((ivar_1 *(-1)) +499)][ivar_2] = 0; __asm__ __volatile__ ("" ::: "memory"); }
						{ ARRAY_0[((ivar_1 *(-1)) +500)][ivar_2] = 0; __asm__ __volatile__ ("" ::: "memory"); }
						{ ARRAY_0[((ivar_1 *(-1)) +499)][ivar_2] = 0; __asm__ __volatile__ ("" ::: "memory"); }
						{ ARRAY_0[((ivar_1 *(-1)) +499)][ivar_2] = 0; __asm__ __volatile__ ("" ::: "memory"); }
						{ ARRAY_0[((ivar_1 *(-1)) +500)][(ivar_2 +(-1))] = 0; __asm__ __volatile__ ("" ::: "memory"); }
						{ ARRAY_0[((ivar_1 *(-1)) +499)][ivar_2] = 0; __asm__ __volatile__ ("" ::: "memory"); }
					}
				}

				for (int ivar_2 = ((ivar_1 *(-1)) +501); ivar_2 < 500; ivar_2 += 1) {
					{
						{ ARRAY_0[((ivar_1 *(-1)) +499)][ivar_2] = 0; __asm__ __volatile__ ("" ::: "memory"); }
						{ ARRAY_0[((ivar_1 *(-1)) +499)][(ivar_2 +(-1))] = 0; __asm__ __volatile__ ("" ::: "memory"); }
						{ ARRAY_0[((ivar_1 *(-1)) +499)][ivar_2] = 0; __asm__ __volatile__ ("" ::: "memory"); }
						{ ARRAY_0[((ivar_1 *(-1)) +499)][ivar_2] = 0; __asm__ __volatile__ ("" ::: "memory"); }
						{ ARRAY_0[((ivar_1 *(-1)) +500)][ivar_2] = 0; __asm__ __volatile__ ("" ::: "memory"); }
						{ ARRAY_0[((ivar_1 *(-1)) +499)][ivar_2] = 0; __asm__ __volatile__ ("" ::: "memory"); }
						{ ARRAY_0[((ivar_1 *(-1)) +499)][ivar_2] = 0; __asm__ __volatile__ ("" ::: "memory"); }
						{ ARRAY_0[((ivar_1 *(-1)) +500)][(ivar_2 +(-1))] = 0; __asm__ __volatile__ ("" ::: "memory"); }
						{ ARRAY_1[((ivar_1 *(-1)) +499)] = 0; __asm__ __volatile__ ("" ::: "memory"); }
						{ ARRAY_1[ivar_2] = 0; __asm__ __volatile__ ("" ::: "memory"); }
						{ ARRAY_0[((ivar_1 *(-1)) +499)][ivar_2] = 0; __asm__ __volatile__ ("" ::: "memory"); }
						for (int ivar_3 = ((ivar_1 *(-1)) +500); ivar_3 < ivar_2; ivar_3 += 1) {
							{
								{ ARRAY_0[((ivar_1 *(-1)) +499)][ivar_2] = 0; __asm__ __volatile__ ("" ::: "memory"); }
								{ ARRAY_0[((ivar_1 *(-1)) +499)][ivar_3] = 0; __asm__ __volatile__ ("" ::: "memory"); }
								{ ARRAY_0[(ivar_3 +1)][ivar_2] = 0; __asm__ __volatile__ ("" ::: "memory"); }
								{ ARRAY_0[((ivar_1 *(-1)) +499)][ivar_2] = 0; __asm__ __volatile__ ("" ::: "memory"); }
							}
						}

					}
				}

			}
		}
	}
	asm volatile("mov x0, #0\n\tmov x8, #93\n\tsvc #0");
}
