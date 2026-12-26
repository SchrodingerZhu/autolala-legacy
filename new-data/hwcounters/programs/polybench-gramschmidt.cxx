alignas(64) volatile double ARRAY_0[200][240];
alignas(64) volatile double ARRAY_1[240][240];
alignas(64) volatile double ARRAY_2[200][240];
extern "C" void _start() {
	for (int ivar_0 = 0; ivar_0 < 240; ivar_0 += 1) {
		{
			for (int ivar_1 = 0; ivar_1 < 128; ivar_1 += 1) {
				{ ARRAY_0[ivar_1][ivar_0] = 0; __asm__ __volatile__ ("" ::: "memory"); }			}

			{ ARRAY_1[ivar_0][ivar_0] = 0; __asm__ __volatile__ ("" ::: "memory"); }
			for (int ivar_1 = 0; ivar_1 < 200; ivar_1 += 1) {
				{
					{ ARRAY_0[ivar_1][ivar_0] = 0; __asm__ __volatile__ ("" ::: "memory"); }
					{ ARRAY_2[ivar_1][ivar_0] = 0; __asm__ __volatile__ ("" ::: "memory"); }
				}
			}

			for (int ivar_1 = (ivar_0 +1); ivar_1 < 240; ivar_1 += 1) {
				{
					for (int ivar_2 = 0; ivar_2 < 200; ivar_2 += 1) {
						{
							{ ARRAY_2[ivar_2][ivar_0] = 0; __asm__ __volatile__ ("" ::: "memory"); }
							{ ARRAY_0[ivar_2][ivar_1] = 0; __asm__ __volatile__ ("" ::: "memory"); }
						}
					}

					{ ARRAY_1[ivar_0][ivar_1] = 0; __asm__ __volatile__ ("" ::: "memory"); }
					for (int ivar_2 = 0; ivar_2 < 200; ivar_2 += 1) {
						{
							{ ARRAY_0[ivar_2][ivar_1] = 0; __asm__ __volatile__ ("" ::: "memory"); }
							{ ARRAY_2[ivar_2][ivar_0] = 0; __asm__ __volatile__ ("" ::: "memory"); }
							{ ARRAY_1[ivar_0][ivar_1] = 0; __asm__ __volatile__ ("" ::: "memory"); }
							{ ARRAY_0[ivar_2][ivar_1] = 0; __asm__ __volatile__ ("" ::: "memory"); }
						}
					}

				}
			}

		}
	}
	asm volatile("mov x0, #0\n\tmov x8, #93\n\tsvc #0");
}
