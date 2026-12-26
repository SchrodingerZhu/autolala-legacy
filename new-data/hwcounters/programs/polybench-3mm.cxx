alignas(64) volatile double ARRAY_0[180][192];
alignas(64) volatile double ARRAY_1[180][200];
alignas(64) volatile double ARRAY_2[200][192];
alignas(64) volatile double ARRAY_3[190][216];
alignas(64) volatile double ARRAY_4[190][224];
alignas(64) volatile double ARRAY_5[220][216];
alignas(64) volatile double ARRAY_6[180][216];
extern "C" void _start() {
	for (int ivar_0 = 0; ivar_0 < 1; ivar_0 += 1) {
		{
			for (int ivar_1 = 0; ivar_1 < 180; ivar_1 += 1) {
				for (int ivar_2 = 0; ivar_2 < 190; ivar_2 += 1) {
					{
						{ ARRAY_0[ivar_1][ivar_2] = 0; __asm__ __volatile__ ("" ::: "memory"); }
						for (int ivar_3 = 0; ivar_3 < 200; ivar_3 += 1) {
							{
								{ ARRAY_0[ivar_1][ivar_2] = 0; __asm__ __volatile__ ("" ::: "memory"); }
								{ ARRAY_1[ivar_1][ivar_3] = 0; __asm__ __volatile__ ("" ::: "memory"); }
								{ ARRAY_2[ivar_3][ivar_2] = 0; __asm__ __volatile__ ("" ::: "memory"); }
								{ ARRAY_0[ivar_1][ivar_2] = 0; __asm__ __volatile__ ("" ::: "memory"); }
							}
						}

					}
				}
			}

			for (int ivar_1 = 0; ivar_1 < 190; ivar_1 += 1) {
				for (int ivar_2 = 0; ivar_2 < 210; ivar_2 += 1) {
					{
						{ ARRAY_3[ivar_1][ivar_2] = 0; __asm__ __volatile__ ("" ::: "memory"); }
						for (int ivar_3 = 0; ivar_3 < 220; ivar_3 += 1) {
							{
								{ ARRAY_3[ivar_1][ivar_2] = 0; __asm__ __volatile__ ("" ::: "memory"); }
								{ ARRAY_4[ivar_1][ivar_3] = 0; __asm__ __volatile__ ("" ::: "memory"); }
								{ ARRAY_5[ivar_3][ivar_2] = 0; __asm__ __volatile__ ("" ::: "memory"); }
								{ ARRAY_3[ivar_1][ivar_2] = 0; __asm__ __volatile__ ("" ::: "memory"); }
							}
						}

					}
				}
			}

			for (int ivar_1 = 0; ivar_1 < 180; ivar_1 += 1) {
				for (int ivar_2 = 0; ivar_2 < 210; ivar_2 += 1) {
					{
						{ ARRAY_6[ivar_1][ivar_2] = 0; __asm__ __volatile__ ("" ::: "memory"); }
						for (int ivar_3 = 0; ivar_3 < 190; ivar_3 += 1) {
							{
								{ ARRAY_6[ivar_1][ivar_2] = 0; __asm__ __volatile__ ("" ::: "memory"); }
								{ ARRAY_0[ivar_1][ivar_3] = 0; __asm__ __volatile__ ("" ::: "memory"); }
								{ ARRAY_3[ivar_3][ivar_2] = 0; __asm__ __volatile__ ("" ::: "memory"); }
								{ ARRAY_6[ivar_1][ivar_2] = 0; __asm__ __volatile__ ("" ::: "memory"); }
							}
						}

					}
				}
			}

		}
	}
	asm volatile("mov x0, #0\n\tmov x8, #93\n\tsvc #0");
}
