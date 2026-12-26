alignas(64) volatile double ARRAY_0[64][64];
alignas(64) volatile double ARRAY_1[64][64];
alignas(64) volatile double ARRAY_2[64][64];
alignas(64) volatile double ARRAY_3[64][64];
alignas(64) volatile double ARRAY_4[64][64];
alignas(64) volatile double ARRAY_5[64][64];
alignas(64) volatile double ARRAY_6[64][64];
alignas(64) volatile double ARRAY_7[64][64];
alignas(64) volatile double ARRAY_8[64][64];
extern "C" void _start() {
	for (int ivar_0 = 0; ivar_0 < 1; ivar_0 += 1) {
		{
			for (int ivar_1 = 0; ivar_1 < 64; ivar_1 += 1) {
				for (int ivar_2 = 0; ivar_2 < 64; ivar_2 += 1) {
					{
						{ ARRAY_0[ivar_1][ivar_2] = 0; __asm__ __volatile__ ("" ::: "memory"); }
						for (int ivar_3 = 0; ivar_3 < 64; ivar_3 += 1) {
							{
								{ ARRAY_1[ivar_1][ivar_3] = 0; __asm__ __volatile__ ("" ::: "memory"); }
								{ ARRAY_2[ivar_3][ivar_2] = 0; __asm__ __volatile__ ("" ::: "memory"); }
								{ ARRAY_0[ivar_1][ivar_2] = 0; __asm__ __volatile__ ("" ::: "memory"); }
								{ ARRAY_0[ivar_1][ivar_2] = 0; __asm__ __volatile__ ("" ::: "memory"); }
							}
						}

					}
				}
			}

			for (int ivar_1 = 0; ivar_1 < 64; ivar_1 += 1) {
				for (int ivar_2 = 0; ivar_2 < 64; ivar_2 += 1) {
					{
						{ ARRAY_3[ivar_1][ivar_2] = 0; __asm__ __volatile__ ("" ::: "memory"); }
						for (int ivar_3 = 0; ivar_3 < 64; ivar_3 += 1) {
							{
								{ ARRAY_0[ivar_1][ivar_3] = 0; __asm__ __volatile__ ("" ::: "memory"); }
								{ ARRAY_4[ivar_3][ivar_2] = 0; __asm__ __volatile__ ("" ::: "memory"); }
								{ ARRAY_3[ivar_1][ivar_2] = 0; __asm__ __volatile__ ("" ::: "memory"); }
								{ ARRAY_3[ivar_1][ivar_2] = 0; __asm__ __volatile__ ("" ::: "memory"); }
							}
						}

					}
				}
			}

			for (int ivar_1 = 0; ivar_1 < 64; ivar_1 += 1) {
				for (int ivar_2 = 0; ivar_2 < 64; ivar_2 += 1) {
					{
						{ ARRAY_5[ivar_1][ivar_2] = 0; __asm__ __volatile__ ("" ::: "memory"); }
						for (int ivar_3 = 0; ivar_3 < 64; ivar_3 += 1) {
							{
								{ ARRAY_3[ivar_1][ivar_3] = 0; __asm__ __volatile__ ("" ::: "memory"); }
								{ ARRAY_6[ivar_3][ivar_2] = 0; __asm__ __volatile__ ("" ::: "memory"); }
								{ ARRAY_5[ivar_1][ivar_2] = 0; __asm__ __volatile__ ("" ::: "memory"); }
								{ ARRAY_5[ivar_1][ivar_2] = 0; __asm__ __volatile__ ("" ::: "memory"); }
							}
						}

					}
				}
			}

			for (int ivar_1 = 0; ivar_1 < 64; ivar_1 += 1) {
				for (int ivar_2 = 0; ivar_2 < 64; ivar_2 += 1) {
					{
						{ ARRAY_7[ivar_1][ivar_2] = 0; __asm__ __volatile__ ("" ::: "memory"); }
						for (int ivar_3 = 0; ivar_3 < 64; ivar_3 += 1) {
							{
								{ ARRAY_5[ivar_1][ivar_3] = 0; __asm__ __volatile__ ("" ::: "memory"); }
								{ ARRAY_8[ivar_3][ivar_2] = 0; __asm__ __volatile__ ("" ::: "memory"); }
								{ ARRAY_7[ivar_1][ivar_2] = 0; __asm__ __volatile__ ("" ::: "memory"); }
								{ ARRAY_7[ivar_1][ivar_2] = 0; __asm__ __volatile__ ("" ::: "memory"); }
							}
						}

					}
				}
			}

		}
	}
	asm volatile("mov x0, #0\n\tmov x8, #93\n\tsvc #0");
}
