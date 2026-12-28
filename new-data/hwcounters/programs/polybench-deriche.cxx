alignas(64) volatile double ARRAY_0[720][480];
alignas(64) volatile double ARRAY_1[720][480];
alignas(64) volatile double ARRAY_2[720][480];
alignas(64) volatile double ARRAY_3[720][480];
extern "C" void _start() {
	for (int ivar_0 = 0; ivar_0 < 1; ivar_0 += 1) {
		{
			for (int ivar_1 = 0; ivar_1 < 720; ivar_1 += 1) {
				for (int ivar_2 = 0; ivar_2 < 480; ivar_2 += 1) {
					{
						{ ARRAY_0[ivar_1][ivar_2] = 0; __asm__ __volatile__ ("" ::: "memory"); }
						{ ARRAY_1[ivar_1][ivar_2] = 0; __asm__ __volatile__ ("" ::: "memory"); }
						{ ARRAY_0[ivar_1][ivar_2] = 0; __asm__ __volatile__ ("" ::: "memory"); }
						{ ARRAY_1[ivar_1][ivar_2] = 0; __asm__ __volatile__ ("" ::: "memory"); }
					}
				}
			}

			for (int ivar_1 = 0; ivar_1 < 720; ivar_1 += 1) {
				for (int ivar_2 = 0; ivar_2 < 480; ivar_2 += 1) {
					{
						{ ARRAY_2[ivar_1][((ivar_2 *(-1)) +479)] = 0; __asm__ __volatile__ ("" ::: "memory"); }
						{ ARRAY_0[ivar_1][((ivar_2 *(-1)) +479)] = 0; __asm__ __volatile__ ("" ::: "memory"); }
						{ ARRAY_2[ivar_1][((ivar_2 *(-1)) +479)] = 0; __asm__ __volatile__ ("" ::: "memory"); }
					}
				}
			}

			for (int ivar_1 = 0; ivar_1 < 720; ivar_1 += 1) {
				for (int ivar_2 = 0; ivar_2 < 480; ivar_2 += 1) {
					{
						{ ARRAY_1[ivar_1][ivar_2] = 0; __asm__ __volatile__ ("" ::: "memory"); }
						{ ARRAY_2[ivar_1][ivar_2] = 0; __asm__ __volatile__ ("" ::: "memory"); }
						{ ARRAY_3[ivar_1][ivar_2] = 0; __asm__ __volatile__ ("" ::: "memory"); }
					}
				}
			}

			for (int ivar_1 = 0; ivar_1 < 480; ivar_1 += 1) {
				for (int ivar_2 = 0; ivar_2 < 720; ivar_2 += 1) {
					{
						{ ARRAY_3[ivar_2][ivar_1] = 0; __asm__ __volatile__ ("" ::: "memory"); }
						{ ARRAY_1[ivar_2][ivar_1] = 0; __asm__ __volatile__ ("" ::: "memory"); }
						{ ARRAY_3[ivar_2][ivar_1] = 0; __asm__ __volatile__ ("" ::: "memory"); }
						{ ARRAY_1[ivar_2][ivar_1] = 0; __asm__ __volatile__ ("" ::: "memory"); }
					}
				}
			}

			for (int ivar_1 = 0; ivar_1 < 480; ivar_1 += 1) {
				for (int ivar_2 = 0; ivar_2 < 720; ivar_2 += 1) {
					{
						{ ARRAY_2[((ivar_2 *(-1)) +719)][ivar_1] = 0; __asm__ __volatile__ ("" ::: "memory"); }
						{ ARRAY_3[((ivar_2 *(-1)) +719)][ivar_1] = 0; __asm__ __volatile__ ("" ::: "memory"); }
						{ ARRAY_2[((ivar_2 *(-1)) +719)][ivar_1] = 0; __asm__ __volatile__ ("" ::: "memory"); }
					}
				}
			}

			for (int ivar_1 = 0; ivar_1 < 720; ivar_1 += 1) {
				for (int ivar_2 = 0; ivar_2 < 480; ivar_2 += 1) {
					{
						{ ARRAY_1[ivar_1][ivar_2] = 0; __asm__ __volatile__ ("" ::: "memory"); }
						{ ARRAY_2[ivar_1][ivar_2] = 0; __asm__ __volatile__ ("" ::: "memory"); }
						{ ARRAY_3[ivar_1][ivar_2] = 0; __asm__ __volatile__ ("" ::: "memory"); }
					}
				}
			}

		}
	}
	asm volatile("mov x0, #0\n\tmov x8, #93\n\tsvc #0");
}
