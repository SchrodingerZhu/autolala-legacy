module attributes { "simulation.dims" = "ARRAY_0:400;ARRAY_1:400" } {
    func.func @kernel_jacobi_1d(%A: memref<?xf64>, %B: memref<?xf64>) {
        affine.for %loop_once = 0 to 1 {
            %c0 = arith.constant 0.0 : f64
            affine.for %t = 0 to 100 {
                affine.for %i = 1 to 399 {
                    %v1 = affine.load %A[%i - 1] : memref<?xf64>
                    %v2 = affine.load %A[%i] : memref<?xf64>
                    %v3 = affine.load %A[%i + 1] : memref<?xf64>
                    affine.store %c0, %B[%i] : memref<?xf64>
                }
                affine.for %i = 1 to 399 {
                    %v4 = affine.load %B[%i - 1] : memref<?xf64>
                    %v5 = affine.load %B[%i] : memref<?xf64>
                    %v6 = affine.load %B[%i + 1] : memref<?xf64>
                    affine.store %c0, %A[%i] : memref<?xf64>
                }
            }
        }
        return
    }
}
