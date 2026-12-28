module {
    func.func @kernel_jacobi_1d(%A: memref<?xf64>, %B: memref<?xf64>, %n: index) {
        affine.for %loop_once = 0 to 1 {
            %c0 = arith.constant 0.0 : f64
            // All time steps have the same accesses, and the analysis repeats the program. Thus one
            // time step is sufficient.
            affine.for %i = 1 to affine_map<()[n] -> (n - 1)>()[%n] {
                %v1 = affine.load %A[%i - 1] : memref<?xf64>
                %v2 = affine.load %A[%i] : memref<?xf64>
                %v3 = affine.load %A[%i + 1] : memref<?xf64>
                affine.store %c0, %B[%i] : memref<?xf64>
            }
            affine.for %i = 1 to affine_map<()[n] -> (n - 1)>()[%n] {
                %v4 = affine.load %B[%i - 1] : memref<?xf64>
                %v5 = affine.load %B[%i] : memref<?xf64>
                %v6 = affine.load %B[%i + 1] : memref<?xf64>
                affine.store %c0, %A[%i] : memref<?xf64>
            }
        }
        return
    }
}
