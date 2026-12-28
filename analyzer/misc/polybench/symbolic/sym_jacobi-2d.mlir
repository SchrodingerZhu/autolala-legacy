module {
    func.func @kernel_jacobi_2d(%A: memref<?x?xf64>, %B: memref<?x?xf64>, %n: index) {
        affine.for %loop_once = 0 to 1 {
            %c0 = arith.constant 0.0 : f64
            // All time steps have the same accesses, and the analysis repeats the program. Thus one
            // time step is sufficient.
            affine.for %i = 1 to affine_map<()[n] -> (n - 1)>()[%n] {
                affine.for %j = 1 to affine_map<()[n] -> (n - 1)>()[%n] {
                    %v1 = affine.load %A[%i, %j] : memref<?x?xf64>
                    %v2 = affine.load %A[%i, %j - 1] : memref<?x?xf64>
                    %v3 = affine.load %A[%i, %j + 1] : memref<?x?xf64>
                    %v4 = affine.load %A[%i + 1, %j] : memref<?x?xf64>
                    %v5 = affine.load %A[%i - 1, %j] : memref<?x?xf64>
                    affine.store %c0, %B[%i, %j] : memref<?x?xf64>
                }
            }
            affine.for %i = 1 to affine_map<()[n] -> (n - 1)>()[%n] {
                affine.for %j = 1 to affine_map<()[n] -> (n - 1)>()[%n] {
                    %v6 = affine.load %B[%i, %j] : memref<?x?xf64>
                    %v7 = affine.load %B[%i, %j - 1] : memref<?x?xf64>
                    %v8 = affine.load %B[%i, %j + 1] : memref<?x?xf64>
                    %v9 = affine.load %B[%i + 1, %j] : memref<?x?xf64>
                    %v10 = affine.load %B[%i - 1, %j] : memref<?x?xf64>
                    affine.store %c0, %A[%i, %j] : memref<?x?xf64>
                }
            }
        }
        return
    }
}
