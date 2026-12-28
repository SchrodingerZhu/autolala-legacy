module {
    func.func @kernel_heat_3d(%A: memref<?x?x?xf64>, %B: memref<?x?x?xf64>, %n: index) {
        affine.for %loop_once = 0 to 1 {
            %c0 = arith.constant 0.0 : f64
            // All time steps have the same accesses, and the analysis repeats the program. Thus one
            // time step is sufficient.
            affine.for %i = 1 to affine_map<()[n] -> (n - 1)>()[%n] {
                affine.for %j = 1 to affine_map<()[n] -> (n - 1)>()[%n] {
                    affine.for %k = 1 to affine_map<()[n] -> (n - 1)>()[%n] {
                        %v1 = affine.load %A[%i + 1, %j, %k] : memref<?x?x?xf64>
                        %v2 = affine.load %A[%i, %j, %k] : memref<?x?x?xf64>
                        %v3 = affine.load %A[%i - 1, %j, %k] : memref<?x?x?xf64>
                        %v4 = affine.load %A[%i, %j + 1, %k] : memref<?x?x?xf64>
                        %v5 = affine.load %A[%i, %j, %k] : memref<?x?x?xf64>
                        %v6 = affine.load %A[%i, %j - 1, %k] : memref<?x?x?xf64>
                        %v7 = affine.load %A[%i, %j, %k + 1] : memref<?x?x?xf64>
                        %v8 = affine.load %A[%i, %j, %k] : memref<?x?x?xf64>
                        %v9 = affine.load %A[%i, %j, %k - 1] : memref<?x?x?xf64>
                        %v10 = affine.load %A[%i, %j, %k] : memref<?x?x?xf64>
                        affine.store %c0, %B[%i, %j, %k] : memref<?x?x?xf64>
                    }
                }
            }
            affine.for %i = 1 to affine_map<()[n] -> (n - 1)>()[%n] {
                affine.for %j = 1 to affine_map<()[n] -> (n - 1)>()[%n] {
                    affine.for %k = 1 to affine_map<()[n] -> (n - 1)>()[%n] {
                        %v11 = affine.load %B[%i + 1, %j, %k] : memref<?x?x?xf64>
                        %v12 = affine.load %B[%i, %j, %k] : memref<?x?x?xf64>
                        %v13 = affine.load %B[%i - 1, %j, %k] : memref<?x?x?xf64>
                        %v14 = affine.load %B[%i, %j + 1, %k] : memref<?x?x?xf64>
                        %v15 = affine.load %B[%i, %j, %k] : memref<?x?x?xf64>
                        %v16 = affine.load %B[%i, %j - 1, %k] : memref<?x?x?xf64>
                        %v17 = affine.load %B[%i, %j, %k + 1] : memref<?x?x?xf64>
                        %v18 = affine.load %B[%i, %j, %k] : memref<?x?x?xf64>
                        %v19 = affine.load %B[%i, %j, %k - 1] : memref<?x?x?xf64>
                        %v20 = affine.load %B[%i, %j, %k] : memref<?x?x?xf64>
                        affine.store %c0, %A[%i, %j, %k] : memref<?x?x?xf64>
                    }
                }
            }
        }
        return
    }
}
