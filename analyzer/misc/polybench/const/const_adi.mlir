module attributes { "simulation.dims" = "ARRAY_0:200x200;ARRAY_1:200x200" } {
    func.func @kernel_adi(%u: memref<?x?xf64>, %v: memref<?x?xf64>) {
        affine.for %loop_once = 0 to 1 {
            %c0 = arith.constant 0.0 : f64
            affine.for %t = 0 to 100 {
                affine.for %i = 1 to 199 {
                    affine.for %j = 1 to 199 {
                        %v1 = affine.load %u[%j, %i - 1] : memref<?x?xf64>
                        %v2 = affine.load %u[%j, %i] : memref<?x?xf64>
                        %v3 = affine.load %u[%j, %i + 1] : memref<?x?xf64>
                        affine.store %c0, %v[%i, %j] : memref<?x?xf64>
                    }
                }
                affine.for %i = 1 to 199 {
                    affine.for %j = 1 to 199 {
                        %v4 = affine.load %v[%i - 1, %j] : memref<?x?xf64>
                        %v5 = affine.load %v[%i, %j] : memref<?x?xf64>
                        %v6 = affine.load %v[%i + 1, %j] : memref<?x?xf64>
                        affine.store %c0, %u[%i, %j] : memref<?x?xf64>
                    }
                }
            }
        }
        return
    }
}
