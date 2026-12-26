module attributes { "simulation.dims" = "ARRAY_0:180x190;ARRAY_1:180x210;ARRAY_2:210x190;ARRAY_3:180x220;ARRAY_4:190x220" } {
    func.func @kernel_2mm(%tmp: memref<?x?xf64>, %A: memref<?x?xf64>, %B: memref<?x?xf64>, %D: memref<?x?xf64>, %C: memref<?x?xf64>) {
        affine.for %loop_once = 0 to 1 {
            %c0 = arith.constant 0.0 : f64
            affine.for %i = 0 to 180 {
                affine.for %j = 0 to 190 {
                    affine.store %c0, %tmp[%i, %j] : memref<?x?xf64>
                    affine.for %k = 0 to 210 {
                        %v1 = affine.load %tmp[%i, %j] : memref<?x?xf64>
                        %v2 = affine.load %A[%i, %k] : memref<?x?xf64>
                        %v3 = affine.load %B[%k, %j] : memref<?x?xf64>
                        affine.store %c0, %tmp[%i, %j] : memref<?x?xf64>
                    }
                }
            }
            affine.for %i = 0 to 180 {
                affine.for %j = 0 to 220 {
                    %v4 = affine.load %D[%i, %j] : memref<?x?xf64>
                    affine.store %c0, %D[%i, %j] : memref<?x?xf64>
                    affine.for %k = 0 to 190 {
                        %v5 = affine.load %D[%i, %j] : memref<?x?xf64>
                        %v6 = affine.load %tmp[%i, %k] : memref<?x?xf64>
                        %v7 = affine.load %C[%k, %j] : memref<?x?xf64>
                        affine.store %c0, %D[%i, %j] : memref<?x?xf64>
                    }
                }
            }
        }
        return
    }
}
